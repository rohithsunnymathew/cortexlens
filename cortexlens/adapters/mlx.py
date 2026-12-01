"""Apple MLX adapter (experimental) for models loaded with `mlx_lm`.

MLX has no forward hooks, so this adapter swaps each decoder layer (and its MLP
down projection / router) for a thin wrapper module that records what passes
through it, then calls the original.

Tested shape: mlx_lm models exposing `model.layers` with `layer.mlp`.
For other layouts pass `layers_path`, `mlp_attr`, `down_attr`, `router_attr`.
"""

from __future__ import annotations

import threading
from collections import defaultdict
from typing import Iterator, Optional

from ..events import LayerRecord, ModelInfo, Step
from .base import Adapter
from .hf import DOWN_NAMES, EXPERT_COUNT_KEYS, MLP_NAMES, ROUTER_NAMES, TOPK_KEYS


def _resolve(root, path):
    obj = root
    for part in path.split("."):
        obj = obj[int(part)] if part.isdigit() else getattr(obj, part)
    return obj


def _args_get(args, keys):
    for k in keys:
        v = getattr(args, k, None) if not isinstance(args, dict) else args.get(k)
        if isinstance(v, int) and v > 0:
            return v
    return None


class MLXAdapter(Adapter):
    def __init__(
        self,
        model: str,
        *,
        layers_path: Optional[str] = None,
        mlp_attr: Optional[str] = None,
        down_attr: Optional[str] = None,
        router_attr: Optional[str] = None,
        chat_template: bool = True,
        top_k_neurons: int = 48,
        **_ignored,
    ):
        super().__init__(top_k_neurons)
        import mlx.core as mx
        import mlx.nn as nn
        from mlx_lm import load

        self.mx, self.nn = mx, nn
        self.model, self.tokenizer = load(model)
        self.name = model
        self.chat_template = chat_template
        args = getattr(self.model, "args", None)
        self.n_experts = _args_get(args, EXPERT_COUNT_KEYS) if args is not None else None
        self.k_experts = (_args_get(args, TOPK_KEYS) if args is not None else None) or (2 if self.n_experts else None)

        layers = _resolve(self.model, layers_path) if layers_path else self.model.layers
        self.layer_list = layers
        self._calls = defaultdict(int)
        self._loop, self._acts, self._norms, self._routes = {}, {}, {}, {}
        self.max_loops = 1

        self.neuron_source = "mlp"
        self.neuron_dim = 0
        for i in range(len(layers)):
            layer = layers[i]
            mlp = _resolve(layer, mlp_attr) if mlp_attr else next(
                (getattr(layer, n) for n in MLP_NAMES if hasattr(layer, n)), None
            )
            router_name = router_attr or next((n for n in ROUTER_NAMES if mlp is not None and hasattr(mlp, n)), None)
            down_name = down_attr or next((n for n in DOWN_NAMES if mlp is not None and hasattr(mlp, n)), None)
            if self.n_experts and mlp is not None and router_name:
                setattr(mlp, router_name, self._wrap(getattr(mlp, router_name), i, "route"))
                self.neuron_source = "residual"
            elif mlp is not None and down_name:
                down = getattr(mlp, down_name)
                w = getattr(down, "weight", None)
                if w is not None and not self.neuron_dim:
                    # quantized layers pack weights; fall back to the configured size
                    self.neuron_dim = int(w.shape[-1]) if not hasattr(down, "group_size") else 0
                setattr(mlp, down_name, self._wrap(down, i, "down"))
            else:
                self.neuron_source = "residual"
            layers[i] = self._wrap(layer, i, "layer")

        if self.neuron_source == "residual" or not self.neuron_dim:
            key = ("intermediate_size",) if self.neuron_source == "mlp" else ("hidden_size", "dim", "d_model")
            self.neuron_dim = (_args_get(args, key) if args is not None else None) or 4096

    def _wrap(self, inner, i, kind):
        adapter = self
        mx, nn = self.mx, self.nn

        class Tap(nn.Module):
            def __init__(self):
                super().__init__()
                self.inner = inner

            def __getattr__(self, name):  # keep attribute access to the wrapped module working
                try:
                    return super().__getattr__(name)
                except AttributeError:
                    return getattr(self["inner"], name)

            def __call__(self, *a, **kw):
                if kind == "layer":
                    adapter._loop[i] = adapter._calls[i]
                    adapter._calls[i] += 1
                key = (i, adapter._loop.get(i, 0))
                if kind == "down":
                    row = a[0][0, -1].astype(mx.float32)
                    adapter._acts[key] = row
                out = self.inner(*a, **kw)
                if kind == "route":
                    t = out[0] if isinstance(out, (tuple, list)) else out
                    if t.shape[-1] == adapter.n_experts:
                        adapter._routes[key] = t.reshape(-1, t.shape[-1])[-1].astype(mx.float32)
                if kind == "layer":
                    h = out[0] if isinstance(out, (tuple, list)) else out
                    row = h[0, -1].astype(mx.float32)
                    if adapter.neuron_source == "residual":
                        adapter._acts[key] = row
                    adapter._norms[key] = row
                return out

        return Tap()

    def _collect(self) -> list[LayerRecord]:
        mx = self.mx
        records = []
        for (layer, loop) in sorted(self._acts, key=lambda k: (k[1], k[0])):
            vec = mx.abs(self._acts[(layer, loop)])
            k = min(self.top_k_neurons, vec.size)
            idx = mx.argpartition(-vec, k - 1)[:k]
            vals = vec[idx]
            experts = None
            if (layer, loop) in self._routes:
                s = self._routes[(layer, loop)]
                probs = s if float(s.min()) >= 0 and abs(float(s.sum()) - 1) < 1e-2 else mx.softmax(s)
                kk = min(self.k_experts or 2, probs.size)
                e = mx.argpartition(-probs, kk - 1)[:kk]
                w = probs[e]
                w = w / mx.maximum(w.sum(), 1e-9)
                experts = list(zip(e.tolist(), w.tolist()))
            norm_src = self._norms.get((layer, loop), self._acts[(layer, loop)])
            norm = float(mx.sqrt((norm_src * norm_src).sum()))
            records.append(LayerRecord(layer, loop, self.normalise_topk(idx.tolist(), vals.tolist()),
                                       experts, self.strength(layer, norm)))
        self.max_loops = max(self.max_loops, 1 + max((r.loop for r in records), default=0))
        return records

    def info(self) -> ModelInfo:
        return ModelInfo(
            name=self.name, backend="mlx", n_layers=len(self.layer_list), neuron_dim=int(self.neuron_dim),
            neuron_source=self.neuron_source, n_experts=self.n_experts, experts_per_token=self.k_experts,
            max_loops=self.max_loops,
        )

    def generate(self, prompt: str, max_new_tokens: int = 64, temperature: float = 0.7,
                 stop: Optional[threading.Event] = None) -> Iterator[Step]:
        mx = self.mx
        from mlx_lm.models.cache import make_prompt_cache

        tok = self.tokenizer
        if self.chat_template and getattr(tok, "chat_template", None):
            ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True)
        else:
            ids = tok.encode(prompt)
        cache = make_prompt_cache(self.model)
        cur = mx.array(ids)[None]
        eos = set(getattr(tok, "eos_token_ids", None) or [tok.eos_token_id])
        generated, prev = [], ""
        for i in range(max_new_tokens):
            if stop is not None and stop.is_set():
                return
            self._calls.clear(); self._loop.clear(); self._acts.clear(); self._norms.clear(); self._routes.clear()
            logits = self.model(cur, cache=cache)[0, -1].astype(mx.float32)
            if temperature and temperature > 0:
                nxt = int(mx.random.categorical(logits / temperature))
            else:
                nxt = int(mx.argmax(logits))
            records = self._collect()
            generated.append(nxt)
            text = tok.decode(generated)
            piece, prev = text[len(prev):], text
            yield Step(i, nxt, piece, records)
            if nxt in eos:
                return
            cur = mx.array([[nxt]])
