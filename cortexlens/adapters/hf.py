"""Hugging Face Transformers (PyTorch) adapter.

Works with most decoder-only models out of the box by auto-detecting:

* the decoder layer stack (the largest ModuleList of identical blocks),
* each layer's MLP and its down projection (whose *input* is the neuron activations),
* MoE routers (a `gate` / `router` submodule whose output has one column per expert),
* loop passes (a layer called more than once in one forward pass = looped model).

If detection guesses wrong for an unusual architecture, override it with
`layers_path`, `mlp_attr`, `down_attr` or `router_attr` (see docs/ADAPTERS.md),
or run `cortexlens inspect --model <id>` to see what was found.
"""

from __future__ import annotations

import threading
from collections import defaultdict
from typing import Iterator, Optional

from ..events import LayerRecord, ModelInfo, Step
from .base import Adapter

MLP_NAMES = ("mlp", "feed_forward", "block_sparse_moe", "moe", "ffn", "mlp_block", "ff")
DOWN_NAMES = ("down_proj", "c_proj", "fc2", "dense_4h_to_h", "w2", "wo", "fc_out", "out_proj")
ROUTER_NAMES = ("gate", "router")
EXPERT_COUNT_KEYS = ("num_local_experts", "num_experts", "n_routed_experts", "moe_num_experts", "num_experts_total")
TOPK_KEYS = ("num_experts_per_tok", "num_experts_per_token", "moe_top_k", "top_k", "moe_k", "num_selected_experts")


def _resolve(root, path: str):
    obj = root
    for part in path.split("."):
        obj = obj[int(part)] if part.isdigit() else getattr(obj, part)
    return obj


def _cfg_get(config, keys):
    for cfg in (config, getattr(config, "text_config", None)):
        if cfg is None:
            continue
        for k in keys:
            v = getattr(cfg, k, None)
            if isinstance(v, int) and v > 0:
                return v
    return None


def _first_tensor(x):
    import torch

    if isinstance(x, torch.Tensor):
        return x
    if isinstance(x, (tuple, list)) and x:
        return _first_tensor(x[0])
    if hasattr(x, "last_hidden_state"):
        return x.last_hidden_state
    return None


def _last_row(t):
    """The activation vector for the last token position."""
    if t.dim() >= 3:
        return t[0, -1]
    if t.dim() == 2:
        return t[-1]
    return t


class HFAdapter(Adapter):
    def __init__(
        self,
        model: str | None = None,
        *,
        hf_model=None,
        tokenizer=None,
        device: Optional[str] = None,
        dtype: Optional[str] = None,
        layers_path: Optional[str] = None,
        mlp_attr: Optional[str] = None,
        down_attr: Optional[str] = None,
        router_attr: Optional[str] = None,
        trust_remote_code: bool = False,
        chat_template: bool = True,
        top_k_neurons: int = 48,
        probe: bool = True,
        **_ignored,
    ):
        super().__init__(top_k_neurons)
        import torch

        self.torch = torch
        if hf_model is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            if model is None:
                raise ValueError("Pass a model id/path or an already-loaded hf_model")
            device = device or (
                "cuda" if torch.cuda.is_available()
                else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
                else "cpu"
            )
            torch_dtype = getattr(torch, dtype) if dtype else ("auto" if device != "cpu" else torch.float32)
            tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=trust_remote_code)
            hf_model = AutoModelForCausalLM.from_pretrained(
                model, dtype=torch_dtype, trust_remote_code=trust_remote_code
            ).to(device)
        self.model = hf_model.eval()
        self.tokenizer = tokenizer
        self.device = next(self.model.parameters()).device
        self.name = model or getattr(self.model.config, "_name_or_path", None) or type(self.model).__name__
        self.chat_template = chat_template

        cfg = self.model.config
        self.n_experts = _cfg_get(cfg, EXPERT_COUNT_KEYS)
        self.k_experts = _cfg_get(cfg, TOPK_KEYS) or (2 if self.n_experts else None)

        self.layers = list(_resolve(self.model, layers_path) if layers_path else self._find_layers())
        self.mlps = [self._find_mlp(l, mlp_attr) for l in self.layers]
        self.routers = [self._find_router(m, router_attr) for m in self.mlps]
        self.downs = [None if r is not None else self._find_down(m, down_attr) for m, r in zip(self.mlps, self.routers)]
        self.neuron_source = "mlp" if all(d is not None for d in self.downs) else "residual"
        if self.neuron_source == "mlp":
            self.neuron_dim = self._in_features(self.downs[0])
        else:
            self.neuron_dim = _cfg_get(cfg, ("hidden_size", "n_embd", "d_model")) or 0
        self.max_loops = 1
        import inspect

        params = inspect.signature(self.model.forward).parameters
        self._cache_kw = "cache" if "cache" in params else "past_key_values"
        self.notes: list[str] = []
        self._install_hooks()
        if probe:
            self._probe()

    def _probe(self):
        """One tiny forward pass to check the hooks fire and to count loop passes up front."""
        torch, tok = self.torch, self.tokenizer
        tid = next((t for t in (getattr(tok, "bos_token_id", None), getattr(tok, "eos_token_id", None)) if t is not None), 0)
        tid = tid[0] if isinstance(tid, (list, tuple)) else tid
        self._reset()
        try:
            with torch.inference_mode():
                self.model(input_ids=torch.tensor([[tid, tid]], device=self.device), use_cache=False)
        except Exception as exc:  # don't block startup; generation will surface real errors
            self.notes.append(f"probe pass failed ({type(exc).__name__}); loop count will be learned during generation")
            self._reset()
            return
        if self.neuron_source == "mlp" and not self._acts:
            # fused MLP kernels (e.g. Unsloth fast inference) never call the down_proj module
            self.remove_hooks()
            self.neuron_source = "residual"
            self.neuron_dim = _cfg_get(self.model.config, ("hidden_size", "n_embd", "d_model")) or 0
            self._install_hooks()
            self.notes.append("MLP down projection is fused/bypassed, so showing residual-stream dims instead")
        if self.n_experts and any(r is not None for r in self.routers) and not self._routes:
            self.notes.append("router found but its output had no per-expert scores; try --router-attr")
        self.max_loops = max(1, max(self._calls.values(), default=1))
        self._reset()
        self._ema.clear()

    # discovery ---------------------------------------------------------------

    def _find_layers(self):
        nn = self.torch.nn
        best, best_params = None, -1
        for _, mod in self.model.named_modules():
            if isinstance(mod, nn.ModuleList) and len(mod) >= 2 and len({type(m) for m in mod}) == 1:
                n = sum(p.numel() for p in mod.parameters())
                if n > best_params:
                    best, best_params = mod, n
        if best is None:
            raise RuntimeError("Could not find the decoder layers; pass layers_path=...")
        return best

    def _find_mlp(self, layer, attr):
        if attr:
            return _resolve(layer, attr)
        for name in MLP_NAMES:
            if hasattr(layer, name) and isinstance(getattr(layer, name), self.torch.nn.Module):
                return getattr(layer, name)
        for name, child in layer.named_children():
            if any(k in name.lower() for k in ("mlp", "moe", "ffn", "feed")):
                return child
        return None

    def _find_router(self, mlp, attr):
        if mlp is None or not self.n_experts:
            return None
        if attr:
            return _resolve(mlp, attr)
        for name, mod in mlp.named_modules():
            if name.split(".")[-1] in ROUTER_NAMES:
                return mod
        return None

    def _find_down(self, mlp, attr):
        if mlp is None:
            return None
        if attr:
            return _resolve(mlp, attr)
        for name in DOWN_NAMES:
            if hasattr(mlp, name) and isinstance(getattr(mlp, name), self.torch.nn.Module):
                return getattr(mlp, name)
        return None

    @staticmethod
    def _in_features(mod):
        if hasattr(mod, "in_features"):
            return mod.in_features
        w = getattr(mod, "weight", None)  # GPT-2 Conv1D stores (in, out)
        if w is not None:
            return w.shape[0] if type(mod).__name__ == "Conv1D" else w.shape[-1]
        return 0

    # hooks -------------------------------------------------------------------

    def _install_hooks(self):
        self._calls = defaultdict(int)  # layer -> times entered this forward
        self._loop = {}  # layer -> current loop pass
        self._acts = {}  # (layer, loop) -> neuron vector
        self._norms = {}
        self._routes = {}  # (layer, loop) -> expert logits/probs
        self._handles = []

        for i, layer in enumerate(self.layers):
            def pre(_m, _a, i=i):
                self._loop[i] = self._calls[i]
                self._calls[i] += 1

            def post(_m, _a, out, i=i):
                h = _first_tensor(out)
                if h is None:
                    return
                row = _last_row(h).detach().float()
                key = (i, self._loop.get(i, 0))
                if self.neuron_source == "residual":
                    self._acts[key] = row
                self._norms.setdefault(key, float(row.norm()))

            self._handles.append(layer.register_forward_pre_hook(pre))
            self._handles.append(layer.register_forward_hook(post))

            if self.neuron_source == "mlp" and self.downs[i] is not None:
                def down_pre(_m, args, i=i):
                    x = _first_tensor(args)
                    if x is not None:
                        row = _last_row(x).detach().float()
                        key = (i, self._loop.get(i, 0))
                        self._acts[key] = row
                        self._norms[key] = float(row.norm())

                self._handles.append(self.downs[i].register_forward_pre_hook(down_pre))

            if self.routers[i] is not None:
                def route(_m, _a, out, i=i):
                    t = self._router_tensor(out)
                    if t is not None:
                        self._routes[(i, self._loop.get(i, 0))] = _last_row(t).detach().float()

                self._handles.append(self.routers[i].register_forward_hook(route))

    def _router_tensor(self, out):
        """Find the (…, n_experts) score tensor in whatever the router returned."""
        torch = self.torch
        items = out if isinstance(out, (tuple, list)) else (out,)
        for t in items:
            if isinstance(t, torch.Tensor) and t.is_floating_point() and t.shape[-1] == self.n_experts:
                return t
        return None

    def remove_hooks(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def _collect(self) -> list[LayerRecord]:
        torch = self.torch
        records = []
        for (layer, loop) in sorted(self._acts, key=lambda k: (k[1], k[0])):
            vec = self._acts[(layer, loop)]
            k = min(self.top_k_neurons, vec.numel())
            vals, idx = torch.topk(vec.abs(), k)
            experts = None
            scores = self._routes.get((layer, loop))
            if scores is not None:
                probs = scores
                if (scores < 0).any() or abs(float(scores.sum()) - 1.0) > 1e-2:
                    probs = torch.softmax(scores, dim=-1)
                w, e = torch.topk(probs, min(self.k_experts or 2, probs.numel()))
                w = w / w.sum().clamp_min(1e-9)
                experts = list(zip(e.tolist(), w.tolist()))
            records.append(
                LayerRecord(
                    layer=layer,
                    loop=loop,
                    neurons=self.normalise_topk(idx.tolist(), vals.tolist()),
                    experts=experts,
                    strength=self.strength(layer, self._norms.get((layer, loop), float(vec.norm()))),
                )
            )
        loops = 1 + max((r.loop for r in records), default=0)
        self.max_loops = max(self.max_loops, loops)
        return records

    def _reset(self):
        self._calls.clear()
        self._loop.clear()
        self._acts.clear()
        self._norms.clear()
        self._routes.clear()

    # public API --------------------------------------------------------------

    def info(self) -> ModelInfo:
        return ModelInfo(
            name=str(self.name),
            backend="hf",
            n_layers=len(self.layers),
            neuron_dim=int(self.neuron_dim),
            neuron_source=self.neuron_source,
            n_experts=self.n_experts if any(r is not None for r in self.routers) else None,
            experts_per_token=self.k_experts if any(r is not None for r in self.routers) else None,
            max_loops=self.max_loops,
            notes="; ".join(self.notes),
        )

    def describe(self) -> str:
        """Human-readable summary of what auto-detection found (used by `cortexlens inspect`)."""
        named = {id(m): n for n, m in self.model.named_modules()}
        lines = [
            f"model:          {self.name}",
            f"layers:         {len(self.layers)} × {type(self.layers[0]).__name__}  ({named.get(id(self.layers[0]), '?').rsplit('.', 1)[0]})",
            f"mlp:            {named.get(id(self.mlps[0]), 'not found')}",
            f"down proj:      {named.get(id(self.downs[0]), '-') if self.downs[0] is not None else '-'}",
            f"router:         {named.get(id(self.routers[0]), '-') if self.routers[0] is not None else '-'}",
            f"neuron source:  {self.neuron_source} ({self.neuron_dim} dims)",
            f"experts:        {f'{self.n_experts} (top-{self.k_experts})' if self.n_experts else '- (dense)'}",
            f"loop passes:    {self.max_loops}",
        ] + [f"note:           {n}" for n in self.notes]
        return "\n".join(lines)

    def _encode(self, prompt: str):
        tok = self.tokenizer
        if self.chat_template and getattr(tok, "chat_template", None):
            text = tok.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
            )
            ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids
        else:
            ids = tok(prompt, return_tensors="pt").input_ids
        return ids.to(self.device)

    def generate(self, prompt: str, max_new_tokens: int = 64, temperature: float = 0.7,
                 stop: Optional[threading.Event] = None) -> Iterator[Step]:
        torch = self.torch
        ids = self._encode(prompt)
        eos = self.tokenizer.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos]) - {None}
        past, cur, generated, prev_text = None, ids, [], ""
        with torch.inference_mode():
            for i in range(max_new_tokens):
                if stop is not None and stop.is_set():
                    return
                self._reset()
                out = self.model(input_ids=cur, use_cache=True, **{self._cache_kw: past})
                past = getattr(out, "cache", None) or getattr(out, "past_key_values", None)
                logits = out.logits[0, -1].float()
                if temperature and temperature > 0:
                    probs = torch.softmax(logits / temperature, dim=-1)
                    nxt = int(torch.multinomial(probs, 1))
                else:
                    nxt = int(logits.argmax())
                records = self._collect()
                generated.append(nxt)
                text = self.tokenizer.decode(generated, skip_special_tokens=True)
                piece, prev_text = text[len(prev_text):], text
                yield Step(token_index=i, token_id=nxt, text=piece, records=records)
                if nxt in eos:
                    return
                cur = torch.tensor([[nxt]], device=self.device)
