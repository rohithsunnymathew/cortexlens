"""A synthetic looped mixture-of-experts model.

No downloads, no GPU: useful for trying the viewer, developing the UI and
running tests. Activations are deterministic per token, so the same word
lights up the same "concept" neurons every time it appears.
"""

from __future__ import annotations

import hashlib
import random
import re
import threading
import time
from typing import Iterator, Optional

from ..events import LayerRecord, ModelInfo, Step
from .base import Adapter

_REPLIES = [
    "Neurons in a language model are not like biological neurons, but watching them fire "
    "still tells a story: early layers react to surface features, middle layers build "
    "meaning, and late layers decide what comes next.",
    "Each token travels up through the layers. In a mixture of experts model a small "
    "router picks a few specialists per layer, and a looped model sends the signal back "
    "through the same stack again to refine its answer.",
    "Prompt injection works because instructions and data share one channel. Defences "
    "layer input filtering, privilege separation and output monitoring rather than "
    "trusting any single control.",
]


def _seed(*parts) -> int:
    return int(hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


class MockAdapter(Adapter):
    def __init__(
        self,
        n_layers: int = 28,
        neuron_dim: int = 4096,
        n_experts: int = 16,
        experts_per_token: int = 2,
        loops: int = 2,
        delay: float = 0.12,
        top_k_neurons: int = 48,
        **_ignored,
    ):
        super().__init__(top_k_neurons)
        self.n_layers, self.neuron_dim = n_layers, neuron_dim
        self.n_experts, self.k, self.loops, self.delay = n_experts, experts_per_token, loops, delay

    def info(self) -> ModelInfo:
        return ModelInfo(
            name="demo · synthetic looped MoE",
            backend="mock",
            n_layers=self.n_layers,
            neuron_dim=self.neuron_dim,
            neuron_source="mlp",
            n_experts=self.n_experts,
            experts_per_token=self.k,
            max_loops=self.loops,
            notes="Synthetic activations. Run with --model <hf-id> for a real model.",
        )

    def _records(self, token: str) -> list[LayerRecord]:
        word = token.strip().lower() or "·"
        concept = _seed("concept", word) % 64  # tokens share concept clusters
        records = []
        for loop in range(self.loops):
            for layer in range(self.n_layers):
                rng = random.Random(_seed(word, layer, loop))
                depth = layer / max(1, self.n_layers - 1)
                base = (concept * 61 + layer * 13) % self.neuron_dim
                idx = {(base + rng.randint(0, 96)) % self.neuron_dim for _ in range(self.top_k_neurons // 2)}
                idx |= {rng.randrange(self.neuron_dim) for _ in range(self.top_k_neurons // 2)}
                idx = sorted(idx)
                vals = [rng.random() ** 2 for _ in idx]
                pref = (concept + layer // 4 + loop * 5) % self.n_experts
                experts = [pref, (pref + 1 + rng.randrange(self.n_experts - 1)) % self.n_experts][: self.k]
                w0 = 0.5 + 0.4 * rng.random()
                strength = 0.35 + 0.5 * (1 - abs(depth - 0.55) * 1.6) * (0.8 + 0.4 * rng.random())
                records.append(
                    LayerRecord(
                        layer=layer,
                        loop=loop,
                        neurons=self.normalise_topk(idx, vals),
                        experts=[(experts[0], w0), (experts[1], 1 - w0)][: self.k] if self.k > 1 else [(experts[0], 1.0)],
                        strength=max(0.05, min(1.0, strength + 0.1 * loop)),
                    )
                )
        return records

    def generate(self, prompt: str, max_new_tokens: int = 64, temperature: float = 0.7,
                 stop: Optional[threading.Event] = None) -> Iterator[Step]:
        reply = _REPLIES[_seed(prompt) % len(_REPLIES)]
        tokens = re.findall(r"\s*[\w']+|\s*[^\w\s]", reply)[:max_new_tokens]
        for i, tok in enumerate(tokens):
            if stop is not None and stop.is_set():
                return
            time.sleep(self.delay)
            yield Step(token_index=i, token_id=_seed(tok) % 50000, text=tok, records=self._records(tok))
