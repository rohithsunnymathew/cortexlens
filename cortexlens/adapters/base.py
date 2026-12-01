"""Adapter interface. Implement this to plug any model into cortexlens."""

from __future__ import annotations

import math
import threading
from abc import ABC, abstractmethod
from typing import Iterator, Optional, Sequence

from ..events import ModelInfo, Step


class Adapter(ABC):
    """A backend that runs a model and reports what lit up for each token.

    Subclasses implement `info()` and `generate()`. `generate()` must yield one
    `Step` per generated token, each holding a `LayerRecord` for every
    (layer, loop pass) the forward pass went through.
    """

    def __init__(self, top_k_neurons: int = 48):
        self.top_k_neurons = top_k_neurons
        self._ema: dict[int, float] = {}

    @abstractmethod
    def info(self) -> ModelInfo: ...

    @abstractmethod
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        temperature: float = 0.7,
        stop: Optional[threading.Event] = None,
    ) -> Iterator[Step]: ...

    # helpers shared by adapters -------------------------------------------

    def strength(self, layer: int, norm: float) -> float:
        """Map a raw activation norm to 0..1 relative to that layer's running average."""
        ema = self._ema.get(layer)
        if ema is None or not math.isfinite(ema) or ema <= 0:
            ema = norm if norm > 0 else 1.0
        self._ema[layer] = 0.9 * ema + 0.1 * norm
        return max(0.0, min(1.0, norm / (2.0 * ema)))

    @staticmethod
    def normalise_topk(indices: Sequence[int], values: Sequence[float]) -> list[tuple[int, float]]:
        vals = [abs(float(v)) for v in values]
        peak = max(vals) if vals else 1.0
        peak = peak if peak > 0 else 1.0
        return [(int(i), v / peak) for i, v in zip(indices, vals)]
