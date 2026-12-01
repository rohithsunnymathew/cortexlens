"""The wire format shared by every adapter and the viewer.

Every backend (Hugging Face, MLX, your own) produces the same events, so the
viewer never needs to know which model it is looking at.

    {"type": "model", ...ModelInfo}            sent on connect / when info changes
    {"type": "step",  ...Step}                 one per generated token
    {"type": "done"} | {"type": "error", "message": str}
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional


@dataclass
class ModelInfo:
    name: str
    backend: str
    n_layers: int
    neuron_dim: int  # size of the space neuron indices are drawn from
    neuron_source: str = "mlp"  # "mlp", "expert_mlp" (routed experts' neurons) or "residual"
    n_experts: Optional[int] = None  # None for dense models
    experts_per_token: Optional[int] = None
    max_loops: int = 1  # >1 for looped / recurrent-depth models
    notes: str = ""

    def to_event(self) -> dict:
        return {"type": "model", **asdict(self)}


@dataclass
class LayerRecord:
    layer: int
    loop: int
    # (neuron index, activation 0..1 relative to the strongest neuron in this record)
    neurons: list[tuple[int, float]] = field(default_factory=list)
    # (expert id, routing weight 0..1) or None for dense layers
    experts: Optional[list[tuple[int, float]]] = None
    # overall activity of this layer for this token, 0..1, relative to its running average
    strength: float = 0.5
    # execution order within the forward pass (needed when loops are followed by more layers)
    order: Optional[int] = None

    def to_dict(self) -> dict:
        d = {
            "layer": self.layer,
            "loop": self.loop,
            "neurons": [[int(i), round(float(v), 4)] for i, v in self.neurons],
            "strength": round(float(self.strength), 4),
        }
        if self.order is not None:
            d["order"] = int(self.order)
        if self.experts is not None:
            d["experts"] = [[int(e), round(float(w), 4)] for e, w in self.experts]
        return d


@dataclass
class Step:
    token_index: int
    token_id: int
    text: str
    records: list[LayerRecord]

    def to_event(self) -> dict:
        return {
            "type": "step",
            "token_index": self.token_index,
            "token_id": int(self.token_id),
            "text": self.text,
            "records": [r.to_dict() for r in self.records],
        }
