"""Minimal custom adapter: wraps any Hugging Face model by hand.

Shows the full contract in ~50 lines. Run:

    cortexlens run --backend examples.custom_adapter:TinyHandAdapter --model sshleifer/tiny-gpt2

(run from the repo root so `examples` is importable)
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cortexlens import Adapter, LayerRecord, ModelInfo, Step


class TinyHandAdapter(Adapter):
    def __init__(self, model, **kw):
        super().__init__(kw.get("top_k_neurons", 32))
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(model).eval()
        self.name = model

    def info(self):
        cfg = self.model.config
        return ModelInfo(name=self.name, backend="custom", n_layers=cfg.num_hidden_layers,
                         neuron_dim=cfg.hidden_size, neuron_source="residual")

    def generate(self, prompt, max_new_tokens=64, temperature=0.7, stop=None):
        ids = self.tok(prompt, return_tensors="pt").input_ids
        text_so_far = ""
        for i in range(max_new_tokens):
            if stop is not None and stop.is_set():
                return
            with torch.no_grad():
                out = self.model(ids, output_hidden_states=True)
            nxt = int(out.logits[0, -1].argmax())
            records = []
            # hidden_states[0] is the embeddings; [l + 1] is the output of layer l
            for l, h in enumerate(out.hidden_states[1:]):
                row = h[0, -1]
                vals, idx = torch.topk(row.abs(), self.top_k_neurons)
                records.append(LayerRecord(layer=l, loop=0,
                                           neurons=self.normalise_topk(idx.tolist(), vals.tolist()),
                                           strength=self.strength(l, float(row.norm()))))
            ids = torch.cat([ids, torch.tensor([[nxt]])], dim=1)
            full = self.tok.decode(ids[0, -(i + 1):], skip_special_tokens=True)
            piece, text_so_far = full[len(text_so_far):], full
            yield Step(token_index=i, token_id=nxt, text=piece, records=records)
            if nxt == self.tok.eos_token_id:
                return
