# Writing an adapter

An adapter runs a model and reports what lit up for each generated token. The viewer only ever sees the events in `cortexlens/events.py`, so an adapter is all you need to support a new model, runtime or framework.

## The contract

```python
from cortexlens import Adapter, ModelInfo, Step, LayerRecord

class MyAdapter(Adapter):
    def __init__(self, model: str | None, **kwargs):
        super().__init__(kwargs.get("top_k_neurons", 48))
        ...load your model...

    def info(self) -> ModelInfo:
        return ModelInfo(
            name="my-model", backend="custom",
            n_layers=24,
            neuron_dim=11008,          # neuron indices you report are in [0, neuron_dim)
            neuron_source="mlp",       # or "residual"
            n_experts=None,            # set for MoE models
            experts_per_token=None,
            max_loops=1,               # >1 for looped models
        )

    def generate(self, prompt, max_new_tokens=64, temperature=0.7, stop=None):
        for i in range(max_new_tokens):
            if stop is not None and stop.is_set():
                return
            ...run one forward pass, capturing activations...
            records = [
                LayerRecord(
                    layer=l, loop=0,
                    neurons=self.normalise_topk(top_idx, top_vals),   # values scaled to 0..1
                    experts=[(expert_id, weight), ...] or None,
                    strength=self.strength(l, float(norm)),           # 0..1 vs running average
                )
                for l in range(n_layers)
            ]
            yield Step(token_index=i, token_id=tok_id, text=piece, records=records)
```

Run it with:

```bash
cortexlens run --backend my_package.my_module:MyAdapter --model whatever
```

`generate()` runs in a worker thread. Check `stop` between tokens so the Stop button works.

## Tips

- **Which neurons?** For dense transformers, capture the *input* of the MLP down projection (after the activation function). These are the MLP neurons. For MoE layers, either report the residual stream (`neuron_source="residual"`) or pick one expert's neurons.
- **Loops.** If a block runs more than once per token, give each run an increasing `loop`. The HF and MLX adapters do this automatically by counting calls to each layer.
- **Keep it light.** 32–64 neurons per layer per token is plenty for the visual, and large payloads slow the websocket.
- **Overrides before code.** For Hugging Face models with odd module names, try `--layers-path`, `--mlp-attr`, `--down-attr` and `--router-attr` before writing a whole adapter. `cortexlens inspect --model <id>` shows what auto-detection picked.

## Looped models (e.g. Inkling)

The HF adapter counts how many times each decoder layer is entered during one forward pass. A model that reuses its blocks shows up with `max_loops > 1`, and each pass gets its own colour in the viewer. If a looped model wraps its blocks in a custom container, point `--layers-path` at the list of reused blocks.
