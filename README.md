# cortexlens

**Watch an LLM think, in 3D.** Attach any model and see which neurons fire, which experts get routed, and how the signal travels through the layers, token by token.

<p align="center"><img src="docs/img/inkling.gif" width="420" alt="Inkling-2-Mini generating: layers light up as the signal climbs the tower and loops back through layers 6–17 three times"></p>
<p align="center"><sub>Real run: <b>Inkling-2-Mini</b> (24 layers, layers 6–17 looped ×3, 128 experts / top-8) through llama.cpp on an Apple Silicon Mac. The pink rings mark the signal re-entering the loop.</sub></p>

- **Neurons glow** as the model generates. Each layer is a disc of MLP neurons, and the strongest ones flare with bloom and leave synapse trails to the next layer.
- **Experts become constellations.** In MoE models, every expert is a coloured node that lights up when the router picks it. The same expert across layers forms a pillar, so routing patterns jump out.
- **Loop passes ripple.** Looped and recurrent-depth models (like Inkling) send the signal back down the stack, and each pass gets its own colour.
- **Replay any token.** Click a word in the output to replay exactly how it was produced.
- **Tower ↔ Orb.** Morph between a layer tower and a brain-like orb of nested shells.
- **Record.** One click exports a video of the canvas for demos and posts.

![Orb view (built-in demo model)](docs/img/orb.png)

## Quick start

```bash
pip install -e ".[hf]"          # PyTorch + Transformers backend
cortexlens demo                  # synthetic model, nothing to download
cortexlens run --model Qwen/Qwen2.5-0.5B-Instruct
```

Any **GGUF** through llama.cpp, including quantised and looped models like Inkling-2-Mini:

```bash
LLAMA_CPP_DIR=~/path/to/llama.cpp ./native/build.sh   # once: builds the small native helper
cortexlens run --model path/to/model.gguf             # .gguf picks the llama.cpp backend
```

On Apple Silicon with MLX:

```bash
pip install -e ".[mlx]"
cortexlens run --model mlx-community/Qwen2.5-0.5B-Instruct-4bit   # MLX picked automatically
```

The viewer opens at `http://localhost:7860`. Serving `cortexlens/viewer/` with any static server (e.g. `python -m http.server`) also works with no model attached: it falls back to a built-in synthetic model, which is handy for UI work or hosting a demo.

## How the llama.cpp backend works

`native/cortexlens_llama.cpp` is a ~350-line helper linked against your own llama.cpp build. It registers llama.cpp's graph evaluation callback and reads the last token's slice of `l_out-<layer>` (residual stream), `ffn[_moe]_<activation>-<layer>` (MLP / expert neurons), `ffn_moe_topk` and `ffn_moe_weights` (routing). Then it streams them as JSON lines. Because it reads the compute graph, it works for any architecture llama.cpp supports, at any quantisation, on Metal/CUDA/CPU.

- **Looped models:** for `inkling2_loop`, extra cache slots are mapped back to physical layers using the GGUF's `loop.start/end/count`, and records keep their execution order (prelude → core × passes → coda). Other models detect reuse by counting repeated layer ids.
- **Expert neurons:** for MoE models, the points are the routed experts' own MLP neurons (`expert × n_ff + i`), so each expert owns a stable patch of every layer disc.
- `cortexlens-llama -m model.gguf --list-tensors` prints every named tensor in one forward pass, which is handy for new architectures.
- Reading tensors forces a sync at each captured node, so generation is slower than plain `llama-server`. That's fine for watching, but don't benchmark with it.

## Attach your own model

There are three levels, from zero effort to full control.

**1. Any Hugging Face causal LM: just run it.** The adapter auto-detects the decoder layers, each MLP and its down projection (whose input *is* the neuron activations), MoE routers and loop passes. Check what it found with:

```bash
cortexlens inspect --model <id-or-path>
```

**2. Unusual architecture: point it at the right modules.**

```bash
cortexlens run --model ./my-model --layers-path model.blocks --mlp-attr ffn --down-attr w_out --router-attr router
```

**3. Anything else: write an adapter.** Subclass `Adapter`, yield one `Step` per token, and run it with `--backend my_module:MyAdapter`. See [`docs/ADAPTERS.md`](docs/ADAPTERS.md) and [`examples/custom_adapter.py`](examples/custom_adapter.py).

Loaded through [Unsloth](https://github.com/unslothai/unsloth)? Use the Unsloth backend, or see [`examples/inkling_unsloth.py`](examples/inkling_unsloth.py) to control the load yourself:

```bash
cortexlens run --backend unsloth --model <hf-id-or-local-path>
```

At startup the adapter runs one tiny probe pass. It counts loop passes before you type anything, and if a fused kernel skips the MLP down projection, it falls back to showing residual-stream dims.

From a notebook, with a model you already have loaded:

```python
from cortexlens import serve
from cortexlens.adapters.hf import HFAdapter

serve(HFAdapter(hf_model=model, tokenizer=tokenizer))
```

## Compare two models (or two prompts)

Set **temp** to 0 in the viewer, run a prompt, and click **⤓ Export run**. Do the same on the other model, then:

```bash
cortexlens compare original.json edited.json --plan edit_plan.json --labels original edited
```

This writes a self-contained HTML report containing:
- the share of routing weight that went to a set of experts (e.g. ones you biased in a router edit), split into prelude, each loop pass and coda
- a layer × expert difference map you can filter by loop pass
- the experts whose selection rate changed most
- where the two generated texts diverge

`--plan` accepts a router-edit plan (`{"layers": [{"layer", "experts"}]}`) or a plain `{"layer": [experts]}` map, and can be omitted.

## Case study: a router edit on Inkling-2-Mini

In [inkling-loop-interp](https://github.com/rohithsunnymathew/inkling-loop-interp) I picked 4 "security-preferring" experts per layer by contrasting routing on security vs general multiple-choice questions, then tried a training-free edit: add +0.1 to those experts' router bias (`exp_probs_b`). Accuracy on CyberMetric barely moved. cortexlens was built partly to see *why*.

`examples/router_edit_ab.sh` checks the bias values in both GGUFs, records the same prompts on the original and edited models at temperature 0 (chat template applied, thinking effort `none`), and writes the comparison reports.

| Share of routing weight on the biased experts | Original | Edited +0.1 |
|---|---|---|
| Security prompt (phishing email triage) | 9.7% | 15.1% |
| Control prompt (sourdough starter) | 1.0% | 4.0% |
| Fair share if routing ignored them | 3.1% | |

What it showed:

- **The selection is genuinely selective.** Before any edit, those experts get about 9× more weight on security text than on unrelated text.
- **The edit moves traffic, mostly to on-topic text.** Security gains +5.4 pts against +2.9 on the control. Most of the shift is in the prelude and the loop passes; the coda barely changes.
- **It changes routing much more than output.** Both models write essentially the same reasoning: the control matches word-for-word for 38 tokens, and the security answer differs only in wording. A selection-only bias reroutes tokens without adding knowledge, which fits the flat benchmark results.
- **Prompt format matters.** Run without the chat template, the edited model switched into writing exam questions ("Question 2: …"). In proper chat mode that disappeared. Without the side-by-side, it would have looked like a finding about the experts.

Caveats: one security and one control prompt, 96 tokens each (all within the reasoning block), a single delta. It's a sanity check, not a benchmark.

## What you're looking at

| Visual | Meaning |
|---|---|
| Disc / shell | One decoder layer (bottom/inner = layer 0) |
| Bright point | One of that layer's top-k most active neurons for this token (`|activation|`, scaled by the layer's activity relative to its running average) |
| Coloured node on a pillar | An MoE expert. It flares with the router's weight when selected |
| Synapse line | Links the strongest neurons of consecutive layers (a visual cue, not a weight-level circuit) |
| Ripple / colour change | A new loop pass in a looped model |
| Heatmap | Layer × expert routing (MoE) or layer × neuron band (dense) |

**Neuron source.** For dense models, the points are true MLP neurons (the input to the down projection). For MoE models, experts don't share one neuron space, so the points show residual-stream dimensions instead and the routing carries the expert story. The header tells you which one you're seeing.

**A note on interpretation.** This is an intuitive view of *where* activity happens, not proof of *what* a neuron means. Single neurons are often polysemantic. Pair it with proper tools (probes, SAEs, activation patching) before drawing conclusions.

## How it works

```
model ──hooks──▶ Adapter ──Step events──▶ FastAPI websocket ──▶ three.js viewer
         (hf / mlx / mock / yours)        (one JSON per token)    (bloom, morph, replay)
```

Every backend emits the same small wire format (`cortexlens/events.py`), so the viewer never changes when you add a model:

```json
{"type": "step", "token_index": 3, "text": " brain",
 "records": [{"layer": 0, "loop": 0, "neurons": [[1834, 1.0], [77, 0.62]], "experts": [[5, 0.71], [12, 0.29]], "strength": 0.58}]}
```

## Security notes

- The server binds to `127.0.0.1` by default. Use `--host 0.0.0.0` only on a network you trust: anyone who can reach it can run prompts on your model.
- `--trust-remote-code` lets a model repo execute its own Python. It is off by default, so only enable it for repos you trust.
- three.js is vendored, so the viewer makes no third-party network requests.

## Keyboard

`space` replays the last token · `o` toggles tower/orb · `r` toggles auto-rotate · drag to orbit · scroll to zoom

## Development

```bash
pip install -e ".[hf,dev]"
pytest
```

Tests use tiny randomly initialised Llama, GPT-2, Mixtral and Qwen2-MoE models, so they need no downloads. The llama.cpp tests also need the helper built and tiny GGUFs from llama.cpp's `tests/test-llama-archs -o DIR` (set `CORTEXLENS_TEST_GGUF_DIR`); they skip otherwise.

## Roadmap

- Side-by-side prompt comparison (e.g. benign vs injection attempt)
- Attention-head view
- SAE feature overlay
- Ollama adapter

## License

MIT. Bundles [three.js](https://threejs.org) (MIT).
