"""cortexlens command line.

    cortexlens demo                              synthetic model, no downloads
    cortexlens run --model Qwen/Qwen2.5-0.5B     any Hugging Face causal LM
    cortexlens run --model mlx-community/...     Apple MLX (auto-detected on Macs)
    cortexlens run --backend unsloth --model unsloth/...   load through Unsloth
    cortexlens run --model path/to/model.gguf    llama.cpp (build native helper first)
    cortexlens inspect --model <id>              show what auto-detection found
    cortexlens record --model m --prompt "..." -o run.json   headless run + export
    cortexlens compare a.json b.json --plan p.json   routing differences between two runs
"""

from __future__ import annotations

import argparse
import threading
import webbrowser


def _common(p: argparse.ArgumentParser):
    p.add_argument("--model", "-m", help="Hugging Face id or local path")
    p.add_argument("--backend", default="auto", help="auto | hf | llamacpp | unsloth | mlx | mock | package.module:AdapterClass")
    p.add_argument("--device", help="cuda | mps | cpu (default: best available)")
    p.add_argument("--dtype", help="float16 | bfloat16 | float32")
    p.add_argument("--layers-path", help="dotted path to the decoder layer list, e.g. model.layers")
    p.add_argument("--mlp-attr", help="attribute of a layer holding its MLP, e.g. mlp")
    p.add_argument("--down-attr", help="attribute of the MLP whose input is the neurons, e.g. down_proj")
    p.add_argument("--router-attr", help="attribute of the MLP holding the MoE router, e.g. gate")
    p.add_argument("--trust-remote-code", action="store_true",
                   help="allow model repos to run their own Python code (only for repos you trust)")
    p.add_argument("--no-chat-template", action="store_true", help="feed the raw prompt, no chat template")
    p.add_argument("--top-k", type=int, default=48, help="neurons reported per layer per token")
    p.add_argument("--llama-bin", help="llamacpp backend: path to the cortexlens-llama helper")
    p.add_argument("--ctx", type=int, help="llamacpp backend: context size (default 4096)")
    p.add_argument("--ngl", type=int, help="llamacpp backend: layers to offload to GPU/Metal (default 99)")
    p.add_argument("--neurons", choices=["auto", "residual"], help="llamacpp backend: neuron source")
    p.add_argument("--verbose", action="store_true", help="show backend logs")
    p.add_argument("--effort", help="reasoning_effort passed to the chat template (e.g. none, low, high, or 0-0.99)")
    p.add_argument("--load-in-4bit", action="store_true", help="unsloth backend: load 4-bit quantised")
    p.add_argument("--max-seq-length", type=int, help="unsloth backend: max sequence length (default 4096)")


def _adapter_kwargs(a) -> dict:
    kw = dict(top_k_neurons=a.top_k)
    for name in ("device", "dtype", "layers_path", "mlp_attr", "down_attr", "router_attr"):
        if getattr(a, name, None):
            kw[name] = getattr(a, name)
    if a.trust_remote_code:
        kw["trust_remote_code"] = True
    if a.no_chat_template:
        kw["chat_template"] = False
    for flag, key in (("llama_bin", "llama_bin"), ("ctx", "n_ctx"), ("ngl", "n_gpu_layers"), ("neurons", "neurons")):
        if getattr(a, flag, None) is not None:
            kw[key] = getattr(a, flag)
    if getattr(a, "verbose", False):
        kw["verbose"] = True
    if getattr(a, "effort", None) is not None:
        e = a.effort
        try:
            e = float(e)
        except ValueError:
            pass
        kw["reasoning_effort"] = e
    if a.backend == "unsloth":
        kw["load_in_4bit"] = a.load_in_4bit
        if a.max_seq_length:
            kw["max_seq_length"] = a.max_seq_length
    return kw


def main(argv=None):
    parser = argparse.ArgumentParser(prog="cortexlens", description="Watch an LLM think, in 3D.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="serve the viewer for a model")
    _common(run)
    run.add_argument("--host", default="127.0.0.1", help="bind address (keep 127.0.0.1 unless you mean to expose it)")
    run.add_argument("--port", type=int, default=7860)
    run.add_argument("--no-browser", action="store_true")

    demo = sub.add_parser("demo", help="run the viewer with a synthetic model")
    demo.add_argument("--port", type=int, default=7860)
    demo.add_argument("--no-browser", action="store_true")

    insp = sub.add_parser("inspect", help="print what auto-detection finds in a model")
    _common(insp)

    rec = sub.add_parser("record", help="run prompts headless and save exports (same format as the viewer's Export run)")
    _common(rec)
    rec.add_argument("--prompt", action="append", required=True, help="prompt text (repeatable)")
    rec.add_argument("-o", "--out", action="append", required=True, help="output JSON, one per --prompt")
    rec.add_argument("--temp", type=float, default=0.0)
    rec.add_argument("--max-tokens", type=int, default=64)

    cmp_ = sub.add_parser("compare", help="compare two exported runs (viewer → Export run) as an HTML report")
    cmp_.add_argument("run_a")
    cmp_.add_argument("run_b")
    cmp_.add_argument("--plan", help="router-edit plan JSON listing the biased experts per layer")
    cmp_.add_argument("--labels", nargs=2, default=["original", "edited"], metavar=("A", "B"))
    cmp_.add_argument("--tokens", type=int, help="only compare the first N tokens")
    cmp_.add_argument("-o", "--out", default="cortexlens-compare.html")
    cmp_.add_argument("--no-browser", action="store_true")

    a = parser.parse_args(argv)

    if a.cmd == "compare":
        from pathlib import Path

        from .compare import write_report

        s = write_report(a.run_a, a.run_b, a.out, a.plan, tuple(a.labels), a.tokens)
        print(f"compared {s['tokens']} tokens (identical path for {s['same_prefix']})")
        if s["has_plan"]:
            print(f"biased-expert weight: {a.labels[0]} {100 * s['share_a']['all']:.1f}%  →  "
                  f"{a.labels[1]} {100 * s['share_b']['all']:.1f}%")
        print(f"report: {Path(a.out).resolve()}")
        if not a.no_browser:
            webbrowser.open(Path(a.out).resolve().as_uri())
        return

    from .adapters import load_adapter

    if a.cmd == "record":
        if len(a.prompt) != len(a.out):
            parser.error("give one -o per --prompt")
        from .record import record_run

        adapter = load_adapter(a.backend, a.model, **_adapter_kwargs(a))
        for prompt, out in zip(a.prompt, a.out):
            run = record_run(adapter, prompt, out, a.temp, a.max_tokens)
            print(f"saved {out}: {len(run['steps'])} tokens · {run['text'][:70]!r}")
        if hasattr(adapter, "close"):
            adapter.close()
        return

    if a.cmd == "demo":
        adapter, host = load_adapter("mock", None), "127.0.0.1"
    elif a.cmd == "inspect":
        adapter = load_adapter(a.backend, a.model, **_adapter_kwargs(a))
        print(adapter.describe() if hasattr(adapter, "describe") else adapter.info())
        return
    else:
        if not a.model and a.backend in ("auto", "hf", "mlx"):
            parser.error("--model is required (or use `cortexlens demo`)")
        print(f"loading {a.model} …")
        adapter, host = load_adapter(a.backend, a.model, **_adapter_kwargs(a)), a.host
        if hasattr(adapter, "describe"):
            print(adapter.describe())

    import uvicorn

    from .server import create_app

    url = f"http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{a.port}"
    print(f"\n  cortexlens → {url}\n")
    if not a.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(create_app(adapter), host=host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
