"""llama.cpp / GGUF adapter.

Drives the small native helper `cortexlens-llama` (built from native/ against
your llama.cpp checkout). It reads activations straight out of llama.cpp's
compute graph, so it works with any architecture llama.cpp supports, including
quantised and looped models such as Inkling-2-Mini.

    ./native/build.sh                                  # once
    cortexlens run --backend llamacpp --model model.gguf
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Iterator, Optional

from ..events import LayerRecord, ModelInfo, Step
from .base import Adapter

BIN_NAME = "cortexlens-llama"


def compile_chat_template(source: str):
    """Compile a Hugging Face style chat template with the extras HF templates rely on:
    loop controls, {% generation %} blocks, tojson(sort_keys/separators), raise_exception, strftime_now."""
    from jinja2 import nodes
    from jinja2.ext import Extension
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    class GenerationTag(Extension):  # HF marks assistant spans with {% generation %}; render its body as-is
        tags = {"generation"}

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
            return nodes.Scope(body, lineno=lineno)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    def raise_exception(message):
        raise ValueError(message)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=[GenerationTag, "jinja2.ext.loopcontrols"])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
    return env.from_string(source)


def find_binary(explicit: Optional[str] = None) -> str:
    candidates = [explicit, os.environ.get("CORTEXLENS_LLAMA_BIN"),
                  str(Path(__file__).resolve().parent.parent / "bin" / BIN_NAME), shutil.which(BIN_NAME)]
    for c in candidates:
        if c and Path(c).is_file() and os.access(c, os.X_OK):
            return c
    raise FileNotFoundError(
        f"{BIN_NAME} not found. Build it once with ./native/build.sh "
        "(set LLAMA_CPP_DIR to your llama.cpp checkout), or pass --llama-bin."
    )


class LlamaCppAdapter(Adapter):
    def __init__(
        self,
        model: str,
        *,
        llama_bin: Optional[str] = None,
        n_ctx: int = 4096,
        n_gpu_layers: int = 99,
        neurons: str = "auto",
        chat_template: bool = True,
        top_k_neurons: int = 48,
        verbose: bool = False,
        reasoning_effort=None,
        **_ignored,
    ):
        super().__init__(top_k_neurons)
        self.model_path = os.path.expanduser(model)
        if not Path(self.model_path).is_file():
            raise FileNotFoundError(f"GGUF file not found: {self.model_path}")
        cmd = [find_binary(llama_bin), "-m", self.model_path, "-c", str(n_ctx), "-ngl", str(n_gpu_layers),
               "--top-k", str(top_k_neurons), "--neurons", neurons]
        if verbose:
            cmd.append("-v")
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        self._lock = threading.Lock()
        first = self._read()
        if first.get("type") == "error":
            raise RuntimeError(first.get("message"))
        self.meta = first
        self.use_template = chat_template
        self.reasoning_effort = reasoning_effort
        self._template, self.template_error = None, None
        if chat_template and first.get("chat_template"):
            try:
                self._template = compile_chat_template(first["chat_template"])
            except Exception as exc:  # loud, not silent: a raw prompt changes model behaviour a lot
                self.template_error = f"{type(exc).__name__}: {exc}"
                print(f"warning: chat template could not be compiled ({self.template_error}); using raw prompts",
                      file=sys.stderr)

    def _read(self) -> dict:
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"{BIN_NAME} exited (code {self.proc.poll()}); rerun with --verbose to see llama.cpp logs")
        return json.loads(line)

    def info(self) -> ModelInfo:
        m = self.meta
        n_exp = m.get("n_expert") or None
        return ModelInfo(
            name=m.get("name") or Path(self.model_path).stem,
            backend="llamacpp",
            n_layers=int(m["n_layers"]),
            neuron_dim=int(m["neuron_dim"]),
            neuron_source=m.get("neuron_source", "residual"),
            n_experts=n_exp,
            experts_per_token=m.get("n_expert_used") or None if n_exp else None,
            max_loops=int(m.get("max_loops", 1)),
            notes=f"arch {m.get('arch')}",
        )

    def describe(self) -> str:
        m = self.meta
        experts = f"{m['n_expert']} (top-{m['n_expert_used']})" if m.get("n_expert") else "- (dense)"
        return "\n".join([
            f"model:          {m.get('name')}  ({m.get('arch')})",
            f"layers:         {m['n_layers']} physical",
            f"loop passes:    {m.get('max_loops', 1)}",
            f"experts:        {experts}",
            f"neuron source:  {m.get('neuron_source')} ({m.get('neuron_dim')} dims)",
            f"chat template:  {'yes' if self._template else 'NO, raw prompts' + (f' ({self.template_error})' if self.template_error else '')}",
            f"effort:         {self.reasoning_effort if self.reasoning_effort is not None else 'template default'}",
        ])

    def _render(self, prompt: str) -> tuple[str, bool]:
        if self._template is None:
            return prompt, True
        kw = dict(messages=[{"role": "user", "content": prompt}], add_generation_prompt=True,
                  bos_token="", eos_token="", tools=None)
        if self.reasoning_effort is not None:
            kw["reasoning_effort"] = self.reasoning_effort
        try:
            return self._template.render(**kw), False  # template supplies any BOS it wants
        except Exception as exc:
            if self.template_error is None:
                self.template_error = f"{type(exc).__name__}: {exc}"
                print(f"warning: chat template failed to render ({self.template_error}); using raw prompt",
                      file=sys.stderr)
            return prompt, True

    def generate(self, prompt: str, max_new_tokens: int = 64, temperature: float = 0.7,
                 stop: Optional[threading.Event] = None) -> Iterator[Step]:
        text, add_bos = self._render(prompt)
        data = text.encode("utf-8")
        with self._lock:
            self.proc.stdin.write(f"GEN {max_new_tokens} {temperature} {int(add_bos)} {len(data)}\n".encode() + data)
            self.proc.stdin.flush()
            finished = False
            try:
                yield from self._stream(stop)
                finished = True
            finally:
                if not finished:  # consumer went away mid-stream: stop and drain so the pipe stays in sync
                    self.proc.stdin.write(b"STOP\n")
                    self.proc.stdin.flush()
                    while self._read().get("type") != "done":
                        pass

    def _stream(self, stop):
        stop_sent = False
        while True:
            ev = self._read()
            t = ev.get("type")
            if t == "done":
                return
            if t == "error":
                raise RuntimeError(ev.get("message"))
            if t != "step":
                continue
            records = [
                LayerRecord(
                    layer=r["layer"], loop=r["loop"], order=r.get("order"),
                    neurons=self.normalise_topk([i for i, _ in r["neurons"]], [v for _, v in r["neurons"]]),
                    experts=[(int(e), float(w)) for e, w in r["experts"]] if "experts" in r else None,
                    strength=self.strength(r["layer"] * 64 + r["loop"], float(r.get("norm", 0.0))),
                )
                for r in ev["records"]
            ]
            yield Step(ev["token_index"], ev["token_id"], ev["text"], records)
            if stop is not None and stop.is_set() and not stop_sent:
                self.proc.stdin.write(b"STOP\n")
                self.proc.stdin.flush()
                stop_sent = True

    def close(self):
        try:
            self.proc.stdin.write(b"QUIT\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()
