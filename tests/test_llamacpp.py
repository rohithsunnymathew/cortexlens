"""llama.cpp backend tests. Need the native helper (./native/build.sh) and tiny GGUFs.

Generate the GGUFs with llama.cpp's tests/test-llama-archs (`-o DIR`) and point
CORTEXLENS_TEST_GGUF_DIR at them; tests skip otherwise.
"""

import os
from pathlib import Path

import pytest

from cortexlens.adapters.llamacpp import find_binary

GGUF_DIR = Path(os.environ.get("CORTEXLENS_TEST_GGUF_DIR", "/tmp/gg"))

try:
    find_binary()
except FileNotFoundError:
    pytest.skip("cortexlens-llama helper not built", allow_module_level=True)


def adapter(name):
    path = GGUF_DIR / name
    if not path.exists():
        pytest.skip(f"{path} missing")
    from cortexlens.adapters.llamacpp import LlamaCppAdapter

    return LlamaCppAdapter(str(path), n_ctx=512, chat_template=False)


def test_dense():
    a = adapter("llama-dense.gguf")
    info = a.info()
    assert info.neuron_source == "mlp" and info.n_experts is None and info.max_loops == 1
    steps = list(a.generate("hello", max_new_tokens=3, temperature=0))
    assert len(steps) == 3
    for s in steps:
        assert [r.layer for r in s.records] == list(range(info.n_layers))
        assert all(r.experts is None for r in s.records)
        assert all(0 <= i < info.neuron_dim for r in s.records for i, _ in r.neurons)
    a.close()


def test_moe():
    a = adapter("qwen3moe-moe.gguf")
    info = a.info()
    assert info.n_experts and info.neuron_source == "expert_mlp"
    # long prompt: the first token comes from a multi-token prefill, where topk is a strided view
    steps = list(a.generate("hello world " * 20, max_new_tokens=2, temperature=0))
    for s in steps:
        for r in s.records:
            assert r.experts and abs(sum(w for _, w in r.experts) - 1) < 1e-3 and r.neurons
        assert all(0 <= i < info.neuron_dim for i, _ in r.neurons)
    a.close()


def test_inkling_loop_order():
    """inkling2_loop: prelude, core x passes, coda, reported in execution order."""
    a = adapter("inkling2_loop-moe.gguf")
    info = a.info()
    assert info.max_loops == 2 and info.n_experts
    (s,) = list(a.generate("hello world " * 20, max_new_tokens=1, temperature=0))
    seq = [(r.layer, r.loop) for r in sorted(s.records, key=lambda r: r.order)]
    assert seq == [(0, 0), (1, 0), (1, 1), (2, 0)]
    assert all(r.experts and r.neurons for r in s.records)
    a.close()


def test_stop_midstream_keeps_pipe_in_sync():
    a = adapter("llama-dense.gguf")
    gen = a.generate("hello", max_new_tokens=50, temperature=0)
    next(gen)
    gen.close()  # consumer walks away
    assert len(list(a.generate("hello", max_new_tokens=2, temperature=0))) == 2
    a.close()
