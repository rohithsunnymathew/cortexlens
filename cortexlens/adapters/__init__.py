"""Adapter registry.

Built-in backends: "hf" (PyTorch / Transformers), "unsloth" (Unsloth-loaded HF models),
"llamacpp" (any GGUF via llama.cpp), "mlx" (Apple MLX), "mock".
Bring your own: pass `--backend my_pkg.my_module:MyAdapter`.
"""

from __future__ import annotations

import importlib
import importlib.util
import platform

from .base import Adapter

__all__ = ["Adapter", "load_adapter", "pick_backend"]


def pick_backend(model: str | None) -> str:
    if not model or model == "mock":
        return "mock"
    if model.lower().endswith(".gguf"):
        return "llamacpp"
    if "mlx" in model.lower() and platform.system() == "Darwin" and importlib.util.find_spec("mlx_lm"):
        return "mlx"
    return "hf"


def load_adapter(backend: str, model: str | None, **kwargs) -> Adapter:
    backend = backend if backend != "auto" else pick_backend(model)
    if backend == "mock":
        from .mock import MockAdapter

        return MockAdapter(**kwargs)
    if backend == "hf":
        from .hf import HFAdapter

        return HFAdapter(model, **kwargs)
    if backend == "unsloth":  # load with Unsloth, then hook it like any HF model
        from unsloth import FastLanguageModel

        from .hf import HFAdapter

        hf_model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model,
            max_seq_length=kwargs.pop("max_seq_length", 4096),
            load_in_4bit=kwargs.pop("load_in_4bit", False),
            trust_remote_code=kwargs.pop("trust_remote_code", False),
        )
        FastLanguageModel.for_inference(hf_model)
        kwargs.pop("device", None), kwargs.pop("dtype", None)
        return HFAdapter(model, hf_model=hf_model, tokenizer=tokenizer, **kwargs)
    if backend == "llamacpp":
        from .llamacpp import LlamaCppAdapter

        return LlamaCppAdapter(model, **kwargs)
    if backend == "mlx":
        from .mlx import MLXAdapter

        return MLXAdapter(model, **kwargs)
    if ":" in backend:  # custom adapter: "package.module:ClassName"
        mod_name, cls_name = backend.split(":", 1)
        cls = getattr(importlib.import_module(mod_name), cls_name)
        if not issubclass(cls, Adapter):
            raise TypeError(f"{backend} must subclass cortexlens.adapters.Adapter")
        return cls(model, **kwargs)
    raise ValueError(f"Unknown backend {backend!r} (use hf, llamacpp, unsloth, mlx, mock or module:Class)")
