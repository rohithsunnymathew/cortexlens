"""Headless runs: generate and save the same JSON the viewer's "Export run" produces."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .adapters import Adapter


def record_run(adapter: Adapter, prompt: str, out: str, temperature: float = 0.0, max_new_tokens: int = 64) -> dict:
    started = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    steps = [s.to_event() for s in adapter.generate(prompt, max_new_tokens, temperature)]
    for s in steps:
        s.pop("type", None)
    info = adapter.info().to_event()
    run = {
        "format": "cortexlens-run/1",
        "model": info,
        "model_path": getattr(adapter, "model_path", None),
        "prompt": prompt,
        "temperature": temperature,
        "max_new_tokens": max_new_tokens,
        "started": started,
        "text": "".join(s["text"] for s in steps),
        "steps": steps,
    }
    Path(out).write_text(json.dumps(run))
    return run
