import json

from cortexlens.adapters.mock import MockAdapter
from cortexlens.compare import build_report


def export(adapter, prompt, path, bias=None):
    steps = []
    for s in adapter.generate(prompt, max_new_tokens=8):
        ev = s.to_event()
        if bias:
            for r in ev["records"]:
                r["experts"][-1][0] = bias[r["layer"]]
        steps.append(ev)
    info = adapter.info().to_event()
    path.write_text(json.dumps({"format": "cortexlens-run/1", "model": info, "prompt": prompt,
                                "temperature": 0, "steps": steps}))


def test_compare_report(tmp_path):
    m = MockAdapter(delay=0)
    bias = {l: 3 for l in range(m.n_layers)}
    export(m, "phishing", tmp_path / "a.json")
    export(m, "phishing", tmp_path / "b.json", bias=bias)
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"layers": [{"layer": l, "experts": [3]} for l in range(m.n_layers)]}))
    page, s = build_report(str(tmp_path / "a.json"), str(tmp_path / "b.json"), str(plan))
    assert s["share_b"]["all"] > s["share_a"]["all"]
    assert s["same_prefix"] == s["tokens"] == 8
    assert "loop pass 2" in s["segments"]
    assert "<script>" in page and "%%" not in page
