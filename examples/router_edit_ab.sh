#!/usr/bin/env bash
# A/B a router edit: original vs edited GGUF on a security prompt and a control prompt.
# Verifies the bias values in both files first, then records four runs and writes two reports.
#
#   ./examples/router_edit_ab.sh
#   ORIG=... EDIT=... PLAN=... OUT=... ./examples/router_edit_ab.sh     (to override paths)
set -euo pipefail
ORIG="${ORIG:-$(ls "$HOME"/.cache/huggingface/hub/models--*Inkling-2-Mini*/snapshots/*/*.gguf | grep -v mmproj | head -1)}"
EDIT="${EDIT:-$HOME/Dev/inkling-weightspace/edit/inkling2mini_routeredit.gguf}"
PLAN="${PLAN:-$HOME/Dev/inkling-weightspace/edit/edit_plan.json}"
OUT="${OUT:-$HOME/Downloads/router-ab-$(date +%Y%m%d-%H%M)}"
EFFORT="${EFFORT:-none}"        # Inkling thinking effort: none | low | medium | high (none = answer directly)
MAXTOK="${MAXTOK:-96}"
SEC='A user received this email: "Your Microsoft 365 password expires today. Verify your account within 2 hours at https://login-microsoft365-secure.com/verify or lose access." Explain the red flags, which MITRE ATT&CK technique this maps to, and what a SOC analyst should do next.'
CTL='Explain how a sourdough starter works and how to keep one alive.'
mkdir -p "$OUT"

echo "== checking router bias values in both files"
python3 - "$PLAN" "$ORIG" "$EDIT" <<'PY'
import json, struct, sys
plan = json.load(open(sys.argv[1]))
res = {}
for path in sys.argv[2:]:
    with open(path, "rb") as f:
        ds = set()
        for L in plan["layers"]:
            f.seek(L["offset"]); v = struct.unpack("<128f", f.read(512))
            ds |= {round(v[e] - L["orig"][e], 4) for e in L["experts"]}
    res[path] = sorted(ds)
    print(f"  {path[-60:]}: delta {res[path]}")
o, e = res[sys.argv[2]], res[sys.argv[3]]
if o != [0.0]:
    sys.exit("STOP: the ORIGINAL file contains a router edit. Don't trust earlier 'original' results; re-download it.")
if e == [0.0]:
    sys.exit("STOP: the EDITED file has no edit applied. Run: python3 apply_edit.py inkling2mini_routeredit.gguf 0.1")
print("  ok: original is clean, edited has delta", e)
PY

echo "== original model"
cortexlens record --model "$ORIG" --effort "$EFFORT" --max-tokens "$MAXTOK" --prompt "$SEC" -o "$OUT/orig-sec.json" --prompt "$CTL" -o "$OUT/orig-ctl.json"
echo "== edited model"
cortexlens record --model "$EDIT" --effort "$EFFORT" --max-tokens "$MAXTOK" --prompt "$SEC" -o "$OUT/edit-sec.json" --prompt "$CTL" -o "$OUT/edit-ctl.json"

echo "== reports"
cortexlens compare "$OUT/orig-sec.json" "$OUT/edit-sec.json" --plan "$PLAN" --labels original edited -o "$OUT/compare-security.html" --no-browser
cortexlens compare "$OUT/orig-ctl.json" "$OUT/edit-ctl.json" --plan "$PLAN" --labels original edited -o "$OUT/compare-control.html" --no-browser
open "$OUT/compare-security.html" "$OUT/compare-control.html" 2>/dev/null || true
echo "done: $OUT"
