"""Watch Inkling-2-Mini (or any Unsloth-loaded model) think.

Use this when you want full control over how Unsloth loads the model, e.g. the
exact same `from_pretrained` call you already use in your experiments.

    python examples/inkling_unsloth.py --model <hf-id-or-local-path>

The quick alternative is the built-in backend:

    cortexlens run --backend unsloth --model <hf-id-or-local-path>
"""

import argparse

from unsloth import FastLanguageModel  # import unsloth before transformers

from cortexlens import serve
from cortexlens.adapters.hf import HFAdapter

p = argparse.ArgumentParser()
p.add_argument("--model", required=True, help="HF id or local folder Unsloth downloaded/saved")
p.add_argument("--max-seq-length", type=int, default=4096)
p.add_argument("--load-in-4bit", action="store_true")
p.add_argument("--trust-remote-code", action="store_true")
p.add_argument("--port", type=int, default=7860)
a = p.parse_args()

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=a.model,
    max_seq_length=a.max_seq_length,
    load_in_4bit=a.load_in_4bit,
    trust_remote_code=a.trust_remote_code,
)
FastLanguageModel.for_inference(model)

adapter = HFAdapter(a.model, hf_model=model, tokenizer=tokenizer)
print(adapter.describe())  # check: layers found? loop passes = 2+? router found?
serve(adapter, port=a.port)
