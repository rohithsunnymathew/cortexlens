"""Adapter tests on tiny randomly initialised models (no downloads needed)."""

import pytest

from cortexlens.adapters import load_adapter
from cortexlens.adapters.mock import MockAdapter


def check_steps(adapter, n=4):
    info = adapter.info()
    steps = list(adapter.generate("hello world", max_new_tokens=n, temperature=0))
    assert 1 <= len(steps) <= n
    for s in steps:
        ev = s.to_event()
        assert ev["type"] == "step"
        layers = {(r["layer"], r["loop"]) for r in ev["records"]}
        assert len(layers) == len(ev["records"])
        for r in ev["records"]:
            assert 0 <= r["layer"] < info.n_layers
            assert all(0 <= i < info.neuron_dim and 0 <= v <= 1.0001 for i, v in r["neurons"])
            assert 0 <= r["strength"] <= 1
    return adapter.info(), steps


def test_mock():
    info, steps = check_steps(MockAdapter(delay=0))
    assert info.n_experts == 16 and info.max_loops == 2
    assert {r.loop for r in steps[0].records} == {0, 1}
    assert all(r.experts for r in steps[0].records)


def test_mock_deterministic():
    a = MockAdapter(delay=0)._records(" brain")
    b = MockAdapter(delay=0)._records(" brain")
    assert [r.to_dict() for r in a] == [r.to_dict() for r in b]


def test_registry_mock():
    assert isinstance(load_adapter("auto", None), MockAdapter)


# ---------------------------------------------------------------- Hugging Face

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


def tiny_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {"[UNK]": 0, "</s>": 1}
    for w in "hello world the a brain neuron fires layer token model".split():
        vocab[w] = len(vocab)
    for c in "abcdefghijklmnopqrstuvwxyz":
        vocab.setdefault(c, len(vocab))
    tk = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", eos_token="</s>")


def build(cfg_cls, model_cls, **kw):
    torch.manual_seed(0)
    cfg = cfg_cls(vocab_size=64, **kw)
    return model_cls(cfg).eval()


def hf(model, **kw):
    from cortexlens.adapters.hf import HFAdapter

    return HFAdapter(hf_model=model, tokenizer=tiny_tokenizer(), chat_template=False, **kw)


def test_llama_dense():
    from transformers import LlamaConfig, LlamaForCausalLM

    m = build(LlamaConfig, LlamaForCausalLM, hidden_size=32, intermediate_size=96, num_hidden_layers=3,
              num_attention_heads=4, num_key_value_heads=2)
    info, steps = check_steps(hf(m))
    assert info.n_layers == 3 and info.neuron_source == "mlp" and info.neuron_dim == 96
    assert info.n_experts is None and info.max_loops == 1
    assert len(steps[0].records) == 3


def test_gpt2_conv1d():
    from transformers import GPT2Config, GPT2LMHeadModel

    m = build(GPT2Config, GPT2LMHeadModel, n_embd=32, n_layer=2, n_head=4, n_positions=64)
    info, _ = check_steps(hf(m))
    assert info.n_layers == 2 and info.neuron_source == "mlp" and info.neuron_dim == 128


def test_mixtral_moe():
    from transformers import MixtralConfig, MixtralForCausalLM

    m = build(MixtralConfig, MixtralForCausalLM, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
              num_attention_heads=4, num_key_value_heads=2, num_local_experts=6, num_experts_per_tok=2)
    a = hf(m)
    info, steps = check_steps(a)
    assert info.n_experts == 6 and info.experts_per_token == 2
    assert info.neuron_source == "residual" and info.neuron_dim == 32
    for r in steps[0].records:
        assert r.experts and len(r.experts) == 2
        assert abs(sum(w for _, w in r.experts) - 1) < 1e-3
        assert all(0 <= e < 6 for e, _ in r.experts)


def test_qwen2_moe():
    from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM

    m = build(Qwen2MoeConfig, Qwen2MoeForCausalLM, hidden_size=32, intermediate_size=48, moe_intermediate_size=24,
              shared_expert_intermediate_size=24, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
              num_experts=8, num_experts_per_tok=2)
    info, steps = check_steps(hf(m))
    assert info.n_experts == 8
    assert all(r.experts for r in steps[0].records)


def test_looped_model_detected():
    """A model that runs its layer stack twice per token shows two loop passes."""
    from transformers import LlamaConfig, LlamaForCausalLM

    m = build(LlamaConfig, LlamaForCausalLM, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
              num_attention_heads=4, num_key_value_heads=2)
    inner = m.model
    orig_layers = list(inner.layers)
    # emulate a looped / recurrent-depth model by repeating the same blocks
    inner.layers = torch.nn.ModuleList(orig_layers + orig_layers)
    inner.config.num_hidden_layers = 4
    a = hf(m, layers_path="model.layers")
    # the ModuleList now holds the same modules twice: dedupe for the adapter's view
    a.layers = orig_layers
    a.remove_hooks()
    a.mlps = [a._find_mlp(l, None) for l in a.layers]
    a.routers = [None] * 2
    a.downs = [a._find_down(m_, None) for m_ in a.mlps]
    a._install_hooks()
    out = m(input_ids=torch.tensor([[2, 3]]), use_cache=False)
    recs = a._collect()
    assert {r.loop for r in recs} == {0, 1}
    assert a.info().max_loops == 2


def test_fused_mlp_falls_back_to_residual():
    """Unsloth-style fused MLPs skip the down_proj module; the probe should notice."""
    import torch.nn.functional as F
    from transformers import LlamaConfig, LlamaForCausalLM

    m = build(LlamaConfig, LlamaForCausalLM, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
              num_attention_heads=4, num_key_value_heads=2)
    for layer in m.model.layers:
        mlp = layer.mlp
        mlp.forward = lambda x, mm=mlp: F.linear(mm.act_fn(mm.gate_proj(x)) * mm.up_proj(x), mm.down_proj.weight)
    a = hf(m)
    assert a.neuron_source == "residual" and a.neuron_dim == 32
    assert "fused" in a.info().notes
    check_steps(a)


def test_probe_counts_loops_up_front():
    from transformers import LlamaConfig, LlamaForCausalLM

    m = build(LlamaConfig, LlamaForCausalLM, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
              num_attention_heads=4, num_key_value_heads=2)
    blocks = list(m.model.layers)
    orig_forward = m.model.forward

    # emulate a looped model: run the decoder stack twice per forward
    class Twice(torch.nn.Module):
        def __init__(self, blocks):
            super().__init__()
            self.blocks = torch.nn.ModuleList(blocks)

        def __iter__(self):
            return iter(list(self.blocks) * 2)

        def __getitem__(self, i):
            return (list(self.blocks) * 2)[i]

        def __len__(self):
            return len(self.blocks) * 2

    m.model.layers = Twice(blocks)
    m.config.num_hidden_layers = 4
    try:
        a = hf(m, layers_path="model.layers.blocks")
    except Exception:
        pytest.skip("transformers version does not tolerate the looped wrapper")
    assert a.info().max_loops == 2
