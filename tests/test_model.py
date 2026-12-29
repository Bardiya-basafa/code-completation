import math

import pytest
import torch
import torch.nn.functional as F

from src.config import ModelConfig
from src.model import GPT

VARIANTS = [("rope", "swiglu"), ("learned", "swiglu"), ("rope", "gelu"), ("learned", "gelu")]


def make(pos_emb="rope", mlp="swiglu", **kw):
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=101, n_layer=3, n_head=4, d_model=64, max_seq_len=48, pos_emb=pos_emb, mlp=mlp, **kw)
    return GPT(cfg).eval()


@pytest.mark.parametrize("pos_emb,mlp", VARIANTS)
def test_causal_mask_future_tokens_do_not_leak(pos_emb, mlp):
    model = make(pos_emb, mlp)
    T, cut = 24, 11
    a = torch.randint(0, 101, (2, T))
    b = a.clone()
    b[:, cut:] = torch.randint(0, 101, (2, T - cut))
    assert not torch.equal(a, b)
    with torch.no_grad():
        la, lb = model(a)["logits"], model(b)["logits"]
    # positions < cut only see identical prefixes -> identical logits
    assert torch.allclose(la[:, :cut], lb[:, :cut], atol=1e-5)
    # and the change must be visible from the first changed position on
    assert not torch.allclose(la[:, cut:], lb[:, cut:], atol=1e-5)


def test_causal_mask_gradient_is_lower_triangular():
    model = make()
    T = 12
    idx = torch.randint(0, 101, (1, T))
    emb = model.tok_emb(idx).detach().requires_grad_(True)

    def run(e):
        positions = torch.arange(T)
        cos, sin = model.rope_cos[positions], model.rope_sin[positions]
        x = e
        for blk in model.blocks:
            x, _ = blk(x, cos, sin)
        return model.norm_f(x)

    out = run(emb)
    for t in range(T):
        (g,) = torch.autograd.grad(out[0, t].sum(), emb, retain_graph=True)
        assert g[0, t + 1 :].abs().max().item() == 0.0 if t + 1 < T else True
        assert g[0, t].abs().sum().item() > 0.0


def test_sdpa_matches_explicit_masked_attention():
    torch.manual_seed(0)
    B, H, T, D = 2, 3, 9, 8
    q, k, v = torch.randn(B, H, T, D), torch.randn(B, H, T, D), torch.randn(B, H, T, D)
    att = (q @ k.transpose(-1, -2)) / math.sqrt(D)
    att = att.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool)), float("-inf"))
    ref = F.softmax(att, dim=-1) @ v
    assert torch.allclose(F.scaled_dot_product_attention(q, k, v, is_causal=True), ref, atol=1e-5)


@pytest.mark.parametrize("pos_emb,mlp", VARIANTS)
def test_kv_cache_matches_no_cache(pos_emb, mlp):
    model = make(pos_emb, mlp)
    T = 30
    idx = torch.randint(0, 101, (2, T))
    with torch.no_grad():
        full = model(idx)["logits"]

        # (a) token-by-token decoding from an empty cache
        past = model.empty_cache(2)
        step_logits = []
        for t in range(T):
            out = model(idx[:, t : t + 1], past_kv=past)
            past = out["present_kv"]
            step_logits.append(out["logits"])
        inc = torch.cat(step_logits, dim=1)
        assert past.shape == (3, 2, 2, 4, T, 16)
        assert torch.allclose(full, inc, atol=1e-4), (full - inc).abs().max()

        # (b) multi-token prefill followed by multi-token chunks
        past = model.empty_cache(2)
        chunks = []
        for lo, hi in ((0, 13), (13, 14), (14, 22), (22, 30)):
            out = model(idx[:, lo:hi], past_kv=past)
            past = out["present_kv"]
            chunks.append(out["logits"])
        assert torch.allclose(full, torch.cat(chunks, dim=1), atol=1e-4)


def test_cached_greedy_generation_equals_uncached(tokenizer):
    from src.generation import GenerationConfig, TorchBackend, generate

    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=tokenizer.vocab_size, n_layer=2, n_head=2, d_model=32, max_seq_len=64)
    model = GPT(cfg).eval()
    g = GenerationConfig(max_new_tokens=20, temperature=0.0, stop="none")
    a = generate(TorchBackend(model, use_cache=True), tokenizer, "def add(a, b):\n    return ", g)
    b = generate(TorchBackend(model, use_cache=False), tokenizer, "def add(a, b):\n    return ", g)
    assert a.token_ids == b.token_ids and len(a.token_ids) > 0


def test_weight_tying_and_param_count():
    model = make()
    assert model.lm_head.weight is model.tok_emb.weight
    c = model.cfg
    per_layer = 4 * c.d_model * c.d_model + 3 * c.d_model * c.d_ff + 2 * c.d_model
    expected = c.vocab_size * c.d_model + c.n_layer * per_layer + c.d_model
    assert model.num_params() == expected


def test_swiglu_and_gelu_are_parameter_matched():
    a, b = make(mlp="swiglu"), make(mlp="gelu")
    assert abs(a.num_params() - b.num_params()) / b.num_params() < 0.05


def test_main_config_is_in_target_range():
    from src.config import load_config

    cfg = load_config("configs/main_34m.yaml")
    n = GPT(cfg.model).num_params()
    assert 20e6 <= n <= 50e6, n


def test_loss_at_init_is_near_uniform():
    model = make()
    idx = torch.randint(0, 101, (4, 32))
    # Independent targets: with tied weights an untrained model already favours its own input token,
    # so using idx as the target would give a loss well below log(vocab_size).
    targets = torch.randint(0, 101, (4, 32))
    loss = model(idx, targets)["loss"].item()
    assert abs(loss - math.log(101)) < 0.3


def test_optimizer_weight_decay_groups():
    model = make(pos_emb="learned")
    opt = model.configure_optimizer(0.1, 1e-3, (0.9, 0.95), 1e-8, "cpu")
    decay, no_decay = opt.param_groups
    assert decay["weight_decay"] == 0.1 and no_decay["weight_decay"] == 0.0
    assert all(p.dim() >= 2 for p in decay["params"])
    assert all(p.dim() < 2 for p in no_decay["params"])
    n = sum(p.numel() for g in opt.param_groups for p in g["params"])
    assert n == model.num_params()  # every parameter exactly once (tied weight not duplicated)
