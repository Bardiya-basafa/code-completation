import os

import torch

from src.config import Config, ModelConfig, TrainConfig
from src.train import train


def tiny_cfg(data_dir, out_dir, run_name, **train_kw):
    return Config(
        model=ModelConfig(vocab_size=97, n_layer=2, n_head=2, d_model=32, max_seq_len=32, dropout=0.1),
        train=TrainConfig(
            run_name=run_name, out_dir=out_dir, data_dir=data_dir, device="cpu", precision="fp32",
            micro_batch_size=4, grad_accum_steps=2, seq_len=32, max_steps=12, warmup_steps=3,
            lr=3e-3, log_interval=2, eval_interval=4, eval_batches=2, ckpt_interval=100,
            **train_kw,
        ),
    )


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def test_resume_is_bit_exact(tiny_data_dir, tmp_path):
    out = str(tmp_path / "runs")

    # A: 12 uninterrupted steps
    train(tiny_cfg(tiny_data_dir, out, "straight"))

    # B: "disconnect" after 5 steps (mid-interval), then re-run the same command
    r = train(tiny_cfg(tiny_data_dir, out, "resumed", stop_at_step=5))
    assert r == {"stopped_early": True, "step": 5}
    assert load(os.path.join(out, "resumed", "latest.pt"))["step"] == 5
    torch.manual_seed(999)  # a fresh process would have unrelated RNG state
    final = train(tiny_cfg(tiny_data_dir, out, "resumed"))
    assert final["steps"] == 12

    a = load(os.path.join(out, "straight", "latest.pt"))
    b = load(os.path.join(out, "resumed", "latest.pt"))
    assert a["step"] == b["step"] == 12
    for k in a["model"]:
        assert torch.equal(a["model"][k], b["model"][k]), k
    assert a["sampler"] == b["sampler"]
    assert a["scheduler"]["last_epoch"] == b["scheduler"]["last_epoch"]
    for ga, gb in zip(a["optimizer"]["param_groups"], b["optimizer"]["param_groups"]):
        assert ga["lr"] == gb["lr"]
    for sa, sb in zip(a["optimizer"]["state"].values(), b["optimizer"]["state"].values()):
        assert torch.equal(sa["exp_avg"], sb["exp_avg"]) and torch.equal(sa["exp_avg_sq"], sb["exp_avg_sq"])
    assert torch.equal(a["rng"]["torch_cpu"], b["rng"]["torch_cpu"])


def test_training_reduces_loss(tiny_data_dir, tmp_path):
    cfg = tiny_cfg(tiny_data_dir, str(tmp_path / "runs"), "learn")
    cfg.train.max_steps = 60
    cfg.train.eval_interval = 60
    final = train(cfg)
    import math

    assert final["final_val_loss"] < math.log(97) - 0.3


def test_sampler_state_roundtrip():
    from src.data import EpochSampler

    s = EpochSampler(10, seed=3)
    seen = s.next(7)
    state = s.state_dict()
    rest = s.next(9)  # crosses the epoch boundary
    s2 = EpochSampler(10, seed=3)
    s2.load_state_dict(state)
    assert (s2.next(9) == rest).all()
    first_epoch = list(seen) + list(rest[:3])
    assert sorted(first_epoch) == list(range(10))  # each chunk exactly once per epoch
