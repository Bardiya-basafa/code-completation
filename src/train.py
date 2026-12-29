"""Training loop (plain PyTorch) with fp16 AMP, grad accumulation and exact resume.

Usage:
    python -m src.train --config configs/main_34m.yaml
    python -m src.train --config configs/main_34m.yaml --set train.out_dir=/content/drive/MyDrive/tinycode/runs

Re-running the same command after a disconnect resumes from ``<out_dir>/<run_name>/latest.pt``
(model, optimizer, GradScaler, LR scheduler, RNG states, and data-sampler position).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import signal
import time
import warnings
from typing import Dict, Optional

import numpy as np
import torch

from .checkpoint import (
    load_training_state,
    restore_rng_state,
    save_model_only,
    save_training_state,
    unwrap,
)
from .config import Config, add_config_args, load_config, save_config
from .data import Loader, TokenChunks, fixed_eval_ids, load_meta
from .model import GPT

# Dense fp16/bf16 tensor-core peak FLOP/s used for MFU.
PEAK_FLOPS = {
    "T4": 65e12,
    "P100": 18.7e12,
    "V100": 125e12,
    "L4": 121e12,
    "A10": 125e12,
    "A100": 312e12,
    "H100": 989e12,
}


def peak_flops(device: torch.device) -> Optional[float]:
    if device.type != "cuda":
        return None
    name = torch.cuda.get_device_name(device)
    for key, val in PEAK_FLOPS.items():
        if key in name:
            return val
    return None


def resolve_device(pref: str) -> torch.device:
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_lr_lambda(warmup: int, total: int, min_ratio: float):
    def fn(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        if step >= total:
            return min_ratio
        progress = (step - warmup) / max(1, total - warmup)
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

    return fn


def compute_max_steps(cfg: Config) -> int:
    t = cfg.train
    tokens_per_step = t.micro_batch_size * t.grad_accum_steps * t.seq_len
    if t.token_budget > 0:
        return int(math.ceil(t.token_budget / tokens_per_step))
    return t.max_steps


@torch.no_grad()
def evaluate(model, chunks: TokenChunks, ids: np.ndarray, batch_size: int, device, amp_ctx) -> float:
    model.eval()
    total, count = 0.0, 0
    for i in range(0, len(ids), batch_size):
        bid = ids[i : i + batch_size]
        x, y = chunks.get_batch(bid)
        x = torch.from_numpy(x).to(device)
        y = torch.from_numpy(y).to(device)
        with amp_ctx():
            loss = model(x, y)["loss"]
        total += loss.item() * len(bid)
        count += len(bid)
    model.train()
    return total / max(1, count)


def train(cfg: Config) -> Dict:
    t = cfg.train
    device = resolve_device(t.device)
    use_fp16 = t.precision == "fp16" and device.type == "cuda"
    run_dir = os.path.join(t.out_dir, t.run_name)
    os.makedirs(run_dir, exist_ok=True)
    latest_path = os.path.join(run_dir, "latest.pt")
    warnings.filterwarnings("ignore", message=".*lr_scheduler.step.*")

    # ------------------------------------------------------------------ data
    meta = load_meta(t.data_dir)
    if meta["vocab_size"] > cfg.model.vocab_size:
        raise ValueError(f"tokenizer vocab {meta['vocab_size']} > model vocab {cfg.model.vocab_size}")
    if t.seq_len > cfg.model.max_seq_len:
        raise ValueError("train.seq_len must be <= model.max_seq_len")
    train_chunks = TokenChunks(os.path.join(t.data_dir, "train.bin"), t.seq_len)
    val_chunks = TokenChunks(os.path.join(t.data_dir, "val.bin"), t.seq_len)
    val_ids = fixed_eval_ids(len(val_chunks), t.eval_batches * t.micro_batch_size)
    bytes_per_token = meta.get("val_bytes_per_token")

    # ----------------------------------------------------------------- model
    seed_everything(t.seed)
    model = GPT(cfg.model).to(device)
    optimizer = model.configure_optimizer(t.weight_decay, t.lr, (t.beta1, t.beta2), t.eps, device.type)
    max_steps = compute_max_steps(cfg)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, make_lr_lambda(t.warmup_steps, max_steps, t.min_lr_ratio)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    loader = Loader(train_chunks, t.micro_batch_size, t.seed, device)

    # ---------------------------------------------------------------- resume
    step = 0
    best_val = float("inf")
    tokens_seen = 0
    if not os.path.exists(latest_path) and t.hub_ckpt_repo:
        from .hub import download_checkpoint

        repo = "tinycode-checkpoints" if t.hub_ckpt_repo == "auto" else t.hub_ckpt_repo
        download_checkpoint(repo, t.run_name, run_dir)
    if os.path.exists(latest_path):
        state = load_training_state(latest_path, map_location=device)
        if state["config"]["model"] != cfg.to_dict()["model"]:
            raise ValueError("checkpoint model config differs from current config; refusing to resume")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        scheduler.load_state_dict(state["scheduler"])
        loader.sampler.load_state_dict(state["sampler"])
        restore_rng_state(state["rng"])
        step = state["step"]
        extra = state.get("extra", {})
        best_val = extra.get("best_val", best_val)
        tokens_seen = extra.get("tokens_seen", 0)
        print(f"[train] resumed {t.run_name} at step {step}/{max_steps} (epoch {loader.sampler.epoch}, pos {loader.sampler.pos})")
        del state
    else:
        save_config(cfg, os.path.join(run_dir, "config.json"))

    train_model = torch.compile(model) if t.compile else model
    amp_ctx = (lambda: torch.autocast("cuda", dtype=torch.float16)) if use_fp16 else contextlib.nullcontext

    n_params = model.num_params()
    n_params_ne = model.num_params(non_embedding=True)
    flops_tok = model.flops_per_token(t.seq_len)
    peak = peak_flops(device)
    tokens_per_step = t.micro_batch_size * t.grad_accum_steps * t.seq_len
    print(
        f"[train] {t.run_name}: params={n_params / 1e6:.2f}M (non-emb {n_params_ne / 1e6:.2f}M) "
        f"steps={max_steps} tokens/step={tokens_per_step} device={device} fp16={use_fp16}"
    )

    stop_flag = {"stop": False}

    def _handle_sigterm(signum, frame):  # Kaggle/Colab send SIGTERM before killing
        stop_flag["stop"] = True

    with contextlib.suppress(ValueError):  # not in main thread (e.g. tests)
        signal.signal(signal.SIGTERM, _handle_sigterm)

    def checkpoint(reason: str) -> None:
        save_training_state(
            latest_path,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            scheduler=scheduler,
            sampler_state=loader.sampler.state_dict(),
            step=step,
            cfg=cfg,
            extra={"best_val": best_val, "tokens_seen": tokens_seen},
        )
        print(f"[ckpt] saved step {step} ({reason}) -> {latest_path}")

    def hub_mirror() -> None:
        if not t.hub_ckpt_repo:
            return
        try:
            from .hub import upload_checkpoint

            repo = "tinycode-checkpoints" if t.hub_ckpt_repo == "auto" else t.hub_ckpt_repo
            upload_checkpoint(latest_path, repo, t.run_name)
            print(f"[hub] mirrored checkpoint step {step}")
        except Exception as e:  # noqa: BLE001
            print(f"[hub] mirror failed (training continues): {e}")

    # ------------------------------------------------------------------ loop
    log_path = os.path.join(run_dir, "log.jsonl")
    t_start = time.time()
    t_window = time.time()
    window_tokens = 0
    loss_accum = torch.zeros((), device=device)
    loss_count = 0
    last_val = None
    model.train()

    while step < max_steps:
        for _ in range(t.grad_accum_steps):
            x, y = loader.next_batch()
            with amp_ctx():
                loss = train_model(x, y)["loss"]
            scaler.scale(loss / t.grad_accum_steps).backward()
            loss_accum += loss.detach()
            loss_count += 1
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        step += 1
        tokens_seen += tokens_per_step
        window_tokens += tokens_per_step

        if step % t.log_interval == 0 or step == max_steps:
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.time() - t_window
            tok_s = window_tokens / max(dt, 1e-9)
            rec = {
                "step": step,
                "train/loss": (loss_accum / max(1, loss_count)).item(),
                "train/lr": scheduler.get_last_lr()[0],
                "train/grad_norm": float(grad_norm),
                "train/tokens_seen": tokens_seen,
                "perf/tokens_per_sec": tok_s,
                "train/epoch": loader.sampler.epoch + loader.sampler.pos / loader.sampler.n,
            }
            if use_fp16:
                rec["train/loss_scale"] = scaler.get_scale()
            if peak:
                rec["perf/mfu"] = flops_tok * tok_s / peak
            if device.type == "cuda":
                rec["perf/max_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
            print(
                f"step {step:6d}/{max_steps} loss {rec['train/loss']:.4f} lr {rec['train/lr']:.2e} "
                f"gnorm {rec['train/grad_norm']:.2f} tok/s {tok_s:,.0f}"
                + (f" mfu {rec['perf/mfu'] * 100:.1f}%" if peak else "")
            )
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            loss_accum.zero_()
            loss_count = 0
            window_tokens = 0
            t_window = time.time()

        if step % t.eval_interval == 0 or step == max_steps:
            val = evaluate(model, val_chunks, val_ids, t.micro_batch_size, device, amp_ctx)
            last_val = val
            rec = {"step": step, "val/loss": val, "val/ppl": math.exp(min(val, 50))}
            if bytes_per_token:
                rec["val/bits_per_byte"] = val / math.log(2) / bytes_per_token
            print(f"[eval] step {step} val_loss {val:.4f} ppl {rec['val/ppl']:.2f}")
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            if val < best_val:
                best_val = val
                if t.keep_best:
                    save_model_only(os.path.join(run_dir, "best.pt"), model, cfg, {"step": step, "val_loss": val})
            t_window = time.time()  # don't count eval time in throughput

        out_of_time = t.max_runtime_hours > 0 and (time.time() - t_start) > t.max_runtime_hours * 3600
        if step % t.ckpt_interval == 0 or step == max_steps:
            checkpoint("interval" if step < max_steps else "final")
            if step % t.hub_ckpt_interval == 0 or step == max_steps:
                hub_mirror()
            t_window = time.time()
        if stop_flag["stop"] or out_of_time or (t.stop_at_step and step >= t.stop_at_step):
            if step % t.ckpt_interval != 0 and step != max_steps:
                checkpoint("sigterm" if stop_flag["stop"] else "time-limit" if out_of_time else "stop_at_step")
            if out_of_time or stop_flag["stop"]:
                hub_mirror()
            print(f"[train] stopping early at step {step}; re-run the same command to resume")
            return {"stopped_early": True, "step": step}

    # ---------------------------------------------------------------- finish
    save_model_only(os.path.join(run_dir, "final.pt"), model, cfg, {"step": step, "val_loss": last_val})
    final = {
        "run_name": t.run_name,
        "params": n_params,
        "params_non_embedding": n_params_ne,
        "steps": step,
        "tokens_seen": tokens_seen,
        "final_val_loss": last_val,
        "best_val_loss": best_val,
        "final_val_ppl": math.exp(min(last_val, 50)) if last_val is not None else None,
        "final_val_bpb": (last_val / math.log(2) / bytes_per_token) if (last_val and bytes_per_token) else None,
        "pos_emb": cfg.model.pos_emb,
        "mlp": cfg.model.mlp,
        "flops_per_token": flops_tok,
        "train_flops": flops_tok * tokens_seen,
    }
    with open(os.path.join(run_dir, "final_metrics.json"), "w") as f:
        json.dump(final, f, indent=2)
    print(f"[train] done: {json.dumps(final)}")
    return final


def main() -> None:
    ap = argparse.ArgumentParser(description="train a tinycode model")
    add_config_args(ap)
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    train(cfg)


if __name__ == "__main__":
    main()
