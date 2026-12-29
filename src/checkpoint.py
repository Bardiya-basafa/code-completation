"""Checkpoint I/O: full training state for exact resume, and model-only loading."""

from __future__ import annotations

import os
import random
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from .config import Config
from .model import GPT


def capture_rng_state() -> Dict[str, Any]:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu() if hasattr(state["torch_cpu"], "cpu") else state["torch_cpu"])
    if "torch_cuda" in state and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all([s.cpu() for s in state["torch_cuda"]])
        except RuntimeError as e:  # different number of GPUs
            print(f"[ckpt] could not restore CUDA RNG: {e}")


def unwrap(model: torch.nn.Module) -> torch.nn.Module:
    return getattr(model, "_orig_mod", model)  # torch.compile wrapper


def atomic_save(obj: Any, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_training_state(
    path: str,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    sampler_state: Dict,
    step: int,
    cfg: Config,
    extra: Optional[Dict] = None,
) -> None:
    atomic_save(
        {
            "model": unwrap(model).state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "scheduler": scheduler.state_dict(),
            "sampler": sampler_state,
            "step": step,
            "rng": capture_rng_state(),
            "config": cfg.to_dict(),
            "extra": extra or {},
        },
        path,
    )


def load_training_state(path: str, map_location="cpu") -> Dict[str, Any]:
    return torch.load(path, map_location=map_location, weights_only=False)


def save_model_only(path: str, model: torch.nn.Module, cfg: Config, extra: Optional[Dict] = None) -> None:
    atomic_save({"model": unwrap(model).state_dict(), "config": cfg.to_dict(), "extra": extra or {}}, path)


def load_model_from_checkpoint(path: str, map_location="cpu") -> Tuple[GPT, Config]:
    """Load a model from a training checkpoint, a model-only .pt, or an HF-style folder."""
    if os.path.isdir(path):
        return load_model_from_folder(path, map_location)
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    cfg = Config.from_dict(ckpt["config"])
    model = GPT(cfg.model)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg


def load_model_from_folder(folder: str, map_location="cpu") -> Tuple[GPT, Config]:
    """Folder with config.json + model.safetensors (what `src.hub push-model` uploads)."""
    import json

    from safetensors.torch import load_file

    with open(os.path.join(folder, "config.json")) as f:
        cfg = Config.from_dict({"model": json.load(f)["model"]})
    model = GPT(cfg.model)
    sd = load_file(os.path.join(folder, "model.safetensors"), device=str(map_location))
    if cfg.model.tie_weights and "lm_head.weight" not in sd:
        sd["lm_head.weight"] = sd["tok_emb.weight"]
    model.load_state_dict(sd)
    model.eval()
    return model, cfg
