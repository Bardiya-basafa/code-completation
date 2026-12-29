"""Typed, YAML-driven configuration with inheritance and CLI overrides.

A config file may contain an ``inherit:`` key (path relative to the file, or a
list of paths). Parents are deep-merged first, then the child on top. CLI
overrides use dotted keys: ``--set train.lr=3e-4 model.n_layer=4``.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import os
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class ModelConfig:
    vocab_size: int = 16384
    n_layer: int = 8
    n_head: int = 8
    d_model: int = 512
    # Hidden size of the MLP. 0 => auto: 8/3*d (SwiGLU) or 4*d (GELU), which
    # keeps the two MLP variants parameter-matched.
    d_ff: int = 0
    max_seq_len: int = 512
    pos_emb: str = "rope"  # "rope" | "learned"
    mlp: str = "swiglu"  # "swiglu" | "gelu"
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    dropout: float = 0.0
    tie_weights: bool = True
    init_std: float = 0.02

    def __post_init__(self) -> None:
        if self.d_model % self.n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        if (self.d_model // self.n_head) % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        if self.pos_emb not in ("rope", "learned"):
            raise ValueError(f"unknown pos_emb {self.pos_emb!r}")
        if self.mlp not in ("swiglu", "gelu"):
            raise ValueError(f"unknown mlp {self.mlp!r}")
        if self.d_ff == 0:
            if self.mlp == "swiglu":
                hidden = int(8 * self.d_model / 3)
                self.d_ff = 8 * ((hidden + 7) // 8)
            else:
                self.d_ff = 4 * self.d_model

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head


@dataclass
class DataConfig:
    dataset: str = "codeparrot/codeparrot-clean"
    split: str = "train"
    data_dir: str = "data"  # where jsonl / bins / tokenizer live
    target_bytes: int = 1_500_000_000  # ~1.5GB of raw Python source
    val_repo_fraction: float = 0.01  # fraction of *repos* held out
    min_chars: int = 64
    max_chars: int = 100_000
    max_line_len: int = 1000
    min_alpha_frac: float = 0.25
    near_dedup: bool = True
    minhash_perms: int = 128
    minhash_bands: int = 16
    minhash_ngram: int = 5
    tokenizer_vocab: int = 16384
    tokenizer_train_bytes: int = 300_000_000
    num_workers: int = 0  # 0 => os.cpu_count()
    seed: int = 1234


@dataclass
class TrainConfig:
    run_name: str = "main_34m"
    out_dir: str = "runs"  # point at Google Drive / Kaggle working dir
    data_dir: str = "data"
    seed: int = 1337
    device: str = "auto"  # auto | cuda | cpu
    precision: str = "fp16"  # fp16 | fp32  (T4 has no bf16)
    compile: bool = False

    # batch: tokens/step = micro_batch_size * grad_accum_steps * seq_len
    micro_batch_size: int = 16
    grad_accum_steps: int = 4
    seq_len: int = 512

    # budget: either max_steps or token_budget (token_budget wins if > 0)
    max_steps: int = 10000
    token_budget: int = 0
    stop_at_step: int = 0  # >0: exit cleanly after this step (simulates disconnect)
    max_runtime_hours: float = 0.0  # >0: checkpoint + exit before platform limits

    # optimizer
    lr: float = 6e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 500
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    grad_clip: float = 1.0

    # logging / eval / ckpt
    log_interval: int = 20
    eval_interval: int = 500
    eval_batches: int = 50
    ckpt_interval: int = 500
    keep_best: bool = True

    # HF Hub checkpoint mirror (for Kaggle / when Drive is unavailable)
    hub_ckpt_repo: str = ""  # "" disables; "auto" => <user>/tinycode-checkpoints
    hub_ckpt_interval: int = 2000


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Config":
        return cls(
            model=_build(ModelConfig, d.get("model", {})),
            data=_build(DataConfig, d.get("data", {})),
            train=_build(TrainConfig, d.get("train", {})),
        )


# Fields that no longer exist (W&B logging was removed); ignored when found in old checkpoints.
_REMOVED_KEYS = {"wandb_project", "wandb_mode", "wandb_group"}


def _build(klass, values: Dict[str, Any]):
    known = {f.name: f for f in fields(klass)}
    values = {k: v for k, v in values.items() if k not in _REMOVED_KEYS}  # old checkpoints / configs
    unknown = set(values) - set(known)
    if unknown:
        raise KeyError(f"unknown keys for {klass.__name__}: {sorted(unknown)}")
    kwargs = {}
    for k, v in values.items():
        kwargs[k] = _coerce(known[k], v)
    return klass(**kwargs)


def _coerce(f: dataclasses.Field, v: Any) -> Any:
    t = f.type if isinstance(f.type, str) else getattr(f.type, "__name__", str(f.type))
    if v is None:
        return v
    if t == "int" and not isinstance(v, bool):
        return int(float(v)) if isinstance(v, str) else int(v)
    if t == "float":
        return float(v)
    if t == "bool":
        if isinstance(v, str):
            return v.strip().lower() in ("1", "true", "yes", "y", "on")
        return bool(v)
    if t == "str":
        return str(v)
    return v


def deep_merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_yaml_with_inheritance(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    parents = raw.pop("inherit", None)
    if parents is None:
        return raw
    if isinstance(parents, str):
        parents = [parents]
    merged: Dict[str, Any] = {}
    for p in parents:
        ppath = p if os.path.isabs(p) else os.path.join(os.path.dirname(path), p)
        merged = deep_merge(merged, load_yaml_with_inheritance(ppath))
    return deep_merge(merged, raw)


def parse_overrides(pairs: Optional[List[str]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise ValueError(f"override must look like a.b=value, got {pair!r}")
        key, value = pair.split("=", 1)
        node = out
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(value)
    return out


def load_config(path: Optional[str], overrides: Optional[List[str]] = None) -> Config:
    d = load_yaml_with_inheritance(path) if path else {}
    d = deep_merge(d, parse_overrides(overrides))
    return Config.from_dict(d)


def add_config_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=str, default=None, help="YAML config path")
    parser.add_argument(
        "--set", dest="overrides", nargs="*", default=[], help="dotted overrides, e.g. train.lr=3e-4"
    )


def save_config(cfg: Config, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=2)
