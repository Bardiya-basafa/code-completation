"""Hugging Face Hub helpers: resolve repo ids, mirror checkpoints/data, push the model.

The repo owner is resolved from the logged-in token (``HfApi().whoami()``), so
no username has to be hard-coded. Pass a full ``owner/name`` to override.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from typing import List, Optional


def _api():
    from huggingface_hub import HfApi

    return HfApi()


def resolve_repo_id(name: str) -> str:
    if "/" in name:
        return name
    user = _api().whoami()["name"]
    return f"{user}/{name}"


def ensure_repo(repo_id: str, repo_type: str = "model", private: bool = True) -> str:
    _api().create_repo(repo_id, repo_type=repo_type, private=private, exist_ok=True)
    return repo_id


# ----------------------------------------------------------------- checkpoints
def upload_checkpoint(local_path: str, repo_name: str, run_name: str) -> None:
    repo_id = ensure_repo(resolve_repo_id(repo_name), "model", private=True)
    _api().upload_file(
        path_or_fileobj=local_path,
        path_in_repo=f"runs/{run_name}/{os.path.basename(local_path)}",
        repo_id=repo_id,
        commit_message=f"checkpoint {run_name}",
    )


def download_checkpoint(repo_name: str, run_name: str, dest_dir: str, filename: str = "latest.pt") -> Optional[str]:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError, RepositoryNotFoundError

    try:
        repo_id = resolve_repo_id(repo_name)
        p = hf_hub_download(repo_id, f"runs/{run_name}/{filename}", repo_type="model")
    except (EntryNotFoundError, RepositoryNotFoundError, Exception) as e:  # noqa: BLE001
        print(f"[hub] no remote checkpoint for {run_name}: {type(e).__name__}")
        return None
    os.makedirs(dest_dir, exist_ok=True)
    out = os.path.join(dest_dir, filename)
    shutil.copy(p, out)
    return out


# ------------------------------------------------------------------------ data
DATA_FILES = ["tokenizer.json", "meta.json", "train.bin", "val.bin", "val.jsonl", "prepare_stats.json"]


def push_data(data_dir: str, repo_name: str) -> str:
    repo_id = ensure_repo(resolve_repo_id(repo_name), "dataset", private=True)
    api = _api()
    for f in DATA_FILES:
        p = os.path.join(data_dir, f)
        if os.path.exists(p):
            print(f"[hub] uploading {f}")
            api.upload_file(path_or_fileobj=p, path_in_repo=f, repo_id=repo_id, repo_type="dataset")
    return repo_id


def pull_data(data_dir: str, repo_name: str) -> None:
    from huggingface_hub import snapshot_download

    repo_id = resolve_repo_id(repo_name)
    snapshot_download(repo_id, repo_type="dataset", local_dir=data_dir, allow_patterns=DATA_FILES)


# ----------------------------------------------------------- notebook state sync
def push_state(local_root: str, repo_name: str, patterns: List[str], message: str = "sync state") -> str:
    """Upload files under ``local_root`` that match ``patterns`` (paths relative to the root).

    Files whose content is already on the Hub are not uploaded again."""
    repo_id = ensure_repo(resolve_repo_id(repo_name), "model", private=True)
    _api().upload_folder(folder_path=local_root, repo_id=repo_id, allow_patterns=patterns, commit_message=message)
    return repo_id


def pull_state(repo_name: str, local_root: str, patterns: List[str]) -> List[str]:
    """Download files matching ``patterns`` into ``local_root``; never overwrites a local file.

    Returns the downloaded relative paths ([] if the repo does not exist yet)."""
    from fnmatch import fnmatch

    from huggingface_hub import hf_hub_download

    try:
        repo_id = resolve_repo_id(repo_name)
        files = _api().list_repo_files(repo_id, repo_type="model")
    except Exception as e:  # noqa: BLE001  (missing repo = fresh start)
        print(f"[hub] no state repo {repo_name!r} yet ({type(e).__name__})")
        return []
    got = []
    for f in files:
        if any(fnmatch(f, p) for p in patterns) and not os.path.exists(os.path.join(local_root, f)):
            hf_hub_download(repo_id, f, repo_type="model", local_dir=local_root)
            got.append(f)
    return got


# ----------------------------------------------------------------------- model
MODEL_CARD = """---
license: mit
language:
- code
tags:
- code-completion
- python
- tiny
- from-scratch
- onnx
datasets:
- codeparrot/codeparrot-clean
pipeline_tag: text-generation
---

# {name}

A {params:.1f}M-parameter decoder-only transformer for **local, CPU-only Python
line/block completion**, trained from scratch in plain PyTorch on a deduplicated
slice of `codeparrot/codeparrot-clean`.

* Architecture: RoPE, RMSNorm, SwiGLU, SDPA causal attention, tied embeddings
* Layers / heads / width: {n_layer} / {n_head} / {d_model}, context {ctx}
* Tokenizer: byte-level BPE, vocab {vocab}

## Files
* `model.safetensors` + `config.json`: PyTorch weights (load with this repo's `src/model.py`)
* `tokenizer.json`: `tokenizers` byte-level BPE
* `onnx/model.onnx` (+ `onnx/model.int8.onnx` if present): CPU export with KV-cache I/O

## Metrics
{metrics}

## Limitations
Small model: completes the current line / a few lines; it is not a chat or
reasoning model, it can emit insecure or wrong code, and it only knows Python
patterns common in public GitHub code up to the dataset snapshot.
"""


def push_model(ckpt_path: str, tokenizer_path: str, repo_name: str, onnx_dir: Optional[str], metrics_path: Optional[str], private: bool) -> str:
    from safetensors.torch import save_file

    from .checkpoint import load_model_from_checkpoint

    model, cfg = load_model_from_checkpoint(ckpt_path, map_location="cpu")
    repo_id = ensure_repo(resolve_repo_id(repo_name), "model", private=private)
    sd = {k: v.contiguous() for k, v in model.state_dict().items()}
    if cfg.model.tie_weights:
        sd.pop("lm_head.weight", None)  # tied to tok_emb.weight

    metrics = "_(run `python -m src.eval` and pass `--metrics`)_"
    if metrics_path and os.path.exists(metrics_path):
        with open(metrics_path) as f:
            metrics = "```json\n" + json.dumps(json.load(f), indent=2) + "\n```"

    with tempfile.TemporaryDirectory() as tmp:
        save_file(sd, os.path.join(tmp, "model.safetensors"))
        with open(os.path.join(tmp, "config.json"), "w") as f:
            json.dump({"model": cfg.to_dict()["model"], "framework": "tinycode-pytorch"}, f, indent=2)
        shutil.copy(tokenizer_path, os.path.join(tmp, "tokenizer.json"))
        if onnx_dir and os.path.isdir(onnx_dir):
            shutil.copytree(onnx_dir, os.path.join(tmp, "onnx"))
        with open(os.path.join(tmp, "README.md"), "w") as f:
            f.write(
                MODEL_CARD.format(
                    name=repo_id.split("/")[-1],
                    params=model.num_params() / 1e6,
                    n_layer=cfg.model.n_layer,
                    n_head=cfg.model.n_head,
                    d_model=cfg.model.d_model,
                    ctx=cfg.model.max_seq_len,
                    vocab=cfg.model.vocab_size,
                    metrics=metrics,
                )
            )
        _api().upload_folder(folder_path=tmp, repo_id=repo_id, commit_message="upload tinycode model")
    return repo_id


def main() -> None:
    ap = argparse.ArgumentParser(description="HF Hub utilities")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("push-model")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--repo", default="tiny-code-completion")
    p.add_argument("--onnx_dir", default=None)
    p.add_argument("--metrics", default=None)
    p.add_argument("--public", action="store_true")

    p = sub.add_parser("push-data")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--repo", default="tinycode-data")

    p = sub.add_parser("pull-data")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--repo", default="tinycode-data")

    args = ap.parse_args()
    if args.cmd == "push-model":
        rid = push_model(args.ckpt, args.tokenizer, args.repo, args.onnx_dir, args.metrics, private=not args.public)
        print(f"pushed https://huggingface.co/{rid}")
    elif args.cmd == "push-data":
        rid = push_data(args.data_dir, args.repo)
        print(f"pushed https://huggingface.co/datasets/{rid}")
    elif args.cmd == "pull-data":
        pull_data(args.data_dir, args.repo)
        print(f"pulled into {args.data_dir}")


if __name__ == "__main__":
    main()
