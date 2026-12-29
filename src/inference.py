"""One place to build a (backend, tokenizer) pair from local files or the HF Hub."""

from __future__ import annotations

import os
from typing import Optional, Tuple

from .tokenizer import CodeTokenizer


def resolve_artifacts(model_path: str, tokenizer_path: Optional[str]) -> Tuple[str, str]:
    """``model_path`` may be: a .pt checkpoint, a .onnx file, a local folder
    (config.json + model.safetensors [+ onnx/]), or ``hf://owner/repo``."""
    if model_path.startswith("hf://"):
        from huggingface_hub import snapshot_download

        model_path = snapshot_download(model_path[len("hf://") :])
    if tokenizer_path is None:
        base = model_path if os.path.isdir(model_path) else os.path.dirname(model_path)
        for cand in (os.path.join(base, "tokenizer.json"), os.path.join(os.path.dirname(base), "tokenizer.json")):
            if os.path.exists(cand):
                tokenizer_path = cand
                break
    if tokenizer_path is None:
        raise FileNotFoundError("tokenizer.json not found; pass --tokenizer")
    return model_path, tokenizer_path


def load_backend(
    model_path: str,
    tokenizer_path: Optional[str] = None,
    backend: str = "auto",
    device: str = "cpu",
    num_threads: int = 0,
    prefer_int8: Optional[bool] = None,
):
    """Return (backend, tokenizer, description).

    fp32 ONNX is the default; set TINYCODE_INT8=1 (or prefer_int8=True) to use model.int8.onnx."""
    if prefer_int8 is None:
        prefer_int8 = os.environ.get("TINYCODE_INT8", "0") == "1"
    model_path, tokenizer_path = resolve_artifacts(model_path, tokenizer_path)
    tok = CodeTokenizer.from_file(tokenizer_path)

    onnx_file = None
    if model_path.endswith(".onnx"):
        onnx_file = model_path
    elif os.path.isdir(model_path):
        for name in (["model.int8.onnx", "model.onnx"] if prefer_int8 else ["model.onnx"]):
            for sub in ("onnx", ""):
                p = os.path.join(model_path, sub, name)
                if os.path.exists(p):
                    onnx_file = onnx_file or p
    if backend == "onnx" or (backend == "auto" and onnx_file and device == "cpu"):
        if onnx_file is None:
            raise FileNotFoundError(f"no ONNX model found at {model_path}")
        from .onnx_backend import OnnxBackend

        return OnnxBackend(onnx_file, num_threads=num_threads), tok, f"onnx:{os.path.basename(onnx_file)}"

    import torch

    from .checkpoint import load_model_from_checkpoint
    from .generation import TorchBackend

    if num_threads > 0:
        torch.set_num_threads(num_threads)
    model, _ = load_model_from_checkpoint(model_path, map_location="cpu")
    fp16 = device.startswith("cuda")
    return TorchBackend(model, device=device, use_cache=True, fp16=fp16), tok, f"torch:{device}"
