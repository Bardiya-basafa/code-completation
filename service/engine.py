"""Shared completion engine for the FastAPI service and the Gradio demo.

Configuration (environment variables):
    TINYCODE_MODEL      path to a .pt / .onnx / model folder, or hf://owner/repo   (required)
    TINYCODE_TOKENIZER  path to tokenizer.json (optional if it sits next to the model)
    TINYCODE_BACKEND    auto | onnx | torch   (default auto: ONNX on CPU when available)
    TINYCODE_DEVICE     cpu | cuda            (default cpu)
    TINYCODE_THREADS    intra-op threads      (default 0 = runtime default)
"""

from __future__ import annotations

import os
import threading
from dataclasses import asdict
from typing import Dict, List, Optional

from src.generation import GenerationConfig, generate
from src.inference import load_backend

MAX_PROMPT_CHARS = 20_000
MAX_NEW_TOKENS = 256


class Engine:
    def __init__(
        self,
        model: Optional[str] = None,
        tokenizer: Optional[str] = None,
        backend: Optional[str] = None,
        device: Optional[str] = None,
        threads: Optional[int] = None,
    ):
        model = model or os.environ.get("TINYCODE_MODEL")
        if not model:
            raise RuntimeError("set TINYCODE_MODEL to a checkpoint, ONNX file, model folder, or hf://owner/repo")
        self.backend, self.tokenizer, self.description = load_backend(
            model,
            tokenizer or os.environ.get("TINYCODE_TOKENIZER"),
            backend or os.environ.get("TINYCODE_BACKEND", "auto"),
            device or os.environ.get("TINYCODE_DEVICE", "cpu"),
            threads if threads is not None else int(os.environ.get("TINYCODE_THREADS", "0")),
        )
        self._lock = threading.Lock()  # backends hold per-request KV-cache state

    def complete(
        self,
        prompt: str,
        max_new_tokens: int = 48,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        stop: str = "line",
        max_lines: int = 8,
        stop_strings: Optional[List[str]] = None,
        seed: int = 0,
    ) -> Dict:
        gcfg = GenerationConfig(
            max_new_tokens=max(1, min(max_new_tokens, MAX_NEW_TOKENS, self.backend.max_len - 1)),
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            stop=stop,
            max_lines=max_lines,
            stop_strings=stop_strings or [],
            seed=seed,
        )
        with self._lock:
            c = generate(self.backend, self.tokenizer, prompt[-MAX_PROMPT_CHARS:], gcfg)
        return {
            "completion": c.text,
            "tokens_generated": len(c.token_ids),
            "prompt_tokens": c.n_prompt_tokens,
            "latency_ms": round(c.total_ms, 2),
            "time_to_first_token_ms": round(c.time_to_first_token_ms, 2),
            "stop_reason": c.stop_reason,
            "backend": self.description,
            "params": asdict(gcfg),
        }
