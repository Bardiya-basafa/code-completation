"""Backend-agnostic generation: sampling, stop rules, and a PyTorch backend.

A *backend* exposes ``start(ids) -> logits`` (prefill) and ``step(token_id) -> logits``
(one new token), both returning float32 numpy logits for the last position.
Sampling and stopping live here, so the PyTorch and ONNX Runtime backends share them.
This module does not import torch at import time, so the ONNX-only service stays torch-free.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np


# ============================================================================
# Sampling
# ============================================================================


def top_k_top_p_filter(logits: np.ndarray, top_k: int = 0, top_p: float = 1.0) -> np.ndarray:
    """Return logits with filtered entries set to -inf. 1-D input."""
    logits = logits.astype(np.float64, copy=True)
    V = logits.shape[-1]
    if 0 < top_k < V:
        kth = np.partition(logits, V - top_k)[V - top_k]
        logits[logits < kth] = -np.inf
    if 0.0 < top_p < 1.0:
        order = np.argsort(-logits)
        sorted_logits = logits[order]
        probs = np.exp(sorted_logits - sorted_logits[0])
        probs /= probs.sum()
        cum = np.cumsum(probs)
        # keep the smallest prefix whose mass >= top_p (always keep the top token)
        cutoff = int(np.searchsorted(cum, top_p, side="left")) + 1
        logits[order[cutoff:]] = -np.inf
    return logits


def sample_token(logits: np.ndarray, temperature: float, top_k: int, top_p: float, rng: np.random.Generator) -> int:
    if temperature <= 0.0:
        return int(np.argmax(logits))
    filtered = top_k_top_p_filter(logits / temperature, top_k, top_p)
    filtered = filtered - filtered.max()
    probs = np.exp(filtered)
    probs /= probs.sum()
    return int(rng.choice(len(probs), p=probs))


# ============================================================================
# Stop rules
# ============================================================================


_NON_WS = re.compile(r"\S")


def _indent(line: str) -> int:
    expanded = line.expandtabs(4)
    return len(expanded) - len(expanded.lstrip(" "))


class StopRule:
    """Decides where a completion ends.

    mode="line":  complete the current line (stop at the first newline after
                  any non-whitespace content).
    mode="block": complete the current statement/block; stop at the first new
                  non-empty line that dedents out of the block, or after
                  ``max_lines`` lines.
    Both stop on <|endoftext|>. ``stop_strings`` are also honoured.
    """

    def __init__(self, prompt: str, mode: str = "line", max_lines: int = 8, stop_strings: Optional[List[str]] = None):
        if mode not in ("line", "block", "none"):
            raise ValueError(mode)
        self.mode = mode
        self.max_lines = max_lines
        self.stop_strings = stop_strings or []
        self.prompt_last_line = prompt.split("\n")[-1]
        nonempty = [l for l in prompt.split("\n") if l.strip()]
        ref = self.prompt_last_line if self.prompt_last_line.strip() else (nonempty[-1] if nonempty else "")
        self.ref_indent = _indent(ref)
        self.opens_block = ref.rstrip().endswith(":")
        # if cursor sits on an indented blank line, the user is writing at that indentation
        if not self.prompt_last_line.strip() and self.prompt_last_line:
            self.ref_indent = _indent(self.prompt_last_line)
            self.opens_block = False

    def find_cut(self, completion: str) -> Optional[int]:
        """Return the index at which to truncate ``completion`` or None to continue."""
        cut = None
        for s in self.stop_strings:
            i = completion.find(s)
            if i != -1:
                cut = i if cut is None else min(cut, i)
        if self.mode == "line":
            if self.prompt_last_line.strip():
                nl = completion.find("\n")  # mid-line: the next newline ends it
            else:
                m = _NON_WS.search(completion)  # fresh line: newline after some content
                nl = completion.find("\n", m.start()) if m else -1
            if nl != -1:
                cut = nl if cut is None else min(cut, nl)
        elif self.mode == "block":
            full = self.prompt_last_line + completion
            lines = full.split("\n")
            # lines[0] is the current line; lines[1:-1] are complete; lines[-1] may be partial
            n_new_lines = 1 if lines[0][len(self.prompt_last_line) :].strip() else 0
            offset = len(lines[0]) + 1 - len(self.prompt_last_line)
            for line in lines[1:]:
                if line.strip():
                    n_new_lines += 1
                    ind = _indent(line)
                    dedent = ind <= self.ref_indent if self.opens_block else ind < self.ref_indent
                    if dedent:
                        c = offset - 1  # cut before the newline that started this line
                        cut = c if cut is None else min(cut, c)
                        break
                    if n_new_lines > self.max_lines:
                        c = offset - 1
                        cut = c if cut is None else min(cut, c)
                        break
                offset += len(line) + 1
        return cut


# ============================================================================
# Backends
# ============================================================================


class TorchBackend:
    """PyTorch backend. ``use_cache=False`` recomputes the full prefix every step
    (used only for the latency benchmark)."""

    def __init__(self, model, device="cpu", use_cache: bool = True, fp16: bool = False):
        import torch

        self.torch = torch
        self.device = torch.device(device)
        self.model = model.eval().to(self.device)
        self.use_cache = use_cache
        self.fp16 = fp16 and self.device.type == "cuda"
        if self.fp16:
            self.model.half()
        self.max_len = model.cfg.max_seq_len
        self.past = None
        self.ids: List[int] = []

    def _run(self, ids: List[int], past):
        torch = self.torch
        with torch.inference_mode():
            x = torch.tensor([ids], dtype=torch.long, device=self.device)
            out = self.model(x, past_kv=past)
            return out["logits"][0, -1].float().cpu().numpy(), out["present_kv"]

    def start(self, ids: List[int]) -> np.ndarray:
        self.ids = list(ids)
        if self.use_cache:
            dtype = self.torch.float16 if self.fp16 else self.torch.float32
            empty = self.model.empty_cache(1, self.device, dtype)
            logits, self.past = self._run(self.ids, empty)
        else:
            logits, _ = self._run(self.ids, None)
        return logits

    def step(self, token_id: int) -> np.ndarray:
        self.ids.append(token_id)
        if self.use_cache:
            logits, self.past = self._run([token_id], self.past)
        else:
            logits, _ = self._run(self.ids, None)
        return logits

    def sync(self) -> None:
        if self.device.type == "cuda":
            self.torch.cuda.synchronize()


# ============================================================================
# Generation loop
# ============================================================================


@dataclass
class GenerationConfig:
    max_new_tokens: int = 64
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    stop: str = "line"  # line | block | none
    max_lines: int = 8
    stop_strings: List[str] = field(default_factory=list)
    seed: int = 0


@dataclass
class Completion:
    text: str
    token_ids: List[int]
    n_prompt_tokens: int
    time_to_first_token_ms: float
    total_ms: float
    stop_reason: str

    @property
    def ms_per_token(self) -> float:
        return self.total_ms / max(1, len(self.token_ids))


def generate(backend, tokenizer, prompt: str, gcfg: GenerationConfig) -> Completion:
    rng = np.random.default_rng(gcfg.seed)
    ids = tokenizer.encode(prompt)
    if not ids:
        ids = [tokenizer.eot_id]  # unconditional start
    # leave room for the completion inside the context window (left-truncate)
    max_prompt = backend.max_len - gcfg.max_new_tokens
    if max_prompt <= 0:
        raise ValueError("max_new_tokens must be smaller than the model context")
    ids = ids[-max_prompt:]
    rule = StopRule(prompt, gcfg.stop, gcfg.max_lines, gcfg.stop_strings)

    t0 = time.perf_counter()
    logits = backend.start(ids)
    out_ids: List[int] = []
    ttft = None
    reason = "max_new_tokens"
    text = ""
    for i in range(gcfg.max_new_tokens):
        tok = sample_token(logits, gcfg.temperature, gcfg.top_k, gcfg.top_p, rng)
        if ttft is None:
            ttft = (time.perf_counter() - t0) * 1000
        if tok == tokenizer.eot_id:
            reason = "eot"
            break
        out_ids.append(tok)
        text = tokenizer.decode(out_ids)
        cut = rule.find_cut(text) if gcfg.stop != "none" or gcfg.stop_strings else None
        if cut is not None:
            text = text[:cut]
            reason = "stop_rule"
            break
        if i + 1 < gcfg.max_new_tokens:
            logits = backend.step(tok)
    if hasattr(backend, "sync"):
        backend.sync()
    total = (time.perf_counter() - t0) * 1000
    return Completion(
        text=text,
        token_ids=out_ids,
        n_prompt_tokens=len(ids),
        time_to_first_token_ms=ttft or total,
        total_ms=total,
        stop_reason=reason,
    )
