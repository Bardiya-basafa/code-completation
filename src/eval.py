"""Evaluation suite.

    python -m src.eval all --ckpt runs/main_34m/best.pt --data_dir data --out results/eval_main.json

Tasks
  ppl        : validation loss / perplexity / bits-per-byte over val.bin (held-out repos)
  nextline   : next-line exact match + edit similarity on held-out functions (val.jsonl)
  humaneval  : pass@1 on openai_humaneval (simple subset + full), executed in a sandboxed subprocess
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional

import numpy as np
import torch

from .checkpoint import load_model_from_checkpoint
from .data import TokenChunks, iter_jsonl, load_meta
from .generation import GenerationConfig, TorchBackend, generate
from .sandbox import run_program
from .tokenizer import CodeTokenizer

# ============================================================================
# metrics
# ============================================================================


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def edit_similarity(pred: str, target: str) -> float:
    if not pred and not target:
        return 1.0
    return 1.0 - levenshtein(pred, target) / max(len(pred), len(target))


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator from Chen et al. 2021."""
    if n - c < k:
        return 1.0
    return 1.0 - float(np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


# ============================================================================
# perplexity
# ============================================================================


@torch.no_grad()
def eval_ppl(model, data_dir: str, device, batch_size: int = 16, max_tokens: int = 0) -> Dict:
    seq_len = model.cfg.max_seq_len
    chunks = TokenChunks(os.path.join(data_dir, "val.bin"), seq_len)
    n = len(chunks)
    if max_tokens > 0:
        n = min(n, max(1, max_tokens // seq_len))
    use_amp = device.type == "cuda"
    total, count = 0.0, 0
    model.eval()
    for i in range(0, n, batch_size):
        ids = np.arange(i, min(i + batch_size, n))
        x, y = chunks.get_batch(ids)
        x, y = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            loss = model(x, y)["loss"]
        total += loss.item() * x.numel()
        count += x.numel()
    loss = total / count
    meta = load_meta(data_dir)
    bpt = meta.get("val_bytes_per_token")
    return {
        "val_loss": loss,
        "val_ppl": math.exp(loss),
        "val_bits_per_byte": loss / math.log(2) / bpt if bpt else None,
        "val_tokens_evaluated": count,
    }


# ============================================================================
# next-line completion on held-out functions
# ============================================================================


def extract_nextline_examples(val_jsonl: str, n: int, seed: int = 0, min_chars: int = 4) -> List[Dict]:
    """Pick single-line statements inside function bodies from held-out repos.

    prompt = file prefix up to the target line + the target line's indentation
    target = the target line's content (stripped)
    """
    candidates = []
    for doc_id, rec in enumerate(iter_jsonl(val_jsonl)):
        src = rec["content"].replace("\r\n", "\n").replace("\r", "\n")
        try:
            tree = ast.parse(src)
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            continue
        lines = src.split("\n")
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            body_start = fn.body[0].lineno if fn.body else None
            if body_start is None:
                continue
            for node in ast.walk(fn):
                if node is fn or not isinstance(node, ast.stmt):
                    continue
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if node.lineno != getattr(node, "end_lineno", None) or node.lineno < body_start:
                    continue
                if isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Constant) and isinstance(node.value.value, str):
                    continue  # docstrings
                line = lines[node.lineno - 1]
                content = line.strip()
                if len(content) < min_chars or ";" in content or content.startswith("#"):
                    continue
                candidates.append((doc_id, node.lineno))
    rng = random.Random(seed)
    rng.shuffle(candidates)
    picked = candidates[:n]
    wanted = {}
    for doc_id, lineno in picked:
        wanted.setdefault(doc_id, []).append(lineno)
    examples = []
    for doc_id, rec in enumerate(iter_jsonl(val_jsonl)):
        if doc_id not in wanted:
            continue
        src = rec["content"].replace("\r\n", "\n").replace("\r", "\n")
        lines = src.split("\n")
        for lineno in wanted[doc_id]:
            line = lines[lineno - 1]
            indent = line[: len(line) - len(line.lstrip())]
            prompt = "\n".join(lines[: lineno - 1]) + "\n" + indent
            examples.append({"repo": rec.get("repo_name"), "path": rec.get("path"), "lineno": lineno,
                             "prompt": prompt, "target": line.strip()})
    rng.shuffle(examples)
    return examples


def eval_nextline(backend, tok, val_jsonl: str, n: int, seed: int = 0, samples_out: Optional[str] = None) -> Dict:
    from tqdm.auto import tqdm

    examples = extract_nextline_examples(val_jsonl, n, seed)
    gcfg = GenerationConfig(max_new_tokens=48, temperature=0.0, stop="line")
    em, es, ms = [], [], []
    rows = []
    for ex in tqdm(examples, desc="nextline"):
        c = generate(backend, tok, ex["prompt"], gcfg)
        pred = c.text.strip()
        em.append(float(pred == ex["target"]))
        es.append(edit_similarity(pred, ex["target"]))
        ms.append(c.total_ms)
        rows.append({"repo": ex["repo"], "path": ex["path"], "lineno": ex["lineno"], "target": ex["target"], "pred": pred})
    if samples_out:
        with open(samples_out, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    return {
        "nextline_n": len(examples),
        "nextline_exact_match": float(np.mean(em)) if em else None,
        "nextline_edit_similarity": float(np.mean(es)) if es else None,
        "nextline_median_latency_ms": float(np.median(ms)) if ms else None,
    }


# ============================================================================
# HumanEval
# ============================================================================

HUMANEVAL_STOPS = ["\ndef ", "\nclass ", "\nif __name__", "\nprint(", "\n#", "\nassert "]


def is_simple(problem: Dict, max_lines: int) -> bool:
    lines = [l for l in problem["canonical_solution"].split("\n") if l.strip()]
    return len(lines) <= max_lines


def eval_humaneval(
    backend,
    tok,
    n_samples: int = 1,
    temperature: float = 0.0,
    top_p: float = 0.95,
    simple_max_lines: int = 3,
    max_new_tokens: int = 128,
    timeout: float = 5.0,
    workers: int = 4,
    samples_out: Optional[str] = None,
    limit: int = 0,
) -> Dict:
    from datasets import load_dataset
    from tqdm.auto import tqdm

    problems = list(load_dataset("openai/openai_humaneval", split="test"))
    if limit:
        problems = problems[:limit]
    if n_samples > 1 and temperature <= 0:
        temperature = 0.2
    jobs, meta = [], []
    for p in tqdm(problems, desc="humaneval gen"):
        for s in range(n_samples):
            gcfg = GenerationConfig(
                max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p,
                stop="block", max_lines=40, stop_strings=HUMANEVAL_STOPS, seed=s,
            )
            c = generate(backend, tok, p["prompt"], gcfg)
            program = p["prompt"] + c.text + "\n\n" + p["test"] + "\n\n" + f"check({p['entry_point']})\n"
            jobs.append(program)
            meta.append({"task_id": p["task_id"], "sample": s, "completion": c.text,
                         "simple": is_simple(p, simple_max_lines),
                         "prompt_truncated": c.n_prompt_tokens < len(tok.encode(p["prompt"]))})
    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(tqdm(ex.map(lambda code: run_program(code, timeout=timeout), jobs), total=len(jobs), desc="humaneval exec"))
    per_task: Dict[str, Dict] = {}
    for m, r in zip(meta, results):
        m["status"] = r["status"]
        t = per_task.setdefault(m["task_id"], {"n": 0, "c": 0, "simple": m["simple"]})
        t["n"] += 1
        t["c"] += int(r["status"] == "passed")
    if samples_out:
        with open(samples_out, "w") as f:
            for m in meta:
                f.write(json.dumps(m) + "\n")

    def agg(tasks):
        return float(np.mean([pass_at_k(t["n"], t["c"], 1) for t in tasks])) if tasks else None

    simple = [t for t in per_task.values() if t["simple"]]
    return {
        "humaneval_pass@1": agg(list(per_task.values())),
        "humaneval_n_problems": len(per_task),
        "humaneval_simple_pass@1": agg(simple),
        "humaneval_simple_n_problems": len(simple),
        "humaneval_simple_definition": f"canonical solution <= {simple_max_lines} non-empty lines",
        "humaneval_samples_per_problem": n_samples,
        "humaneval_temperature": temperature,
        "humaneval_timeouts": sum(m["status"] == "timeout" for m in meta),
        "humaneval_prompts_truncated": sum(m["prompt_truncated"] for m in meta),
    }


# ============================================================================
# CLI
# ============================================================================


def main() -> None:
    ap = argparse.ArgumentParser(description="evaluate a tinycode model")
    ap.add_argument("task", choices=["ppl", "nextline", "humaneval", "all"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default=None, help="defaults to <data_dir>/tokenizer.json")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="results/eval.json")
    ap.add_argument("--ppl_max_tokens", type=int, default=0, help="0 = whole val set")
    ap.add_argument("--nextline_n", type=int, default=1000)
    ap.add_argument("--he_samples", type=int, default=1)
    ap.add_argument("--he_temperature", type=float, default=0.0)
    ap.add_argument("--he_simple_max_lines", type=int, default=3)
    ap.add_argument("--he_limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    model, cfg = load_model_from_checkpoint(args.ckpt, map_location="cpu")
    model.to(device)
    tok = CodeTokenizer.from_file(args.tokenizer or os.path.join(args.data_dir, "tokenizer.json"))
    out_dir = os.path.dirname(args.out) or "."
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.out))[0]

    results: Dict = {"ckpt": args.ckpt, "params": model.num_params(), "run_name": cfg.train.run_name}
    if os.path.exists(args.out):
        with open(args.out) as f:
            results = {**json.load(f), **results}

    if args.task in ("ppl", "all"):
        r = eval_ppl(model, args.data_dir, device, max_tokens=args.ppl_max_tokens)
        print(r)
        results.update(r)
    if args.task in ("nextline", "humaneval", "all"):
        backend = TorchBackend(model, device=str(device), use_cache=True, fp16=device.type == "cuda")
        if args.task in ("nextline", "all"):
            r = eval_nextline(backend, tok, os.path.join(args.data_dir, "val.jsonl"), args.nextline_n, args.seed,
                              samples_out=os.path.join(out_dir, f"{stem}_nextline_samples.jsonl"))
            print(r)
            results.update(r)
        if args.task in ("humaneval", "all"):
            r = eval_humaneval(backend, tok, n_samples=args.he_samples, temperature=args.he_temperature,
                               simple_max_lines=args.he_simple_max_lines, limit=args.he_limit,
                               samples_out=os.path.join(out_dir, f"{stem}_humaneval_samples.jsonl"))
            print(r)
            results.update(r)

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
