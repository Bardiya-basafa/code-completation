"""Latency benchmark: KV cache vs. no cache, GPU vs. CPU, PyTorch vs. ONNX Runtime.

    python -m src.bench --ckpt runs/main_34m/best.pt --onnx_dir export/onnx --out results/latency.json

Each configuration greedily generates exactly ``--new_tokens`` tokens after a random
prompt of ``--prompt_len`` tokens (no early stop), repeated ``--repeats`` times.
Reported: prefill (time-to-first-token), median per-token decode latency, total, tokens/s.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from typing import Dict, List

import numpy as np
import torch

from .checkpoint import load_model_from_checkpoint
from .generation import TorchBackend


def run_once(backend, prompt_ids: List[int], new_tokens: int) -> Dict[str, float]:
    sync = getattr(backend, "sync", lambda: None)
    sync()
    t0 = time.perf_counter()
    logits = backend.start(prompt_ids)
    sync()
    t_first = time.perf_counter()
    step_times = []
    for _ in range(new_tokens - 1):
        tok = int(np.argmax(logits))
        ts = time.perf_counter()
        logits = backend.step(tok)
        sync()
        step_times.append(time.perf_counter() - ts)
    total = time.perf_counter() - t0
    return {
        "prefill_ms": (t_first - t0) * 1000,
        "decode_ms_per_token": statistics.median(step_times) * 1000 if step_times else 0.0,
        "total_ms": total * 1000,
        "tokens_per_sec": new_tokens / total,
    }


def bench(backend, prompt_ids, new_tokens, repeats, warmup=1) -> Dict[str, float]:
    for _ in range(warmup):
        run_once(backend, prompt_ids, min(new_tokens, 8))
    runs = [run_once(backend, prompt_ids, new_tokens) for _ in range(repeats)]
    return {k: statistics.median(r[k] for r in runs) for k in runs[0]}


def main() -> None:
    ap = argparse.ArgumentParser(description="latency benchmark")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--onnx_dir", default=None)
    ap.add_argument("--prompt_lens", default="64,256")
    ap.add_argument("--new_tokens", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--cpu_threads", type=int, default=4)
    ap.add_argument("--devices", default="auto", help="comma list of cuda,cpu (auto = all available)")
    ap.add_argument("--out", default="results/latency.json")
    args = ap.parse_args()

    torch.set_num_threads(args.cpu_threads)
    model, cfg = load_model_from_checkpoint(args.ckpt, map_location="cpu")
    devices = ["cuda", "cpu"] if args.devices == "auto" else args.devices.split(",")
    devices = [d for d in devices if d != "cuda" or torch.cuda.is_available()]
    rng = np.random.default_rng(0)
    results = []

    for plen in [int(x) for x in args.prompt_lens.split(",")]:
        if plen + args.new_tokens > cfg.model.max_seq_len:
            print(f"skip prompt_len={plen}: exceeds context")
            continue
        prompt = rng.integers(10, cfg.model.vocab_size, size=plen).tolist()
        for dev in devices:
            for use_cache in (True, False):
                m, _ = load_model_from_checkpoint(args.ckpt, map_location="cpu")
                be = TorchBackend(m, device=dev, use_cache=use_cache, fp16=(dev == "cuda"))
                r = bench(be, prompt, args.new_tokens, args.repeats)
                row = {"runtime": "pytorch", "device": dev, "precision": "fp16" if dev == "cuda" else "fp32",
                       "kv_cache": use_cache, "prompt_len": plen, "new_tokens": args.new_tokens, **r}
                results.append(row)
                print(json.dumps(row))
                del be, m
                if dev == "cuda":
                    torch.cuda.empty_cache()
        if args.onnx_dir:
            from .onnx_backend import OnnxBackend

            for name in ("model.onnx", "model.int8.onnx"):
                p = os.path.join(args.onnx_dir, name)
                if not os.path.exists(p):
                    continue
                be = OnnxBackend(p, num_threads=args.cpu_threads)
                r = bench(be, prompt, args.new_tokens, args.repeats)
                row = {"runtime": "onnxruntime", "device": "cpu", "precision": "int8" if "int8" in name else "fp32",
                       "kv_cache": True, "prompt_len": plen, "new_tokens": args.new_tokens, **r}
                results.append(row)
                print(json.dumps(row))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    meta = {
        "params_m": model.num_params() / 1e6,
        "cpu_threads": args.cpu_threads,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch": torch.__version__,
    }
    with open(args.out, "w") as f:
        json.dump({"meta": meta, "results": results}, f, indent=2)

    print("\n| runtime | device | precision | KV cache | prompt | prefill ms | decode ms/tok | total ms | tok/s |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in results:
        print(
            f"| {r['runtime']} | {r['device']} | {r['precision']} | {'yes' if r['kv_cache'] else 'no'} | {r['prompt_len']} "
            f"| {r['prefill_ms']:.1f} | {r['decode_ms_per_token']:.2f} | {r['total_ms']:.0f} | {r['tokens_per_sec']:.0f} |"
        )


if __name__ == "__main__":
    main()
