"""Command-line completion.

    python -m src.sample --model runs/main_34m/best.pt --tokenizer data/tokenizer.json \
        --prompt $'def fibonacci(n):\n    ' --stop block --temperature 0.2 --top_p 0.95
"""

from __future__ import annotations

import argparse
import json

from .generation import GenerationConfig, generate
from .inference import load_backend


def main() -> None:
    ap = argparse.ArgumentParser(description="complete Python code")
    ap.add_argument("--model", required=True, help=".pt, .onnx, folder, or hf://owner/repo")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--backend", default="auto", choices=["auto", "torch", "onnx"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--prompt_file", default=None)
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top_k", type=int, default=0)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--stop", default="line", choices=["line", "block", "none"])
    ap.add_argument("--max_lines", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    prompt = args.prompt
    if args.prompt_file:
        with open(args.prompt_file) as f:
            prompt = f.read()
    if prompt is None:
        raise SystemExit("pass --prompt or --prompt_file")

    backend, tok, desc = load_backend(args.model, args.tokenizer, args.backend, args.device)
    gcfg = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        stop=args.stop,
        max_lines=args.max_lines,
        seed=args.seed,
    )
    c = generate(backend, tok, prompt, gcfg)
    if args.json:
        print(json.dumps({"completion": c.text, "tokens": len(c.token_ids), "total_ms": c.total_ms, "backend": desc, "stop_reason": c.stop_reason}))
    else:
        print(prompt + "\033[92m" + c.text + "\033[0m")
        print(f"\n[{desc}] {len(c.token_ids)} tokens in {c.total_ms:.1f}ms ({c.ms_per_token:.2f} ms/tok, stop={c.stop_reason})")


if __name__ == "__main__":
    main()
