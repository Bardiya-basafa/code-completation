"""Config-driven experiment sweeps and result reporting.

    # run every config listed in a sweep file (each run is resumable; finished runs are skipped)
    python -m src.experiments run configs/sweeps/scaling.yaml --set train.out_dir=/content/drive/MyDrive/tinycode/runs

    # aggregate final_metrics.json of finished runs into markdown tables + plots
    python -m src.experiments report --runs_dir /content/drive/MyDrive/tinycode/runs --out_dir results
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
from typing import Dict, List

import yaml

from .config import load_config

SCALING_RUNS = ["scale_s", "scale_m", "scale_l"]
ABLATION_RUNS = {
    "scale_m": "RoPE + SwiGLU (baseline)",
    "abl_learned_pos": "Learned positions + SwiGLU",
    "abl_gelu": "RoPE + GELU MLP",
}


def run_sweep(sweep_path: str, overrides: List[str]) -> None:
    from .train import train

    with open(sweep_path) as f:
        sweep = yaml.safe_load(f)
    base = os.path.dirname(sweep_path)
    for entry in sweep["runs"]:
        cfg_path = entry if os.path.isabs(entry) else os.path.normpath(os.path.join(base, entry))
        cfg = load_config(cfg_path, list(sweep.get("overrides", [])) + list(overrides))
        done = os.path.join(cfg.train.out_dir, cfg.train.run_name, "final_metrics.json")
        if os.path.exists(done):
            print(f"[sweep] {cfg.train.run_name} already finished, skipping")
            continue
        print(f"[sweep] starting {cfg.train.run_name} ({cfg_path})")
        result = train(cfg)
        if result.get("stopped_early"):
            print("[sweep] run stopped early (time limit / signal); re-run to continue")
            return


def load_runs(runs_dir: str) -> Dict[str, Dict]:
    runs = {}
    for p in glob.glob(os.path.join(runs_dir, "*", "final_metrics.json")):
        with open(p) as f:
            m = json.load(f)
        runs[m["run_name"]] = m
    return runs


def fit_power_law(xs: List[float], ys: List[float]):
    """Fit L = a * N^-alpha in log space (least squares). Returns (a, alpha)."""
    import numpy as np

    lx, ly = np.log(np.asarray(xs)), np.log(np.asarray(ys))
    slope, intercept = np.polyfit(lx, ly, 1)
    return math.exp(intercept), -slope


def report(runs_dir: str, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    runs = load_runs(runs_dir)
    lines = ["## Scaling sweep (fixed token budget)", "",
             "| run | params | non-emb params | tokens | val loss | val ppl | bits/byte | train PFLOPs |",
             "|---|---|---|---|---|---|---|---|"]
    xs, ys = [], []
    for name in SCALING_RUNS:
        m = runs.get(name)
        if not m:
            lines.append(f"| {name} | _pending_ | | | | | | |")
            continue
        xs.append(m["params_non_embedding"])
        ys.append(m["final_val_loss"])
        bpb = f"{m['final_val_bpb']:.3f}" if m.get("final_val_bpb") else "-"
        lines.append(
            f"| {name} | {m['params'] / 1e6:.1f}M | {m['params_non_embedding'] / 1e6:.1f}M | {m['tokens_seen'] / 1e6:.0f}M "
            f"| {m['final_val_loss']:.4f} | {m['final_val_ppl']:.2f} | {bpb} | {m['train_flops'] / 1e15:.1f} |"
        )
    if len(xs) >= 2:
        a, alpha = fit_power_law(xs, ys)
        lines += ["", f"Power-law fit over non-embedding params: `L(N) = {a:.3f} * N^-{alpha:.4f}`"]

    lines += ["", "## Ablations (scale_m size, same token budget)", "",
              "| variant | params | val loss | val ppl | delta vs baseline |", "|---|---|---|---|---|"]
    base = runs.get("scale_m")
    for name, label in ABLATION_RUNS.items():
        m = runs.get(name)
        if not m:
            lines.append(f"| {label} | _pending_ | | | |")
            continue
        delta = f"{m['final_val_loss'] - base['final_val_loss']:+.4f}" if base else "-"
        lines.append(f"| {label} | {m['params'] / 1e6:.1f}M | {m['final_val_loss']:.4f} | {m['final_val_ppl']:.2f} | {delta} |")

    md = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "experiments.md"), "w") as f:
        f.write(md)
    _plots(runs_dir, runs, out_dir)
    print(md)
    return md


def _plots(runs_dir: str, runs: Dict[str, Dict], out_dir: str) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[report] matplotlib not installed; skipping plots")
        return

    def val_curve(name):
        p = os.path.join(runs_dir, name, "log.jsonl")
        if not os.path.exists(p):
            return [], []
        cfg_path = os.path.join(runs_dir, name, "config.json")
        tps = None
        if os.path.exists(cfg_path):
            with open(cfg_path) as f:
                c = json.load(f)["train"]
            tps = c["micro_batch_size"] * c["grad_accum_steps"] * c["seq_len"]
        by_step = {}  # after a resume some steps are logged twice; keep the latest
        with open(p) as f:
            for line in f:
                r = json.loads(line)
                if "val/loss" in r:
                    by_step[r["step"]] = r["val/loss"]
        steps = sorted(by_step)
        losses = [by_step[s] for s in steps]
        tokens = [s * tps / 1e6 for s in steps] if tps else steps
        return tokens, losses

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for name in SCALING_RUNS:
        x, y = val_curve(name)
        if x:
            label = f"{name} ({runs[name]['params'] / 1e6:.0f}M)" if name in runs else name
            axes[0].plot(x, y, label=label)
    axes[0].set(title="Scaling: val loss vs tokens", xlabel="tokens (M)", ylabel="val loss")
    axes[0].legend()

    pts = [(runs[n]["params_non_embedding"], runs[n]["final_val_loss"]) for n in SCALING_RUNS if n in runs]
    if pts:
        axes[1].scatter([p[0] for p in pts], [p[1] for p in pts])
        for n in SCALING_RUNS:
            if n in runs:
                axes[1].annotate(n, (runs[n]["params_non_embedding"], runs[n]["final_val_loss"]))
        if len(pts) >= 2:
            a, alpha = fit_power_law([p[0] for p in pts], [p[1] for p in pts])
            import numpy as np

            xs = np.geomspace(min(p[0] for p in pts) * 0.8, max(p[0] for p in pts) * 1.25, 50)
            axes[1].plot(xs, a * xs ** (-alpha), "--", label=f"L = {a:.2f} N^-{alpha:.3f}")
            axes[1].legend()
        axes[1].set_xscale("log")
        axes[1].set_yscale("log")
    axes[1].set(title="Final val loss vs non-embedding params", xlabel="params", ylabel="val loss")

    for name, label in ABLATION_RUNS.items():
        x, y = val_curve(name)
        if x:
            axes[2].plot(x, y, label=label)
    axes[2].set(title="Ablations: val loss vs tokens", xlabel="tokens (M)", ylabel="val loss")
    axes[2].legend()
    fig.tight_layout()
    path = os.path.join(out_dir, "experiments.png")
    fig.savefig(path, dpi=140)
    print(f"[report] wrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="experiment sweeps")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("sweep")
    p.add_argument("--set", dest="overrides", nargs="*", default=[])
    p = sub.add_parser("report")
    p.add_argument("--runs_dir", default="runs")
    p.add_argument("--out_dir", default="results")
    args = ap.parse_args()
    if args.cmd == "run":
        run_sweep(args.sweep, args.overrides)
    else:
        report(args.runs_dir, args.out_dir)


if __name__ == "__main__":
    main()
