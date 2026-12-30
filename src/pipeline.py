"""One-click project pipeline for the Colab and Kaggle notebooks.

The notebooks (``notebooks/tinycode_colab.ipynb`` and ``notebooks/tinycode_kaggle.ipynb``, generated
by ``scripts/build_notebooks.py``) collect settings with a form, then call ``Pipeline.run(stage)``
once per stage, in ``STAGE_ORDER``. Each stage runs one of this repo's CLIs in a subprocess, and each
stage can tell from the files it writes whether it is already done. So pressing "Run all" again
after a disconnect or a session limit skips finished work, and training resumes exactly from the
last checkpoint (``src/train.py``).

Storage (``Settings.storage``):
    drive : the durable root is a Google Drive folder (Colab).
    hub   : the durable root is a local folder; runs/, results/ and export/ are mirrored to a
            private HF model repo (``state_repo``), the dataset to a private HF dataset repo
            (``data_repo``). Used on Kaggle, where nothing on disk survives the session.

No torch import here: this module runs inside the notebook kernel.
"""

from __future__ import annotations

import glob
import html
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

import yaml

# key -> (title, what it does)
STAGES: Dict[str, Tuple[str, str]] = {
    "tests": ("Unit tests", "CPU pytest suite: catches a broken checkout before GPU time is spent"),
    "data": ("Data + tokenizer", "download, filter, dedup, split by repo, train BPE, tokenize to uint16"),
    "train_main": ("Main training run", "~34M-parameter model, ~1B tokens, resumable"),
    "eval": ("Evaluation", "perplexity, next-line exact match / edit similarity, HumanEval pass@1"),
    "export": ("ONNX export", "KV-cache ONNX graph + int8 quantization, checked against PyTorch"),
    "bench": ("Latency benchmark", "PyTorch GPU/CPU and ONNX Runtime CPU, with and without KV cache"),
    "push_model": ("Publish model", "weights + tokenizer + ONNX + model card to the Hugging Face Hub"),
    "service_check": ("Service check", "starts the FastAPI service on CPU (ONNX) and sends a request"),
    "scaling": ("Scaling sweep", "3 model sizes at a fixed 200M-token budget"),
    "ablations": ("Ablations", "learned positions vs RoPE, GELU vs SwiGLU at the medium size"),
    "report": ("Experiment report", "tables, power-law fit and plots from the finished runs"),
    "demo": ("Gradio demo", "editor demo with a public link (interactive sessions only)"),
}
STAGE_ORDER = list(STAGES)
TRAIN_STAGES = {"train_main", "scaling", "ablations"}
ALWAYS_RUN = {"tests", "report", "service_check", "demo"}  # cheap or interactive: never "already done"

DATA_NEEDED = ["tokenizer.json", "meta.json", "train.bin", "val.bin", "val.jsonl"]
DATA_KEEP = DATA_NEEDED + ["prepare_stats.json"]
STATE_PATTERNS = [
    "runs/*/best.pt",
    "runs/*/final_metrics.json",
    "runs/*/log.jsonl",
    "runs/*/config.json",
    "results/*",
    "export/*",
]
MAIN_RUN = "main_34m"
RESERVE_HOURS = 0.25  # left at the end of a session for checkpoint upload + bookkeeping
MIN_TRAIN_HOURS = 0.2  # do not start a training chunk shorter than this

SMOKE_DATA = ["data.target_bytes=30000000", "data.tokenizer_train_bytes=15000000"]
SMOKE_TRAIN = [
    "train.token_budget=1000000",  # ~31 optimizer steps
    "train.warmup_steps=5",
    "train.log_interval=5",
    "train.eval_interval=10",
    "train.eval_batches=5",
    "train.ckpt_interval=10",
    "train.hub_ckpt_interval=10",
]
SMOKE_EVAL = ["--ppl_max_tokens", "200000", "--nextline_n", "50", "--he_limit", "10"]
SMOKE_BENCH = ["--prompt_lens", "64", "--repeats", "1"]


class StageError(RuntimeError):
    pass


@dataclass
class Settings:
    platform: str = "local"  # colab | kaggle | local
    mode: str = "full"  # full | smoke
    storage: str = "drive"  # drive | hub
    persist_dir: str = "persist"  # durable root (Drive folder, or folder mirrored to the Hub)
    work_dir: str = "work"  # fast local disk for the dataset
    session_hours: float = 11.0
    stages: List[str] = field(default_factory=lambda: list(STAGE_ORDER))
    data_repo: str = "tinycode-data"
    state_repo: str = "tinycode-checkpoints"
    model_repo: str = "tiny-code-completion"
    model_public: bool = False
    cpu_threads: int = 2
    interactive: bool = True
    stop_on_error: bool = True  # False (unattended runs): record the failure, keep running independent stages
    session_start: float = field(default_factory=time.time)


# ---------------------------------------------------------------------------- display
_CSS = """<style>
.tc-box{border-radius:8px;padding:10px 14px;margin:6px 0;font-family:system-ui,sans-serif;font-size:14px;line-height:1.45}
.tc-box b{font-size:15px}.tc-ok{background:#e8f5e9;border-left:6px solid #2e7d32;color:#1b3d1f}
.tc-info{background:#e3f2fd;border-left:6px solid #1565c0;color:#0d2b4d}.tc-warn{background:#fff8e1;border-left:6px solid #f9a825;color:#4a3b00}
.tc-err{background:#ffebee;border-left:6px solid #c62828;color:#4a0d0d}.tc-run{background:#f3e5f5;border-left:6px solid #6a1b9a;color:#2e0b3d}
table.tc-t{border-collapse:collapse;font-family:system-ui,sans-serif;font-size:13px;margin:6px 0}
table.tc-t td,table.tc-t th{border:1px solid #ccc;padding:4px 10px;text-align:left;color:inherit}
</style>"""

ICONS = {"ok": "✅", "info": "ℹ️", "warn": "⚠️", "err": "❌", "run": "▶️"}


def _display_html(s: str) -> None:
    try:
        from IPython.display import HTML, display

        display(HTML(_CSS + s))
    except ImportError:
        print(s)


def box(kind: str, title: str, body: str = "") -> None:
    """Coloured message box. kind: ok | info | warn | err | run. ``body`` may contain HTML."""
    _display_html(f'<div class="tc-box tc-{kind}">{ICONS[kind]} <b>{html.escape(title)}</b>'
                  + (f"<br>{body}" if body else "") + "</div>")


def table(rows: List[List[str]], header: Optional[List[str]] = None) -> None:
    out = '<table class="tc-t">'
    if header:
        out += "<tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in header) + "</tr>"
    for r in rows:
        out += "<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>"
    _display_html(out + "</table>")


# ---------------------------------------------------------------------------- pipeline
class Pipeline:
    def __init__(self, settings: Settings, repo_dir: Optional[str] = None):
        self.s = settings
        self.repo = repo_dir or os.getcwd()
        smoke = settings.mode == "smoke"
        sfx = "-smoke" if smoke else ""
        self.root = os.path.join(settings.persist_dir, "smoke") if smoke else settings.persist_dir
        self.runs = os.path.join(self.root, "runs")
        self.results = os.path.join(self.root, "results")
        self.export = os.path.join(self.root, "export")
        self.onnx = os.path.join(self.export, "onnx")
        self.persist_data = os.path.join(self.root, "data")
        self.data = os.path.join(settings.work_dir, "data_smoke" if smoke else "data")
        self.data_repo = settings.data_repo + sfx
        self.state_repo = settings.state_repo + sfx
        self.model_repo = settings.model_repo + sfx
        for d in (self.runs, self.results, self.export, self.data):
            os.makedirs(d, exist_ok=True)
        if settings.storage == "drive":
            os.makedirs(self.persist_data, exist_ok=True)
        self.status: Dict[str, Tuple[str, str]] = {}  # stage -> (kind, note), this session
        self.paused = False

    # ------------------------------------------------------------------ helpers
    @property
    def smoke(self) -> bool:
        return self.s.mode == "smoke"

    @property
    def hub_token(self) -> bool:
        return bool(os.environ.get("HF_TOKEN"))

    @property
    def main_ckpt(self) -> str:
        return os.path.join(self.runs, MAIN_RUN, "best.pt")

    def hours_left(self) -> float:
        return self.s.session_hours - (time.time() - self.s.session_start) / 3600

    def run_finished(self, run_name: str) -> bool:
        return os.path.exists(os.path.join(self.runs, run_name, "final_metrics.json"))

    def sweep_runs(self, sweep: str) -> List[Tuple[str, str, List[str]]]:
        """[(run_name, config_path, overrides)] for configs/sweeps/<sweep>.yaml."""
        from .config import load_config

        path = os.path.join(self.repo, "configs", "sweeps", f"{sweep}.yaml")
        with open(path) as f:
            spec = yaml.safe_load(f)
        out = []
        for entry in spec["runs"]:
            cfg_path = os.path.normpath(os.path.join(os.path.dirname(path), entry))
            overrides = list(spec.get("overrides") or [])
            out.append((load_config(cfg_path, overrides).train.run_name, cfg_path, overrides))
        return out

    def sh(self, cmd: List[str], env: Optional[Dict[str, str]] = None) -> str:
        """Run a command, stream its output live, raise StageError on failure. Returns the output tail."""
        print("$ " + " ".join(cmd), flush=True)
        proc = subprocess.Popen(cmd, cwd=self.repo, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                env={**os.environ, **(env or {}), "PYTHONUNBUFFERED": "1"})
        tail = b""
        try:
            while True:
                chunk = proc.stdout.read1(4096) if hasattr(proc.stdout, "read1") else proc.stdout.read(4096)
                if not chunk:
                    break
                sys.stdout.write(chunk.decode("utf-8", errors="replace"))
                sys.stdout.flush()
                tail = (tail + chunk)[-4000:]
            code = proc.wait()
        except KeyboardInterrupt:
            proc.terminate()  # src.train checkpoints on SIGTERM
            proc.wait()
            raise
        text = tail.decode("utf-8", errors="replace")
        if code != 0:
            raise StageError(f"command failed with exit code {code}: {' '.join(cmd[:4])} ...\n\nlast output:\n{text[-1500:]}")
        return text

    def py(self, *args: str) -> str:
        return self.sh([sys.executable, *args])

    def sync_up(self, what: str) -> None:
        if self.s.storage != "hub":
            return
        if not self.hub_token:
            box("warn", "Not saved to the Hub (no HF_TOKEN)", "This work is lost when the session ends.")
            return
        from .hub import push_state

        try:
            push_state(self.root, self.state_repo, STATE_PATTERNS, message=f"sync after {what}")
            print(f"[sync] saved {what} to the Hub repo {self.state_repo}")
        except Exception as e:  # noqa: BLE001
            box("warn", f"Saving to the Hub failed after {what}", html.escape(f"{type(e).__name__}: {e}"))

    def train_cmd(self, config: str, hours: float, extra: Optional[List[str]] = None) -> List[str]:
        sets = [
            f"train.data_dir={self.data}",
            f"train.out_dir={self.runs}",
            f"train.max_runtime_hours={hours:.3f}",
        ]
        if self.s.storage == "hub" and self.hub_token:
            sets.append(f"train.hub_ckpt_repo={self.state_repo}")
        sets += list(extra or [])
        if self.smoke:
            sets += SMOKE_TRAIN
        return [sys.executable, "-m", "src.train", "--config", config, "--set", *sets]

    # ------------------------------------------------------------------ restore
    def restore(self) -> None:
        """Bring back the dataset and earlier results from durable storage (start of every session)."""
        if self.is_done("data"):
            print(f"[restore] dataset already on local disk: {self.data}")
        elif self.s.storage == "drive" and all(os.path.exists(os.path.join(self.persist_data, f)) for f in DATA_NEEDED):
            print("[restore] copying the dataset from Drive to local disk ...")
            for f in DATA_KEEP:
                if os.path.exists(os.path.join(self.persist_data, f)):
                    shutil.copy(os.path.join(self.persist_data, f), os.path.join(self.data, f))
        elif self.hub_token:
            from .hub import pull_data

            try:
                print(f"[restore] looking for the dataset in the Hub repo {self.data_repo} ...")
                pull_data(self.data, self.data_repo)
            except Exception as e:  # noqa: BLE001
                print(f"[restore] no dataset on the Hub yet ({type(e).__name__}); the data stage will build it")
        if self.s.storage == "hub" and self.hub_token:
            from .hub import pull_state

            got = pull_state(self.state_repo, self.root, STATE_PATTERNS)
            print(f"[restore] downloaded {len(got)} files of earlier progress from {self.state_repo}")

    # ------------------------------------------------------------------ status
    def is_done(self, key: str) -> bool:
        p = os.path.join
        if key == "data":
            return all(os.path.exists(p(self.data, f)) for f in DATA_NEEDED)
        if key == "train_main":
            return self.run_finished(MAIN_RUN) and os.path.exists(self.main_ckpt)
        if key == "eval":
            return os.path.exists(p(self.results, "eval_main.json"))
        if key == "export":
            return os.path.exists(p(self.onnx, "export_report.json")) and os.path.exists(p(self.export, "tokenizer.json"))
        if key == "bench":
            return os.path.exists(p(self.results, "latency.json"))
        if key == "push_model":
            return os.path.exists(p(self.results, "push_model.json"))
        if key in ("scaling", "ablations"):
            return all(self.run_finished(name) for name, _, _ in self.sweep_runs(key))
        if key == "report":
            return os.path.exists(p(self.results, "experiments.md"))
        return False

    def blocked(self, key: str) -> Optional[str]:
        """Why a stage cannot run yet, or None."""
        if key != "tests" and self.status.get("tests", ("",))[0] == "err":
            return "the unit tests failed, so the checkout is broken"
        if key in TRAIN_STAGES and self.paused:
            return "this session's time budget is used up"
        if key in ("train_main", "scaling", "ablations") and not self.is_done("data"):
            return "needs the dataset (data stage)"
        if key in ("eval", "export") and not self.is_done("train_main"):
            return "needs the finished main training run"
        if key in ("bench", "push_model", "service_check", "demo") and not self.is_done("export"):
            return "needs the ONNX export"
        if key == "push_model" and not self.hub_token:
            return "needs an HF_TOKEN secret with write access"
        if key == "report" and not any(self.run_finished(n) for s in ("scaling", "ablations") for n, _, _ in self.sweep_runs(s)):
            return "needs at least one finished scaling / ablation run"
        if key == "demo" and not self.s.interactive:
            return "background run: nobody is there to use the demo"
        return None

    def overview(self) -> None:
        """Table of every stage: done / will run / waiting / off."""
        rows = []
        for key in STAGE_ORDER:
            title, what = STAGES[key]
            if key not in self.s.stages:
                state = "⏭️ off"
            elif self.is_done(key) and key not in ALWAYS_RUN:
                state = "✅ done"
            else:
                why = self.blocked(key)
                state = "▶️ will run" if why is None else f"⏳ waiting: {html.escape(why)}"
            rows.append([f"<b>{html.escape(title)}</b>", html.escape(what), state])
        table(rows, ["stage", "what it does", "status"])
        box("info", f"Session time budget: {self.hours_left():.1f} h left",
            "Training stops cleanly (with a checkpoint) before the budget runs out. "
            "When that happens, open the notebook again and press <b>Run all</b>: it continues where it stopped.")

    # ------------------------------------------------------------------ runner
    def run(self, key: str) -> None:
        title = STAGES[key][0]
        if key not in self.s.stages:
            self.status[key] = ("off", "turned off in the settings")
            box("info", f"{title}: skipped", "Turned off in the settings form.")
            return
        if self.is_done(key) and key not in ALWAYS_RUN:
            self.status[key] = ("ok", "already done")
            box("ok", f"{title}: already done", "Found its outputs from an earlier session, so it is skipped.")
            return
        why = self.blocked(key)
        if why:
            self.status[key] = ("warn", why)
            box("warn", f"{title}: not run now", html.escape(why[0].upper() + why[1:]) + ".")
            return
        box("run", f"{title}: running", html.escape(STAGES[key][1]))
        t0 = time.time()
        try:
            getattr(self, f"_stage_{key}")()
        except Exception as e:  # noqa: BLE001  (StageError, or e.g. a failed Hub upload)
            self.status[key] = ("err", "failed")
            msg = str(e) if isinstance(e, StageError) else f"{type(e).__name__}: {e}"
            box("err", f"{title}: failed", "<pre style='white-space:pre-wrap'>" + html.escape(msg) + "</pre>"
                "Fix the problem (or turn this stage off in the settings), then run the notebook again. "
                "Finished stages are not repeated.")
            if self.s.stop_on_error:
                raise
            return
        mins = (time.time() - t0) / 60
        if key in TRAIN_STAGES and not self.is_done(key):
            self.paused = True
            self.status[key] = ("warn", "paused: session budget used")
            box("warn", f"{title}: paused after {mins:.0f} min",
                "The session time budget is used up, so training saved a checkpoint and stopped. "
                "<b>Start a new session and press Run all</b>: training resumes from the checkpoint. "
                "Stages that do not need more training still run below.")
            return
        self.status[key] = ("ok", f"done in {mins:.1f} min")
        box("ok", f"{title}: done in {mins:.1f} min")

    # ------------------------------------------------------------------ stages
    def _stage_tests(self) -> None:
        self.py("-m", "pytest", "-q", "-x")

    def _stage_data(self) -> None:
        cmd = ["-m", "src.data", "all", "--config", "configs/data.yaml", "--set", f"data.data_dir={self.data}"]
        if self.smoke:
            cmd += SMOKE_DATA
        self.py(*cmd)
        if self.s.storage == "drive":
            print(f"[data] copying the dataset to Drive: {self.persist_data}")
            for f in DATA_KEEP:
                if os.path.exists(os.path.join(self.data, f)):
                    shutil.copy(os.path.join(self.data, f), os.path.join(self.persist_data, f))
        if self.hub_token and (self.s.storage == "hub" or self.s.platform == "kaggle"):
            from .hub import push_data

            push_data(self.data, self.data_repo)
        elif self.s.storage == "hub":
            box("warn", "Dataset not saved (no HF_TOKEN)", "It will be rebuilt in the next session.")
        stats = os.path.join(self.data, "prepare_stats.json")
        if os.path.exists(stats):
            print(json.dumps(json.load(open(stats)), indent=2))

    def _train(self, run_name: str, config: str, extra: Optional[List[str]] = None) -> bool:
        """Train one run for at most the time left. Returns True if the run is finished."""
        if self.run_finished(run_name):
            print(f"[train] {run_name} already finished")
            return True
        hours = self.hours_left() - RESERVE_HOURS
        if hours < MIN_TRAIN_HOURS:
            print(f"[train] only {max(hours, 0):.2f} h left in this session; not starting {run_name}")
            return False
        print(f"[train] {run_name}: training for at most {hours:.2f} h this session")
        self.py(*self.train_cmd(config, hours, extra)[1:])
        self.sync_up(run_name)
        return self.run_finished(run_name)

    def _stage_train_main(self) -> None:
        self._train(MAIN_RUN, "configs/main_34m.yaml")
        log = os.path.join(self.runs, MAIN_RUN, "final_metrics.json")
        if os.path.exists(log):
            print(json.dumps(json.load(open(log)), indent=2))

    def _sweep(self, sweep: str) -> None:
        for name, cfg_path, overrides in self.sweep_runs(sweep):
            if not self._train(name, os.path.relpath(cfg_path, self.repo), overrides):
                return

    def _stage_scaling(self) -> None:
        self._sweep("scaling")

    def _stage_ablations(self) -> None:
        self._sweep("ablations")

    def _stage_eval(self) -> None:
        out = os.path.join(self.results, "eval_main.json")
        tmp = os.path.join(self.results, "eval_main.partial.json")
        self.py("-m", "src.eval", "all", "--ckpt", self.main_ckpt, "--data_dir", self.data, "--out", tmp,
                *(SMOKE_EVAL if self.smoke else []))
        for suffix in ("_nextline_samples.jsonl", "_humaneval_samples.jsonl"):
            src = os.path.join(self.results, "eval_main.partial" + suffix)
            if os.path.exists(src):
                os.replace(src, os.path.join(self.results, "eval_main" + suffix))
        os.replace(tmp, out)  # only a complete eval counts as "done"
        self.sync_up("evaluation")
        res = json.load(open(out))
        table([[html.escape(k), html.escape(f"{v:.4f}" if isinstance(v, float) else str(v))] for k, v in res.items()],
              ["metric", "value"])

    def _stage_export(self) -> None:
        self.py("-m", "src.export", "--ckpt", self.main_ckpt, "--out_dir", self.onnx, "--quantize")
        shutil.copy(os.path.join(self.data, "tokenizer.json"), os.path.join(self.export, "tokenizer.json"))
        self.sync_up("ONNX export")
        print(open(os.path.join(self.onnx, "export_report.json")).read())

    def _stage_bench(self) -> None:
        self.py("-m", "src.bench", "--ckpt", self.main_ckpt, "--onnx_dir", self.onnx, "--cpu_threads",
                str(self.s.cpu_threads), "--out", os.path.join(self.results, "latency.json"),
                *(SMOKE_BENCH if self.smoke else []))
        self.sync_up("latency benchmark")

    def _stage_push_model(self) -> None:
        from .hub import resolve_repo_id

        cmd = ["-m", "src.hub", "push-model", "--ckpt", self.main_ckpt, "--tokenizer",
               os.path.join(self.export, "tokenizer.json"), "--onnx_dir", self.onnx, "--repo", self.model_repo]
        metrics = os.path.join(self.results, "eval_main.json")
        if os.path.exists(metrics):
            cmd += ["--metrics", metrics]
        if self.s.model_public:
            cmd.append("--public")
        self.py(*cmd)
        repo_id = resolve_repo_id(self.model_repo)
        url = f"https://huggingface.co/{repo_id}"
        with open(os.path.join(self.results, "push_model.json"), "w") as f:
            json.dump({"repo_id": repo_id, "url": url, "public": self.s.model_public, "time": time.time()}, f)
        self.sync_up("model publish")
        box("ok", "Model published", f'<a href="{url}" target="_blank">{url}</a> '
            f'({"public" if self.s.model_public else "private"}). Use it anywhere with '
            f"<code>TINYCODE_MODEL=hf://{html.escape(repo_id)}</code>.")

    def _stage_service_check(self) -> None:
        import urllib.request

        env = dict(os.environ, TINYCODE_MODEL=self.onnx, TINYCODE_TOKENIZER=os.path.join(self.export, "tokenizer.json"),
                   TINYCODE_THREADS=str(self.s.cpu_threads))
        port = 8765
        server = subprocess.Popen([sys.executable, "-m", "uvicorn", "service.app:app", "--port", str(port)],
                                  cwd=self.repo, env=env)
        try:
            for _ in range(120):
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
                    break
                except Exception:  # noqa: BLE001
                    if server.poll() is not None:
                        raise StageError("the FastAPI service exited during start-up (see the log above)")
                    time.sleep(1)
            else:
                raise StageError("the FastAPI service did not answer /health within 120 s")
            rows = []
            for prompt, stop in [("def add(a, b):\n    return ", "line"),
                                 ("def read_json(path):\n    with open(path) as f:\n        ", "line"),
                                 ("def fibonacci(n):\n    ", "block")]:
                req = urllib.request.Request(f"http://127.0.0.1:{port}/complete",
                                             data=json.dumps({"prompt": prompt, "stop": stop}).encode(),
                                             headers={"content-type": "application/json"})
                r = json.loads(urllib.request.urlopen(req, timeout=60).read())
                rows.append([f"<pre>{html.escape(prompt)}</pre>", f"<pre>{html.escape(r['completion'])}</pre>",
                             f"{r['latency_ms']:.0f} ms"])
            table(rows, ["prompt", "completion (CPU, ONNX)", "latency"])
        finally:
            server.terminate()
            server.wait(timeout=30)

    def _stage_report(self) -> None:
        self.py("-m", "src.experiments", "report", "--runs_dir", self.runs, "--out_dir", self.results)
        self.sync_up("experiment report")
        try:
            from IPython.display import Image, Markdown, display

            display(Markdown(open(os.path.join(self.results, "experiments.md")).read()))
            png = os.path.join(self.results, "experiments.png")
            if os.path.exists(png):
                display(Image(png))
        except ImportError:
            pass

    def _stage_demo(self) -> None:
        if self.repo not in sys.path:
            sys.path.insert(0, self.repo)
        os.environ.update(TINYCODE_MODEL=self.onnx, TINYCODE_TOKENIZER=os.path.join(self.export, "tokenizer.json"))
        from service.engine import Engine
        from service.gradio_app import build

        _, local_url, share_url = build(Engine()).launch(share=True, prevent_thread_lock=True)
        url = share_url or local_url
        box("ok", "Demo is running", f'Open <a href="{url}" target="_blank">{url}</a>. '
            "It stays up while this notebook session is running.")

    # ------------------------------------------------------------------ summary
    def summary(self) -> None:
        rows = []
        for key in STAGE_ORDER:
            title = STAGES[key][0]
            kind, note = self.status.get(key, ("off", "not reached"))
            icon = "⏭️" if kind == "off" else ICONS[kind]
            rows.append([f"{icon} <b>{html.escape(title)}</b>", html.escape(note)])
        table(rows, ["stage", "this session"])

        def j(name):
            p = os.path.join(self.results, name)
            return json.load(open(p)) if os.path.exists(p) else None

        ev, push = j("eval_main.json"), j("push_model.json")
        facts = []
        if ev:
            for k in ("val_loss", "val_ppl", "val_bits_per_byte", "nextline_exact_match", "nextline_edit_similarity",
                      "humaneval_simple_pass@1", "humaneval_pass@1"):
                if k in ev:
                    facts.append([k, f"{ev[k]:.4f}" if isinstance(ev[k], float) else str(ev[k])])
        if push:
            facts.append(["model on the Hub", f'<a href="{push["url"]}" target="_blank">{push["url"]}</a>'])
        if facts:
            table(facts, ["result", "value"])

        failed = [k for k, (kind, _) in self.status.items() if kind == "err"]
        todo = [k for k in self.s.stages if k not in ALWAYS_RUN and not self.is_done(k)]
        if "push_model" in todo and not self.hub_token:
            todo.remove("push_model")
            box("warn", "The model was not published", "Add an HF_TOKEN secret (write access) and Run all again to publish it.")
        if failed:
            box("err", "A stage failed", "Scroll up to the red box for the error.")
        elif todo:
            box("warn", f"Not finished yet: {', '.join(STAGES[k][0] for k in todo)}",
                "Start a new session and press <b>Run all</b> again. Finished work is kept and skipped.")
        else:
            box("ok", "Everything is done 🎉",
                f"All results are in <code>{html.escape(self.results)}</code>; the ONNX model is in "
                f"<code>{html.escape(self.export)}</code>.")

    def to_json(self) -> str:
        return json.dumps(asdict(self.s), indent=2)


def outputs(p: Pipeline) -> List[str]:
    """Result files worth downloading."""
    files = sorted(glob.glob(os.path.join(p.results, "*")))
    return [f for f in files if os.path.isfile(f)]
