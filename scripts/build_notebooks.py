"""Regenerate the two project notebooks from the cell definitions below (stdlib only).

    python scripts/build_notebooks.py

notebooks/tinycode_colab.ipynb   Google Colab: settings via Colab forms, storage on Google Drive.
notebooks/tinycode_kaggle.ipynb  Kaggle: settings as plain variables (no interaction, runs with Save & Run All),
                                 storage on the HF Hub.

Each notebook runs the whole project with one "Run all". The stage logic lives in src/pipeline.py;
the cells here only collect settings, connect accounts, fetch the code and call the stages.
"""

import json
import os

GITHUB_USER = "Bardiya-basafa"
REPO_NAME = "code-completation"
REPO_URL = f"https://github.com/{GITHUB_USER}/{REPO_NAME}.git"
COLAB_URL = f"https://colab.research.google.com/github/{GITHUB_USER}/{REPO_NAME}/blob/main/notebooks/tinycode_colab.ipynb"

# --------------------------------------------------------------------------------- shared
# Small HTML helpers used before the repo (and src/pipeline.py) is available.
UI_HELPERS = r'''
import html as _html, json, os, shutil, subprocess, sys, time
from IPython.display import HTML, display

_CSS = """<style>
.tc-box{border-radius:8px;padding:10px 14px;margin:6px 0;font-family:system-ui,sans-serif;font-size:14px;line-height:1.45}
.tc-box b{font-size:15px}.tc-ok{background:#e8f5e9;border-left:6px solid #2e7d32;color:#1b3d1f}
.tc-info{background:#e3f2fd;border-left:6px solid #1565c0;color:#0d2b4d}.tc-warn{background:#fff8e1;border-left:6px solid #f9a825;color:#4a3b00}
.tc-err{background:#ffebee;border-left:6px solid #c62828;color:#4a0d0d}
table.tc-t{border-collapse:collapse;font-family:system-ui,sans-serif;font-size:13px;margin:6px 0}
table.tc-t td,table.tc-t th{border:1px solid #ccc;padding:4px 10px;text-align:left;color:inherit}
</style>"""
_ICON = {"ok": "✅", "info": "ℹ️", "warn": "⚠️", "err": "❌"}

def box(kind, title, body=""):
    display(HTML(_CSS + f'<div class="tc-box tc-{kind}">{_ICON[kind]} <b>{_html.escape(title)}</b>'
                 + (f"<br>{body}" if body else "") + "</div>"))

def checklist(rows):
    """rows: [(kind, item, detail_html)]"""
    t = '<table class="tc-t"><tr><th></th><th>check</th><th>result</th></tr>'
    for kind, item, detail in rows:
        t += f"<tr><td>{_ICON[kind]}</td><td><b>{_html.escape(item)}</b></td><td>{detail}</td></tr>"
    display(HTML(_CSS + t + "</table>"))

class SetupError(Exception):
    """Raised (after a red box explains what to do) to stop "Run all"."""

def stop(title, body):
    box("err", title, body)
    raise SetupError(title)

def gpu_name():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20)
        return out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else None
    except Exception:
        return None

def internet_ok():
    import urllib.request
    try:
        urllib.request.urlopen("https://huggingface.co", timeout=10)
        return True
    except Exception:
        return False

def hf_identity(token):
    """(username, role) for a Hugging Face token, or (None, error)."""
    try:
        from huggingface_hub import HfApi
        info = HfApi(token=token).whoami()
        role = (info.get("auth", {}).get("accessToken", {}) or {}).get("role", "unknown")
        return info["name"], role
    except Exception as e:
        return None, f"{type(e).__name__}"

# The session started when this machine booted: re-running cells does not reset the clock.
# Inside a container /proc/uptime can be the host's uptime (days); then use the time this cell first ran.
try:
    with open("/proc/uptime") as _f:
        _up = float(_f.read().split()[0])
except OSError:
    _up = 0.0
_boot = time.time() - _up if _up < 13 * 3600 else time.time()
SESSION_START = min(globals().get("SESSION_START", time.time()), _boot)
'''


def get_code_cell(platform):
    """Clone/update the repo (or copy it from Drive / a Kaggle dataset) and install packages."""
    if platform == "colab":
        dest = '"/content/tiny-code-completion"'
        local_copy = '''
elif CODE["code_from"] == "drive":
    src = os.path.join("/content/drive/MyDrive", CODE["drive_code_folder"])
    if not os.path.exists(os.path.join(src, "src", "pipeline.py")):
        stop("Code folder not found on Google Drive",
             f"Expected the project at <code>{_html.escape(src)}</code> (with a <code>src/</code> folder inside). "
             "Upload the project folder there, or set <b>Get the code from</b> to <b>GitHub</b> in the settings form.")
    shutil.rmtree(REPO, ignore_errors=True)
    shutil.copytree(src, REPO, ignore=shutil.ignore_patterns("data", "runs", "export", "__pycache__", ".git"))
    print(f"copied the code from {src}")'''
    else:
        dest = '"/tmp/tiny-code-completion"'
        local_copy = '''
elif CODE["code_from"] == "dataset":
    import glob
    hits = sorted(glob.glob("/kaggle/input/*/src/pipeline.py") + glob.glob("/kaggle/input/*/*/src/pipeline.py"))
    if not hits:
        stop("No project dataset attached",
             "Set <code>CODE_FROM = 'github'</code> in the settings cell, or attach the project folder: right panel ▸ "
             "<b>Add Input</b> ▸ your dataset that contains <code>src/</code>, <code>configs/</code>, ...")
    src = os.path.dirname(os.path.dirname(hits[0]))
    shutil.rmtree(REPO, ignore_errors=True)
    shutil.copytree(src, REPO, ignore=shutil.ignore_patterns("data", "runs", "export", "__pycache__", ".git"))
    print(f"copied the code from {src}")'''
    title = ('#@title 📥 Get the code and install packages { display-mode: "form" }' if platform == "colab"
             else "# 📥 Get the code and install packages")
    return f'''
{title}
REPO = {dest}

def _git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True)

if CODE["code_from"] == "github":
    url = CODE["repo_url"].rstrip("/")
    url = url if url.endswith(".git") else url + ".git"
    if SECRETS.get("GITHUB_TOKEN") and url.startswith("https://github.com/"):
        url = url.replace("https://", f"https://x-access-token:{{SECRETS['GITHUB_TOKEN']}}@", 1)
    if os.path.exists(os.path.join(REPO, ".git")):
        r = _git("-C", REPO, "pull", "--ff-only", "origin", CODE["branch"])
        print("updated the code (git pull)" if r.returncode == 0 else f"git pull failed, keeping the current copy:\\n{{r.stderr}}")
    else:
        shutil.rmtree(REPO, ignore_errors=True)
        r = _git("clone", "--depth", "1", "--branch", CODE["branch"], url, REPO)
        if r.returncode != 0:
            stop("Could not download the code from GitHub",
                 f"Tried <code>{{_html.escape(CODE['repo_url'])}}</code>, branch <code>{{_html.escape(CODE['branch'])}}</code>.<br>"
                 "• Check the URL and branch in the settings form.<br>"
                 "• If the repository is private, add a <b>GITHUB_TOKEN</b> secret (a GitHub token with read access).<br>"
                 "• Or get the code another way (see <b>Get the code from</b> in the settings form).")
        print("downloaded the code from GitHub"){local_copy}

os.chdir(REPO)
print("installing packages (about 1-2 minutes) ...")
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], capture_output=True, text=True)
if r.returncode != 0:
    stop("Package installation failed", f"<pre style='white-space:pre-wrap'>{{_html.escape(r.stderr[-3000:])}}</pre>")

if REPO not in sys.path:
    sys.path.insert(0, REPO)
import importlib
import src.pipeline as pl
importlib.reload(pl)
commit = _git("-C", REPO, "rev-parse", "--short", "HEAD").stdout.strip() or "(no git)"
box("ok", "Code ready", f"<code>{{_html.escape(REPO)}}</code> · commit <code>{{commit}}</code>")
'''


PIPELINE_CELL = r'''
{title}
P = pl.Pipeline(pl.Settings(**SETTINGS), repo_dir=REPO)
P.restore()      # dataset + earlier progress from durable storage
P.overview()     # what is already done and what this session will do
'''

STAGE_CELLS = [
    ("tests", "## 1 · Unit tests\nThe CPU test suite (about 2-4 min). A broken checkout fails here, before any GPU time is spent."),
    ("data", "## 2 · Data and tokenizer\nDownloads a ~1.5 GB slice of `codeparrot/codeparrot-clean`, filters it, removes exact and near "
             "duplicates, splits it by repository, trains the 16k BPE tokenizer and tokenizes everything. "
             "CPU work, roughly 45-75 min, done once: later sessions copy the finished dataset back in a few minutes."),
    ("train_main", "## 3 · Main training run\nThe ~34M-parameter model on ~1B tokens. This is the long part (estimated 10-14 h on a T4, so "
                   "usually two sessions). It stops cleanly with a checkpoint before the session budget runs out; "
                   "**Run all** in the next session continues from that checkpoint."),
    ("eval", "## 4 · Evaluation\nPerplexity on held-out repositories, next-line exact match and edit similarity, "
             "HumanEval pass@1 (generated code runs in a sandboxed subprocess). Roughly 20-40 min."),
    ("export", "## 5 · ONNX export\nExports the model with its KV cache to ONNX, checks it against PyTorch, and writes an int8 version."),
    ("bench", "## 6 · Latency benchmark\nPrefill and per-token decode time: PyTorch on GPU and CPU, ONNX Runtime on CPU, with and without the KV cache."),
    ("push_model", "## 7 · Publish the model\nUploads weights, tokenizer, ONNX files and a model card to your Hugging Face account."),
    ("service_check", "## 8 · Service check\nStarts the FastAPI service on CPU with the ONNX model (no torch) and sends three completion requests."),
    ("scaling", "## 9 · Scaling sweep\nThree model sizes, each trained on the same 200M tokens. Estimated 4-6 h in total."),
    ("ablations", "## 10 · Ablations\nLearned positions instead of RoPE, and GELU instead of SwiGLU, at the medium size. "
                  "The baseline is the medium scaling run, so it is not trained twice. Estimated 2-4 h."),
    ("report", "## 11 · Experiment report\nTables, the power-law fit and the plots, from every finished run."),
    ("demo", "## 12 · Try it: Gradio demo\nAn editor with a **Complete** button, served from the ONNX model on CPU, with a public link."),
]


def stage_cell(platform, key):
    head = f'#@title ▶ Run stage: {key} {{ display-mode: "form" }}\n' if platform == "colab" else ""
    return head + f'P.run("{key}")'


# ---------------------------------------------------------------------------------- Colab
COLAB_INTRO = f"""
# tinycode: the whole project in one notebook (Google Colab)

<a href="{COLAB_URL}" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

This notebook runs everything: tests → data → tokenizer → training → evaluation → ONNX export → benchmark →
publish → service check → scaling sweep → ablations → report → demo.

### What you do (about 3 minutes)

| step | where | what |
|---|---|---|
| 1 | menu **Runtime ▸ Change runtime type** | choose **T4 GPU** (the notebook asks for it already; just check) |
| 2 | left sidebar, 🔑 **Secrets** | add **`HF_TOKEN`** (a *write* token from https://huggingface.co/settings/tokens) and turn on **Notebook access**. If the GitHub repo is private, also add **`GITHUB_TOKEN`**. |
| 3 | the **⚙️ Settings** form below | check the choices (the defaults run the full project) |
| 4 | menu **Runtime ▸ Run all** (Ctrl+F9) | Google asks once to connect your Drive: allow it. If a secret is missing, a box asks you to paste it. |

### When the session ends before everything is done

The full project needs more than one Colab session (the main run alone is estimated at 10-14 h on a T4).
Everything is saved to your Google Drive as it goes. **Open this notebook again and press Run all.**
Finished stages are skipped and training resumes from its last checkpoint. The table under
**Pipeline status** shows what is done and what is left.

Keep this browser tab open while it runs: free Colab stops sessions that look idle.

> First time? Pick **Smoke test** in the form. It runs every stage on tiny data in about 20-30 minutes, so you know
> everything works before you spend hours of GPU time. Its files go to a separate `smoke/` folder.
"""

COLAB_SETTINGS = rf'''
#@title ⚙️ Settings: fill in this form, then press Runtime ▸ Run all {{ display-mode: "form" }}

#@markdown ### 1. What to run
RUN_MODE = "Full project" #@param ["Full project", "Smoke test (tiny data and budgets, ~20-30 min)"]
#@markdown Stages (data and main training always run; turn off what you do not want):
RUN_TESTS = True #@param {{type:"boolean"}}
EVALUATE = True #@param {{type:"boolean"}}
EXPORT_ONNX_AND_BENCHMARK = True #@param {{type:"boolean"}}
PUBLISH_MODEL_TO_HF = True #@param {{type:"boolean"}}
SERVICE_CHECK = True #@param {{type:"boolean"}}
SCALING_SWEEP = True #@param {{type:"boolean"}}
ABLATIONS = True #@param {{type:"boolean"}}
GRADIO_DEMO_AT_THE_END = True #@param {{type:"boolean"}}

#@markdown ### 2. Where progress is saved
STORAGE = "Google Drive (recommended)" #@param ["Google Drive (recommended)", "Hugging Face Hub (private repo, needs HF_TOKEN)"]
DRIVE_FOLDER = "tinycode" #@param {{type:"string"}}
#@markdown <small>Folder inside *My Drive* for the dataset, checkpoints, results and the ONNX model.</small>

#@markdown ### 3. Hugging Face (repos are created in your account)
MODEL_REPO = "tiny-code-completion" #@param {{type:"string"}}
MAKE_MODEL_PUBLIC = False #@param {{type:"boolean"}}
DATA_REPO = "tinycode-data" #@param {{type:"string"}}
CHECKPOINT_REPO = "tinycode-checkpoints" #@param {{type:"string"}}
#@markdown <small>The data and checkpoint repos are always private and are used only with Hub storage.</small>

#@markdown ### 4. Session length
SESSION_HOURS = 11 #@param {{type:"slider", min:1, max:24, step:0.5}}
#@markdown <small>Training stops with a checkpoint before this many hours. Free Colab: at most ~12 (often less). Colab Pro: up to 24.</small>

#@markdown ### 5. Code
GET_CODE_FROM = "GitHub" #@param ["GitHub", "Google Drive folder"]
REPO_URL = "{REPO_URL}" #@param {{type:"string"}}
BRANCH = "main" #@param {{type:"string"}}
DRIVE_CODE_FOLDER = "tiny-code-completion" #@param {{type:"string"}}
#@markdown <small>Only used with *Google Drive folder*: the project folder inside *My Drive*.</small>
''' + UI_HELPERS + r'''
stages = ["data", "train_main"]
stages += ["tests"] if RUN_TESTS else []
stages += ["eval"] if EVALUATE else []
stages += ["export", "bench"] if EXPORT_ONNX_AND_BENCHMARK else []
stages += ["push_model"] if PUBLISH_MODEL_TO_HF else []
stages += ["service_check"] if SERVICE_CHECK else []
stages += ["scaling"] if SCALING_SWEEP else []
stages += ["ablations"] if ABLATIONS else []
stages += ["report"] if (SCALING_SWEEP or ABLATIONS) else []
stages += ["demo"] if GRADIO_DEMO_AT_THE_END else []

USE_DRIVE = STORAGE.startswith("Google Drive")
SETTINGS = dict(
    platform="colab",
    mode="smoke" if RUN_MODE.startswith("Smoke") else "full",
    storage="drive" if USE_DRIVE else "hub",
    persist_dir=os.path.join("/content/drive/MyDrive", DRIVE_FOLDER.strip("/") or "tinycode") if USE_DRIVE else "/content/tinycode",
    work_dir="/content/work",
    session_hours=float(SESSION_HOURS),
    stages=stages,
    data_repo=DATA_REPO.strip(), state_repo=CHECKPOINT_REPO.strip(), model_repo=MODEL_REPO.strip(),
    model_public=bool(MAKE_MODEL_PUBLIC),
    cpu_threads=min(os.cpu_count() or 2, 4),
    interactive=True,
    session_start=SESSION_START,
)
CODE = dict(code_from="github" if GET_CODE_FROM == "GitHub" else "drive",
            repo_url=REPO_URL.strip(), branch=BRANCH.strip() or "main", drive_code_folder=DRIVE_CODE_FOLDER.strip("/"))
box("ok", "Settings saved for this run",
    f"mode <b>{SETTINGS['mode']}</b> · storage <b>{SETTINGS['storage']}</b> (<code>{_html.escape(SETTINGS['persist_dir'])}</code>) · "
    f"session budget <b>{SESSION_HOURS} h</b> · stages: {', '.join(stages)}")
'''

COLAB_CONNECT = r'''
#@title 🔌 Connect: GPU, Google Drive and secrets { display-mode: "form" }
rows = []

# --- GPU -------------------------------------------------------------------------------
gpu = gpu_name()
if gpu:
    rows.append(("ok", "GPU", _html.escape(gpu)))
elif SETTINGS["mode"] == "smoke":
    rows.append(("warn", "GPU", "none: the smoke test still works on CPU, just slower"))
else:
    checklist(rows + [("err", "GPU", "none")])
    stop("No GPU in this runtime",
         "Menu <b>Runtime ▸ Change runtime type</b> ▸ <b>Hardware accelerator: T4 GPU</b> ▸ <b>Save</b>, "
         "then <b>Runtime ▸ Run all</b> again. (If Colab says no GPU is available, try again later or use the Kaggle notebook.)")

# --- Google Drive ----------------------------------------------------------------------
if SETTINGS["storage"] == "drive" or CODE["code_from"] == "drive":
    from google.colab import drive
    if not os.path.ismount("/content/drive"):
        print("A Google window asks you to allow access to your Drive. Please allow it.")
        drive.mount("/content/drive")
    os.makedirs(SETTINGS["persist_dir"], exist_ok=True)
    rows.append(("ok", "Google Drive", f"progress is saved in <code>{_html.escape(SETTINGS['persist_dir'])}</code>"))
else:
    rows.append(("info", "Google Drive", "not used (Hub storage)"))

# --- Secrets ---------------------------------------------------------------------------
from google.colab import userdata
from getpass import getpass

SECRETS = {}
def _colab_secret(name):
    try:
        return userdata.get(name), None
    except Exception as e:  # SecretNotFoundError / NotebookAccessError
        return None, type(e).__name__

need_hf = SETTINGS["storage"] == "hub" or "push_model" in SETTINGS["stages"]
for name, required, why in [
    ("HF_TOKEN", need_hf, "needed to publish the model" + (" and to save progress (Hub storage)" if SETTINGS["storage"] == "hub" else "")),
    ("GITHUB_TOKEN", False, "only for a private GitHub repo"),
]:
    value, err = _colab_secret(name)
    if not value and required:
        box("warn", f"Secret {name} not available ({err})",
            f"It is {why}. Best: add it in the 🔑 <b>Secrets</b> sidebar and turn on <b>Notebook access</b>. "
            "Or paste it in the box below now (it is not saved in the notebook). Leave it empty and press Enter to skip.")
        value = getpass(f"Paste {name} (or press Enter to skip): ").strip() or None
    if value:
        SECRETS[name] = value
        if name != "GITHUB_TOKEN":
            os.environ[name] = value

# --- Hugging Face account check -------------------------------------------------------------
if SECRETS.get("HF_TOKEN"):
    user, role = hf_identity(SECRETS["HF_TOKEN"])
    if user is None:
        rows.append(("err", "HF_TOKEN", f"rejected by Hugging Face ({_html.escape(role)})"))
    elif role == "read":
        rows.append(("warn", "HF_TOKEN", f"user <b>{_html.escape(user)}</b>, but this is a <b>read</b> token: publishing will fail. Make a write token."))
    else:
        rows.append(("ok", "HF_TOKEN", f"user <b>{_html.escape(user)}</b> ({_html.escape(role)})"))
else:
    rows.append(("warn" if need_hf else "info", "HF_TOKEN", "not set" + (": publishing is skipped" if "push_model" in SETTINGS["stages"] else "")))
if SETTINGS["storage"] == "hub" and not SECRETS.get("HF_TOKEN") and SETTINGS["mode"] == "full":
    checklist(rows)
    stop("Hub storage needs HF_TOKEN", "Without it nothing survives the session. Add the secret, or choose Google Drive storage in the settings form.")
rows.append(("ok" if SECRETS.get("GITHUB_TOKEN") else "info", "GITHUB_TOKEN", "set" if SECRETS.get("GITHUB_TOKEN") else "not set (fine for a public repo)"))
checklist(rows)
'''

COLAB_FINAL = r'''
#@title 🏁 Summary and downloads { display-mode: "form" }
DOWNLOAD_RESULTS_ZIP = False #@param {type:"boolean"}
#@markdown <small>Tick to download a zip of the results folder (metrics JSON, tables, plots) to your computer.</small>
P.summary()
if SETTINGS["storage"] == "drive":
    box("info", "Your files are on Google Drive", f"<code>{_html.escape(P.root)}</code>: <code>results/</code>, "
        "<code>export/</code> (ONNX model + tokenizer), <code>runs/</code> (checkpoints, logs).")
if DOWNLOAD_RESULTS_ZIP:
    from google.colab import files
    files.download(shutil.make_archive("/content/tinycode_results", "zip", P.results))
'''


def colab_cells():
    cells = [
        ("md", COLAB_INTRO),
        ("code", COLAB_SETTINGS),
        ("code", COLAB_CONNECT),
        ("code", get_code_cell("colab")),
        ("md", "## Pipeline status\nWhat is already done (from earlier sessions) and what this session will do."),
        ("code", PIPELINE_CELL.format(title='#@title 📋 Restore earlier progress and show the plan { display-mode: "form" }')),
    ]
    for key, md in STAGE_CELLS:
        cells += [("md", md), ("code", stage_cell("colab", key))]
    cells += [("md", "## Summary"), ("code", COLAB_FINAL)]
    return cells


# --------------------------------------------------------------------------------- Kaggle
# The Kaggle notebook is fully non-interactive: no form, no getpass, no button. Every value is a plain
# Python variable in the first code cell, so "Save Version ▸ Save & Run All (Commit)" runs it in the
# background with the laptop closed.
KAGGLE_INTRO = f"""
# tinycode: the whole project in one notebook (Kaggle, runs in the background)

This notebook runs everything: tests → data → tokenizer → training → evaluation → ONNX export → benchmark →
publish → service check → scaling sweep → ablations → report.

It never asks you anything while it runs. All settings are plain values in the **⚙️ Settings** cell below,
so you can start it with **Save & Run All** and close your laptop.

Kaggle deletes the disk when a session ends, so progress (dataset, checkpoints, results) is saved to **private
repos in your Hugging Face account**. That is why a Hugging Face *write* token is required.

### What you do once (about 5 minutes)

| step | where | what |
|---|---|---|
| 1 | right panel ▸ **Session options** | **Accelerator: GPU T4 x2** (one GPU is used). **Internet: On** (needs a phone-verified Kaggle account). |
| 2 | menu **Add-ons ▸ Secrets** | add a secret with the label **`HF_TOKEN`** and a *write* token from https://huggingface.co/settings/tokens as its value. Tick **Attached** for *this* notebook. |
| 2b | *(only if step 2 does not work)* | paste the token into `HF_TOKEN_STATIC` in the **⚙️ Settings** cell. Keep the notebook **private** if you do this. |
| 3 | the **⚙️ Settings** cell | check the values (the defaults run the full project) |
| 4 | top right **Save Version** | choose **Save & Run All (Commit)** ▸ **Save**. You can now close the laptop. |

### Long runs: start Save & Run All again

The full project needs several ~12-hour sessions (the main run alone is estimated at 10-14 h). Each background
run works for up to `SESSION_HOURS`, saves everything to the Hub and stops cleanly. **When it has finished, start
another Save & Run All** until the summary at the bottom says everything is done. Finished stages are skipped,
and training resumes from its checkpoint.

To watch a background run: the notebook's page ▸ **Versions** (or *Your Work*) ▸ the running version ▸ **Log**.
The final results and the ONNX model are copied to the version's **Output** tab (`/kaggle/working/tinycode_outputs`).

If a stage fails in a background run, the failure is recorded and the stages that do not depend on it still run.
The summary at the bottom lists what failed.

> First time? Set `RUN_MODE = "smoke"`. It runs every stage on tiny data in about 20-30 minutes, so you know
> everything works before you spend GPU hours. It uses separate `-smoke` repos.
"""

KAGGLE_SETTINGS = rf'''
# ⚙️ Settings: edit the values here, then Save Version ▸ Save & Run All (Commit). Nothing is asked while it runs.

RUN_MODE = "full"            # "full" = the whole project, "smoke" = every stage on tiny data (~20-30 min)
SESSION_HOURS = 11.25        # training saves a checkpoint and stops before this; Kaggle ends sessions at 12 h

# Stages (data and main training always run). Set to False what you do not want.
RUN_TESTS = True
EVALUATE = True
EXPORT_ONNX_AND_BENCHMARK = True
PUBLISH_MODEL_TO_HF = True
SERVICE_CHECK = True
SCALING_SWEEP = True
ABLATIONS = True

# Hugging Face repos, created in your account (the data and checkpoint repos are always private)
MODEL_REPO = "tiny-code-completion"
MAKE_MODEL_PUBLIC = False
DATA_REPO = "tinycode-data"
CHECKPOINT_REPO = "tinycode-checkpoints"

# Hugging Face write token. Normally leave this empty: it is read from the Kaggle secret HF_TOKEN
# (Add-ons ▸ Secrets, "Attached" ticked). Only if that does not work, paste the token here
# ("hf_..."). Then keep this notebook PRIVATE and never put it on GitHub.
HF_TOKEN_STATIC = ""

# Code
CODE_FROM = "github"         # "github", or "dataset" = a Kaggle dataset with the project folder attached as input
REPO_URL = "{REPO_URL}"
BRANCH = "main"
''' + UI_HELPERS + r'''
IN_BATCH = os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "Interactive") == "Batch"   # Save & Run All (commit)
RUN_MODE = RUN_MODE.strip().lower()
if RUN_MODE not in ("full", "smoke"):
    stop("RUN_MODE must be \"full\" or \"smoke\"", f"It is <code>{_html.escape(RUN_MODE)}</code>. Fix it in the ⚙️ Settings cell.")
if CODE_FROM not in ("github", "dataset"):
    stop("CODE_FROM must be \"github\" or \"dataset\"", f"It is <code>{_html.escape(CODE_FROM)}</code>. Fix it in the ⚙️ Settings cell.")

stages = ["data", "train_main"]
stages += ["tests"] if RUN_TESTS else []
stages += ["eval"] if EVALUATE else []
stages += ["export", "bench"] if EXPORT_ONNX_AND_BENCHMARK else []
stages += ["push_model"] if PUBLISH_MODEL_TO_HF else []
stages += ["service_check"] if SERVICE_CHECK else []
stages += ["scaling"] if SCALING_SWEEP else []
stages += ["ablations"] if ABLATIONS else []
stages += ["report"] if (SCALING_SWEEP or ABLATIONS) else []
# no Gradio demo: nobody is there to use it in a background run

SETTINGS = dict(
    platform="kaggle", mode=RUN_MODE, storage="hub",
    persist_dir="/tmp/tinycode", work_dir="/tmp/tinycode_work",
    session_hours=min(float(SESSION_HOURS), 11.75), stages=stages,
    data_repo=DATA_REPO.strip(), state_repo=CHECKPOINT_REPO.strip(), model_repo=MODEL_REPO.strip(),
    model_public=bool(MAKE_MODEL_PUBLIC),
    cpu_threads=min(os.cpu_count() or 2, 4),
    interactive=False,       # never wait for input
    stop_on_error=False,     # a failed stage is recorded; independent stages and the summary still run
    session_start=SESSION_START,
)
CODE = dict(code_from=CODE_FROM, repo_url=REPO_URL.strip(), branch=BRANCH.strip() or "main")
box("ok", "Settings", f"mode <b>{RUN_MODE}</b> · session budget <b>{SETTINGS['session_hours']} h</b> · "
    f"run type <b>{'background (Save & Run All)' if IN_BATCH else 'interactive'}</b> · stages: {', '.join(stages)}")
'''

KAGGLE_CONNECT = r'''
# 🔌 Connect: GPU, internet and the Hugging Face token (no questions asked)
rows = []

gpu = gpu_name()
if gpu:
    rows.append(("ok", "GPU", _html.escape(gpu)))
elif SETTINGS["mode"] == "smoke":
    rows.append(("warn", "GPU", "none: the smoke test still works on CPU, just slower"))
else:
    checklist(rows + [("err", "GPU", "none")])
    stop("No GPU in this session",
         "Right panel ▸ <b>Session options</b> ▸ <b>Accelerator: GPU T4 x2</b>, then Save & Run All again. "
         "(Stopped now so no session time is wasted training on the CPU.)")

if not internet_ok():
    checklist(rows + [("err", "Internet", "off")])
    stop("No internet in this session",
         "Right panel ▸ <b>Session options</b> ▸ <b>Internet: On</b>, then Save & Run All again. "
         "Kaggle allows internet only for phone-verified accounts: <i>Settings ▸ Phone verification</i>.")
rows.append(("ok", "Internet", "on"))

# --- Hugging Face token: Kaggle secret (several common labels), then environment, then HF_TOKEN_STATIC ---------
SECRET_LABELS = ["HF_TOKEN", "hf_token", "HUGGINGFACE_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_API_TOKEN", "hf"]

def _kaggle_secret(label):
    """(value, None) or (None, reason). The reason is shown, so a failure is never silent."""
    try:
        from kaggle_secrets import UserSecretsClient
    except ImportError:
        return None, "kaggle_secrets is not available (not running on Kaggle?)"
    try:
        value = UserSecretsClient().get_secret(label)
        return (value.strip(), None) if value and value.strip() else (None, "empty value")
    except Exception as e:
        return None, f"{type(e).__name__}: {str(e)[:200]}"

HF_TOKEN_VALUE, token_source, tried = None, None, []
for label in SECRET_LABELS:
    value, why = _kaggle_secret(label)
    if value:
        HF_TOKEN_VALUE, token_source = value, f"Kaggle secret <code>{label}</code>"
        break
    tried.append(f"<code>{label}</code>: {_html.escape(why)}")
    if why and why.startswith("kaggle_secrets"):
        break
if not HF_TOKEN_VALUE:
    for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if os.environ.get(var, "").strip():
            HF_TOKEN_VALUE, token_source = os.environ[var].strip(), f"environment variable <code>{var}</code>"
            break
if not HF_TOKEN_VALUE and HF_TOKEN_STATIC.strip():
    HF_TOKEN_VALUE, token_source = HF_TOKEN_STATIC.strip(), "<code>HF_TOKEN_STATIC</code> in the settings cell"

SECRETS = {}
if HF_TOKEN_VALUE:
    SECRETS["HF_TOKEN"] = HF_TOKEN_VALUE
    os.environ["HF_TOKEN"] = HF_TOKEN_VALUE            # read by huggingface_hub here and in every subprocess
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN_VALUE
github_token, _ = _kaggle_secret("GITHUB_TOKEN")      # optional: only for a private GitHub repo
if github_token:
    SECRETS["GITHUB_TOKEN"] = github_token

HF_USER = None
if HF_TOKEN_VALUE:
    HF_USER, role = hf_identity(HF_TOKEN_VALUE)
    if HF_USER is None:
        rows.append(("err", "HF_TOKEN", f"from {token_source}, but rejected by Hugging Face ({_html.escape(role)})"))
    elif role == "read":
        rows.append(("err", "HF_TOKEN", f"from {token_source}: user <b>{_html.escape(HF_USER)}</b>, but it is a "
                     "<b>read</b> token, so saving will fail"))
    else:
        rows.append(("ok", "HF_TOKEN", f"from {token_source}: user <b>{_html.escape(HF_USER)}</b> ({_html.escape(role)})"))
else:
    rows.append(("err" if SETTINGS["mode"] == "full" else "warn", "HF_TOKEN",
                 "not found. Tried the Kaggle secrets:<br>" + "<br>".join(tried)))
rows.append(("ok" if SECRETS.get("GITHUB_TOKEN") else "info", "GITHUB_TOKEN",
             "set" if SECRETS.get("GITHUB_TOKEN") else "not set (fine for a public repo)"))
checklist(rows)

if SETTINGS["mode"] == "full" and (not HF_TOKEN_VALUE or HF_USER is None or role == "read"):
    stop("The full project needs a working Hugging Face write token",
         "Kaggle deletes the disk after each session, so progress must be saved to Hugging Face. "
         "Stopped now so the session is not wasted. Fix one of these, then Save & Run All again:<br>"
         "• Menu <b>Add-ons ▸ Secrets</b>: a secret labelled <b>HF_TOKEN</b> whose value is a <b>write</b> token, "
         "with <b>Attached</b> ticked for <i>this</i> notebook (secrets are attached per notebook).<br>"
         "• Or paste the token into <code>HF_TOKEN_STATIC</code> in the ⚙️ Settings cell (keep the notebook private).<br>"
         "• Or set <code>RUN_MODE = \"smoke\"</code> to test without saving.")
'''

KAGGLE_FINAL = r'''
# 🏁 Summary, and copy the results to the notebook's Output tab
P.summary()
OUT = "/kaggle/working/tinycode_outputs"
os.makedirs(OUT, exist_ok=True)
for name in ("results", "export"):
    src = os.path.join(P.root, name)
    if os.path.isdir(src):
        shutil.copytree(src, os.path.join(OUT, name), dirs_exist_ok=True)
best = P.main_ckpt
if os.path.exists(best):
    shutil.copy(best, os.path.join(OUT, "best.pt"))
box("info", "Files for download", f"<code>{OUT}</code> (results, ONNX model, best checkpoint): the <b>Output</b> "
    "tab of this notebook version. Everything is also in your Hugging Face repos.")
failed = [k for k, (kind, _) in P.status.items() if kind == "err"]
print("TINYCODE SUMMARY:", json.dumps({k: v[1] for k, v in P.status.items()}))   # easy to find in the log
if failed:
    print("FAILED STAGES:", ", ".join(failed))
'''


def kaggle_cells():
    cells = [
        ("md", KAGGLE_INTRO),
        ("md", "## ⚙️ Settings\nEdit the values in this cell. Nothing is asked while the notebook runs."),
        ("code", KAGGLE_SETTINGS),
        ("md", "## 🔌 Connect\nChecks the GPU, internet and the Hugging Face token. If something is missing, a red box "
               "says exactly what to fix, and the run stops at once so no GPU time is wasted."),
        ("code", KAGGLE_CONNECT),
        ("code", get_code_cell("kaggle")),
        ("md", "## Pipeline status\nWhat is already done (downloaded from your Hugging Face repos) and what this session will do."),
        ("code", PIPELINE_CELL.format(title="# 📋 Restore earlier progress and show the plan")),
    ]
    for key, md in STAGE_CELLS:
        if key == "demo":  # interactive only
            continue
        cells += [("md", md), ("code", stage_cell("kaggle", key))]
    cells += [("md", "## Summary"), ("code", KAGGLE_FINAL)]
    return cells


# -------------------------------------------------------------------------------- writing
def cell(kind, src):
    src = src.strip("\n")
    lines = [l + "\n" for l in src.split("\n")]
    lines[-1] = lines[-1].rstrip("\n")
    if kind == "md":
        return {"cell_type": "markdown", "metadata": {}, "source": lines}
    meta = {"cellView": "form"} if src.startswith("#@title") else {}
    return {"cell_type": "code", "metadata": meta, "execution_count": None, "outputs": [], "source": lines}


NOTEBOOKS = {
    "tinycode_colab.ipynb": (colab_cells, {
        "accelerator": "GPU",
        "colab": {"gpuType": "T4", "provenance": [], "name": "tinycode_colab.ipynb"},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }),
    "tinycode_kaggle.ipynb": (kaggle_cells, {
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True,
                   "language": "python", "sourceType": "notebook"},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }),
}


def main():
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "notebooks")
    os.makedirs(out_dir, exist_ok=True)
    for old in os.listdir(out_dir):  # the notebooks folder holds only generated notebooks
        if old.endswith(".ipynb") and old not in NOTEBOOKS:
            os.remove(os.path.join(out_dir, old))
            print("removed", old)
    for name, (cells_fn, metadata) in NOTEBOOKS.items():
        nb = {"cells": [cell(k, s) for k, s in cells_fn()], "metadata": metadata, "nbformat": 4, "nbformat_minor": 5}
        with open(os.path.join(out_dir, name), "w") as f:
            json.dump(nb, f, indent=1, ensure_ascii=False)
        print("wrote", name)


if __name__ == "__main__":
    main()
