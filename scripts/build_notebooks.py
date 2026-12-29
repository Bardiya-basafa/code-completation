"""Regenerate the two project notebooks from the cell definitions below (stdlib only).

    python scripts/build_notebooks.py

notebooks/tinycode_colab.ipynb   Google Colab: settings via Colab forms, storage on Google Drive.
notebooks/tinycode_kaggle.ipynb  Kaggle: settings via an ipywidgets form, storage on the HF Hub.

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

# The session started when this virtual machine booted: re-running cells does not reset the clock.
with open("/proc/uptime") as _f:
    SESSION_START = min(globals().get("SESSION_START", time.time()), time.time() - float(_f.read().split()[0]))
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
             "Choose <b>GitHub</b> in the settings form, or attach the project folder: right panel ▸ "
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
KAGGLE_INTRO = """
# tinycode: the whole project in one notebook (Kaggle)

This notebook runs everything: tests → data → tokenizer → training → evaluation → ONNX export → benchmark →
publish → service check → scaling sweep → ablations → report → demo.

Kaggle deletes the disk when a session ends, so progress (dataset, checkpoints, results) is saved to **private
repos in your Hugging Face account**. That is why `HF_TOKEN` is required here.

### What you do once (about 5 minutes)

| step | where | what |
|---|---|---|
| 1 | right panel ▸ **Session options** | **Accelerator: GPU T4 x2** (one GPU is used). **Internet: On** (needs a phone-verified Kaggle account). |
| 2 | menu **Add-ons ▸ Secrets** | add **`HF_TOKEN`** (a *write* token from https://huggingface.co/settings/tokens), and **`GITHUB_TOKEN`** if the repo is private. Tick **Attached** for this notebook. |
| 3 | **Run all** | a settings form appears below **⚙️ Settings**. Check it and click **▶ Start**. (If you do not touch it, it starts by itself after 3 minutes with the shown values.) |

### Long runs: Save & Run All

The full project needs several 12-hour sessions (the main run alone is estimated at 10-14 h). You do not need to
watch them: after you clicked **▶ Start** once, your settings are stored in your Hugging Face checkpoint repo.
Then use **Save Version ▸ Save & Run All (Commit)**. That background run reads the stored settings, works for up
to ~12 h, saves everything to the Hub and stops cleanly. **Start another Save & Run All until the summary at the
bottom says everything is done.** Finished stages are skipped and training resumes from its checkpoint.

The final results and the ONNX model are also copied to the notebook's **Output** tab (`/kaggle/working/tinycode_outputs`).

> First time? Pick **Smoke test** in the form. It runs every stage on tiny data in about 20-30 minutes, so you know
> everything works before you spend GPU hours. It uses separate `-smoke` repos.
"""

KAGGLE_CONNECT = UI_HELPERS + r'''
# 🔌 Connect: GPU, internet and secrets
IN_BATCH = os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "Interactive") == "Batch"   # "Save & Run All" commit
rows = []

gpu = gpu_name()
rows.append(("ok", "GPU", _html.escape(gpu)) if gpu else
            ("warn", "GPU", "none: right panel ▸ Session options ▸ Accelerator ▸ <b>GPU T4 x2</b> (the smoke test also runs on CPU)"))

if not internet_ok():
    checklist(rows + [("err", "Internet", "off")])
    stop("No internet in this session",
         "Right panel ▸ <b>Session options</b> ▸ <b>Internet: On</b>, then <b>Run all</b> again. "
         "Kaggle allows internet only for phone-verified accounts: <i>Settings ▸ Phone verification</i>.")
rows.append(("ok", "Internet", "on"))

SECRETS = {}
def _kaggle_secret(name):
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(name)
    except Exception:
        return None

for name, why in [("HF_TOKEN", "saves all progress between sessions and publishes the model"),
                  ("GITHUB_TOKEN", "only for a private GitHub repo")]:
    value = _kaggle_secret(name)
    if not value and name == "HF_TOKEN" and not IN_BATCH:
        from getpass import getpass
        box("warn", "Secret HF_TOKEN is not attached",
            f"It {why}. Best: menu <b>Add-ons ▸ Secrets</b>, add <b>HF_TOKEN</b>, tick <b>Attached</b>. "
            "Or paste it in the box below now (it is not saved in the notebook). Press Enter to skip (smoke test only).")
        value = getpass("Paste HF_TOKEN (or press Enter to skip): ").strip() or None
    if value:
        SECRETS[name] = value
        if name != "GITHUB_TOKEN":
            os.environ[name] = value

HF_USER = None
if SECRETS.get("HF_TOKEN"):
    HF_USER, role = hf_identity(SECRETS["HF_TOKEN"])
    if HF_USER is None:
        rows.append(("err", "HF_TOKEN", f"rejected by Hugging Face ({_html.escape(role)}): make a new write token"))
    elif role == "read":
        rows.append(("err", "HF_TOKEN", f"user <b>{_html.escape(HF_USER)}</b>, but it is a <b>read</b> token: saving will fail. Make a write token."))
    else:
        rows.append(("ok", "HF_TOKEN", f"user <b>{_html.escape(HF_USER)}</b> ({_html.escape(role)})"))
else:
    rows.append(("warn", "HF_TOKEN", "not set: only the smoke test can run, and nothing is saved"))
rows.append(("ok" if SECRETS.get("GITHUB_TOKEN") else "info", "GITHUB_TOKEN", "set" if SECRETS.get("GITHUB_TOKEN") else "not set (fine for a public repo)"))
rows.append(("info", "Run type", "background (Save & Run All): uses the stored settings" if IN_BATCH else "interactive"))
checklist(rows)
'''

KAGGLE_SETTINGS = rf'''
# ⚙️ Settings form. Change the values, then click ▶ Start.
import glob
import ipywidgets as W

SETTINGS_FILE = "/kaggle/working/tinycode_settings.json"
SETTINGS_REPO = "tinycode-checkpoints"   # where the form stores its values for background runs
AUTO_START_SECONDS = 180

DEFAULTS = dict(
    mode="full", session_hours=11.25,
    stages=["tests", "data", "train_main", "eval", "export", "bench", "push_model", "service_check",
            "scaling", "ablations", "report", "demo"],
    data_repo="tinycode-data", state_repo="tinycode-checkpoints", model_repo="tiny-code-completion", model_public=False,
    code_from="dataset" if glob.glob("/kaggle/input/*/src/pipeline.py") else "github",
    repo_url="{REPO_URL}", branch="main",
)

def _load_saved():
    """Values stored by an earlier ▶ Start: this session's file first, then the HF checkpoint repo."""
    if os.path.exists(SETTINGS_FILE):
        return json.load(open(SETTINGS_FILE)), "this session"
    if HF_USER:
        try:
            from huggingface_hub import hf_hub_download
            p = hf_hub_download(f"{{HF_USER}}/{{SETTINGS_REPO}}", "settings.json", repo_type="model")
            return json.load(open(p)), f"your Hugging Face repo {{HF_USER}}/{{SETTINGS_REPO}}"
        except Exception:
            pass
    return {{}}, None

def _save(values):
    json.dump(values, open(SETTINGS_FILE, "w"), indent=2)
    if HF_USER:
        try:
            from huggingface_hub import HfApi
            api = HfApi()
            api.create_repo(f"{{HF_USER}}/{{SETTINGS_REPO}}", private=True, exist_ok=True)
            api.upload_file(path_or_fileobj=json.dumps(values, indent=2).encode(), path_in_repo="settings.json",
                            repo_id=f"{{HF_USER}}/{{SETTINGS_REPO}}", commit_message="notebook settings")
            return True
        except Exception as e:
            box("warn", "Could not store the settings on the Hub", _html.escape(f"{{type(e).__name__}}: {{e}}")
                + "<br>Background runs will use the default values.")
    return False

saved, saved_from = _load_saved()
V = {{**DEFAULTS, **saved}}

STAGE_LABELS = [
    ("tests", "Unit tests (CPU, ~3 min)"), ("data", "Data + tokenizer (required)"), ("train_main", "Main training run (required)"),
    ("eval", "Evaluation"), ("export", "ONNX export"), ("bench", "Latency benchmark"), ("push_model", "Publish model to HF"),
    ("service_check", "FastAPI service check"), ("scaling", "Scaling sweep (3 sizes)"), ("ablations", "Ablations"),
    ("report", "Experiment report"), ("demo", "Gradio demo at the end"),
]
REQUIRED = {{"data", "train_main"}}

def run_settings_form():
    lay, sty = W.Layout(width="560px"), {{"description_width": "190px"}}
    mode = W.ToggleButtons(options=[("Full project", "full"), ("Smoke test (~20-30 min)", "smoke")], value=V["mode"],
                           description="Run", style=sty)
    stage_boxes = {{k: W.Checkbox(value=(k in V["stages"]) or k in REQUIRED, description=label, disabled=k in REQUIRED,
                                 indent=False, layout=W.Layout(width="270px")) for k, label in STAGE_LABELS}}
    hours = W.FloatSlider(value=V["session_hours"], min=1, max=11.75, step=0.25, description="Session budget (h)",
                          style=sty, layout=lay, readout_format=".2f")
    model_repo = W.Text(value=V["model_repo"], description="Model repo", style=sty, layout=lay)
    public = W.Checkbox(value=V["model_public"], description="Make the published model public", indent=False)
    data_repo = W.Text(value=V["data_repo"], description="Dataset repo (private)", style=sty, layout=lay)
    state_repo = W.Text(value=V["state_repo"], description="Checkpoint repo (private)", style=sty, layout=lay)
    code_from = W.ToggleButtons(options=[("GitHub", "github"), ("Attached Kaggle dataset", "dataset")],
                                value=V["code_from"], description="Get the code from", style=sty)
    repo_url = W.Text(value=V["repo_url"], description="GitHub URL", style=sty, layout=lay)
    branch = W.Text(value=V["branch"], description="Branch", style=sty, layout=lay)
    start = W.Button(description="▶ Start", button_style="success", layout=W.Layout(width="200px", height="44px"))
    countdown = W.HTML()
    bar = W.IntProgress(min=0, max=AUTO_START_SECONDS, value=0, layout=W.Layout(width="560px"))

    h = lambda t: W.HTML(f"<h4 style='margin:14px 0 4px 0'>{{t}}</h4>")
    small = lambda t: W.HTML(f"<small style='color:#666'>{{t}}</small>")
    form = W.VBox([
        h("1 · What to run"), mode,
        W.GridBox(list(stage_boxes.values()), layout=W.Layout(grid_template_columns="repeat(2, 280px)")),
        h("2 · Time"), hours, small("Training saves a checkpoint and stops before this. Kaggle sessions end at 12 h."),
        h("3 · Hugging Face repos (in your account)"), model_repo, public, data_repo, state_repo,
        small("Progress is saved in the dataset and checkpoint repos; the form values are stored in "
              f"<code>{{SETTINGS_REPO}}</code> for background runs."),
        h("4 · Code"), code_from, repo_url, branch,
        W.HTML("<br>"), start, countdown, bar,
    ], layout=W.Layout(border="1px solid #ccc", padding="10px 16px", width="640px"))

    state = {{"clicked": False, "touched": False}}
    start.on_click(lambda _: state.update(clicked=True))
    def _touch(_):
        state["touched"] = True
    for w in [mode, hours, model_repo, public, data_repo, state_repo, code_from, repo_url, branch, *stage_boxes.values()]:
        w.observe(_touch, names="value")
    display(form)
    if saved_from:
        box("info", f"Values loaded from {{saved_from}}")

    try:
        from jupyter_ui_poll import ui_events
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "jupyter-ui-poll"], capture_output=True)
        try:
            from jupyter_ui_poll import ui_events
        except ImportError:
            ui_events = None
    t0 = time.time()
    def _tick():
        left = AUTO_START_SECONDS - (time.time() - t0)
        if state["touched"]:
            countdown.value = "<b>Waiting for you.</b> Click <b>▶ Start</b> when the values are right."
            bar.layout.visibility = "hidden"
        else:
            countdown.value = f"Starts by itself with these values in <b>{{max(0, int(left))}} s</b> (click ▶ Start to begin now)."
            bar.value = min(AUTO_START_SECONDS, int(time.time() - t0))
        return state["clicked"] or (not state["touched"] and left <= 0)
    if ui_events is None:
        box("warn", "Interactive form not supported here", f"Starting in {{AUTO_START_SECONDS}} s with the shown values.")
        time.sleep(AUTO_START_SECONDS)
    else:
        with ui_events() as poll:
            while not _tick():
                poll(20)
                time.sleep(0.25)
    for w in [mode, hours, model_repo, public, data_repo, state_repo, code_from, repo_url, branch, start,
              *stage_boxes.values()]:
        w.disabled = True
    start.description, start.button_style = "Started", ""
    countdown.value, bar.layout.visibility = "", "hidden"
    return dict(
        mode=mode.value, session_hours=hours.value,
        stages=[k for k, b in stage_boxes.items() if b.value],
        data_repo=data_repo.value.strip(), state_repo=state_repo.value.strip(), model_repo=model_repo.value.strip(),
        model_public=public.value, code_from=code_from.value, repo_url=repo_url.value.strip(), branch=branch.value.strip() or "main",
    )

if IN_BATCH:
    V["stages"] = [k for k in V["stages"] if k != "demo"]
    box("info", "Background run: using the stored settings",
        f"from {{saved_from or 'the defaults (no ▶ Start was clicked in an interactive session yet)'}}: "
        f"mode <b>{{V['mode']}}</b>, stages {{', '.join(V['stages'])}}.")
else:
    V = run_settings_form()
    stored = _save(V)
    box("ok", "Settings saved", "Stored in your Hugging Face repo, so <b>Save & Run All</b> uses them too." if stored
        else "For this session only (no HF_TOKEN).")

if V["mode"] == "full" and not SECRETS.get("HF_TOKEN"):
    stop("The full project needs HF_TOKEN on Kaggle",
         "Kaggle deletes the disk after each session, so progress must be saved to Hugging Face. "
         "Attach an <b>HF_TOKEN</b> secret (Add-ons ▸ Secrets) and Run all again, or choose <b>Smoke test</b>.")

for k in REQUIRED:
    if k not in V["stages"]:
        V["stages"].append(k)
if "report" in V["stages"] and not ({{"scaling", "ablations"}} & set(V["stages"])):
    V["stages"].remove("report")

SETTINGS = dict(
    platform="kaggle", mode=V["mode"], storage="hub",
    persist_dir="/tmp/tinycode", work_dir="/tmp/tinycode_work",
    session_hours=float(V["session_hours"]), stages=V["stages"],
    data_repo=V["data_repo"], state_repo=V["state_repo"], model_repo=V["model_repo"], model_public=bool(V["model_public"]),
    cpu_threads=min(os.cpu_count() or 2, 4), interactive=not IN_BATCH, session_start=SESSION_START,
)
CODE = dict(code_from=V["code_from"], repo_url=V["repo_url"], branch=V["branch"])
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
box("info", "Files for download", f"<code>{OUT}</code> (results, ONNX model, best checkpoint): open the <b>Output</b> "
    "tab of this notebook, or the file browser on the right. Everything is also in your Hugging Face repos.")
'''


def kaggle_cells():
    cells = [
        ("md", KAGGLE_INTRO),
        ("md", "## 🔌 Connect\nChecks the GPU, internet and your secrets. If something is missing, a red box says exactly what to click."),
        ("code", KAGGLE_CONNECT),
        ("md", "## ⚙️ Settings\nA form appears below. Change what you need and click **▶ Start**. "
               "In a background run (Save & Run All) the stored values are used and no form is shown."),
        ("code", KAGGLE_SETTINGS),
        ("code", get_code_cell("kaggle")),
        ("md", "## Pipeline status\nWhat is already done (downloaded from your Hugging Face repos) and what this session will do."),
        ("code", PIPELINE_CELL.format(title="# 📋 Restore earlier progress and show the plan")),
    ]
    for key, md in STAGE_CELLS:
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
