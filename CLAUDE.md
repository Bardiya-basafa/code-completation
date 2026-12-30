# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

`tinycode`: a ~34M-parameter decoder-only transformer for Python line/block completion, written from
scratch in plain PyTorch, trained on a free T4 (Colab/Kaggle), and served on a laptop CPU via ONNX
Runtime. Pipeline: data → tokenizer → training → experiments → eval → ONNX export → FastAPI/Gradio
service. README.md has the full design, data pipeline and results tables (`TBD` values are filled from
`results/*.json` after runs).

**Execution environment:** the user runs everything (training, tests, notebooks) on Colab/Kaggle.
Do not install packages or run the pipeline locally; write code and let the user run it.

## Commands

All entry points are modules run from the repo root (`python -m src.<module>`):

```bash
pytest                                   # CPU-only suite (pytest.ini: testpaths=tests, -q)
pytest tests/test_model.py::test_name    # single test

python -m src.data all --config configs/data.yaml
python -m src.train --config configs/main_34m.yaml          # re-running the same command resumes
python -m src.train --config configs/tiny_debug.yaml        # CPU smoke run (2-layer, 40 steps)
python -m src.experiments run configs/sweeps/scaling.yaml   # or sweeps/ablations.yaml
python -m src.experiments report --runs_dir runs --out_dir results
python -m src.eval {ppl|nextline|humaneval|all} --ckpt runs/main_34m/best.pt --data_dir data
python -m src.export --ckpt runs/main_34m/best.pt --out_dir export/onnx --quantize
python -m src.bench --ckpt ... --onnx_dir export/onnx
python -m src.hub push-model ...
uvicorn service.app:app --port 8000     # TINYCODE_MODEL=<.pt | .onnx | folder | hf://owner/repo>
python -m service.gradio_app
python scripts/build_notebooks.py        # regenerate notebooks/*.ipynb
```

Any config field can be overridden with `--set section.key=value ...` (e.g. `--set train.lr=6e-4`).

## Architecture notes

- **Config (`src/config.py`)**: typed dataclasses (`ModelConfig`, `DataConfig`, `TrainConfig`, …)
  loaded from YAML. Configs use `inherit:` (path relative to the file, may be a list) and are
  deep-merged; everything ultimately inherits `configs/base.yaml`. Ablation configs inherit a scaling
  config and change one field. Sweep files (`configs/sweeps/*.yaml`) list run configs + shared
  overrides; finished runs are skipped. `d_ff: 0` means auto (8/3·d SwiGLU, 4·d GELU) so MLP
  variants stay parameter-matched.
- **Exact resume is a hard invariant.** Checkpoints (`src/checkpoint.py`, written atomically) hold
  model/optimizer/GradScaler/scheduler, all RNG states, and the sampler position `(epoch, offset)`;
  `EpochSampler` derives each epoch's permutation from `(seed, epoch)`. `tests/test_resume.py` asserts
  bit-identical state between interrupted+resumed and uninterrupted runs — any change to training
  loop, data loading, or RNG use must keep it passing. `tests/conftest.py` sets
  `torch.set_num_threads(1)` for determinism. SIGTERM / `max_runtime_hours` trigger a clean
  checkpoint; checkpoints may also be mirrored to a private HF Hub repo (`train.hub_ckpt_repo: auto`).
- **One KV-cache format everywhere**: a single tensor `[layer, 2, batch, head, past, head_dim]`
  shared by `GPT` (PyTorch) and the exported ONNX graph (`OnnxWrapper` in `src/model.py`). Changing
  it means updating `model.py`, `export.py`, `onnx_backend.py` together; tests check KV-cache vs
  no-cache equality for all pos-emb/MLP variants and ONNX-vs-PyTorch parity.
- **Backend interface**: `TorchBackend` (`src/generation.py`) and `OnnxBackend` (`src/onnx_backend.py`)
  both expose `start(ids) -> logits` and `step(token_id) -> logits` returning numpy. `generate()`,
  `StopRule` (line/block/none stop modes, stop strings) and sampling are backend-agnostic numpy code.
  `src/inference.load_backend` resolves `.pt` / `.onnx` / folder / `hf://` into a (backend, tokenizer)
  pair; fp32 ONNX is default, `TINYCODE_INT8=1` selects the int8 model.
- **Service** (`service/`): `engine.Engine` wraps a backend behind a lock (one request at a time);
  `app.py` (FastAPI `/complete`, `/health`) and `gradio_app.py` share it. With an ONNX model the service
  must not import torch — `src/generation.py`, `src/inference.py` and `service/` import torch lazily
  inside functions only; keep it that way (`service/requirements.txt` and `Dockerfile` are torch-free).
- **Data (`src/data.py`)**: streams codeparrot-clean, filters, exact + MinHash-LSH near dedup, then
  train/val split **by repository hash** after global dedup. Outputs `train.bin`/`val.bin` (uint16
  memmap), `meta.json`, `tokenizer.json`, val jsonl (used by next-line eval).
- **Eval**: HumanEval executes generated code via `src/sandbox.py` (subprocess, rlimits, timeout) —
  best-effort only, intended for disposable Colab/Kaggle runtimes.
- **Notebooks are generated**: edit cell sources in `scripts/build_notebooks.py`, then regenerate;
  don't hand-edit `notebooks/*.ipynb`. There are exactly two (`tinycode_colab.ipynb`, `tinycode_kaggle.ipynb`),
  each running the whole project with one "Run all". The cells only collect settings (Colab `#@param` forms /
  Kaggle: plain variables, fully non-interactive so Save & Run All works unattended), connect secrets/storage and fetch the code; the stage logic (order, dependencies,
  "already done" detection, session time budget, Hub/Drive persistence, smoke mode) lives in `src/pipeline.py`
  (no torch import; tested by `tests/test_pipeline.py`). New stages go in `pipeline.STAGES` + a `_stage_<key>`
  method + an entry in `STAGE_CELLS` in the builder.
