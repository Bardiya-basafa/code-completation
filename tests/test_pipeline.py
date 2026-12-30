"""Planning logic of the notebook pipeline (src/pipeline.py): no subprocesses, no network."""

import json
import os
import time

from src import pipeline as pl

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make(tmp_path, monkeypatch, **kw):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    s = pl.Settings(persist_dir=str(tmp_path / "persist"), work_dir=str(tmp_path / "work"), **kw)
    return pl.Pipeline(s, repo_dir=ROOT)


def touch(path, text="{}"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def test_stage_order_and_dependencies(tmp_path, monkeypatch):
    p = make(tmp_path, monkeypatch)
    assert pl.STAGE_ORDER[:3] == ["tests", "data", "train_main"]
    assert p.blocked("train_main") == "needs the dataset (data stage)"
    for f in pl.DATA_NEEDED:
        touch(os.path.join(p.data, f))
    assert p.is_done("data") and p.blocked("train_main") is None
    assert "main training" in p.blocked("eval")
    touch(os.path.join(p.runs, "main_34m", "final_metrics.json"))
    touch(os.path.join(p.runs, "main_34m", "best.pt"))
    assert p.is_done("train_main") and p.blocked("eval") is None
    assert "ONNX" in p.blocked("bench")
    touch(os.path.join(p.onnx, "export_report.json"))
    touch(os.path.join(p.export, "tokenizer.json"))
    assert p.blocked("bench") is None
    assert "HF_TOKEN" in p.blocked("push_model")


def test_sweeps_resolve_run_names(tmp_path, monkeypatch):
    p = make(tmp_path, monkeypatch)
    assert [n for n, _, _ in p.sweep_runs("scaling")] == ["scale_s", "scale_m", "scale_l"]
    assert [n for n, _, _ in p.sweep_runs("ablations")] == ["scale_m", "abl_learned_pos", "abl_gelu"]
    assert not p.is_done("ablations")
    for n in ("scale_m", "abl_learned_pos", "abl_gelu"):
        touch(os.path.join(p.runs, n, "final_metrics.json"))
    assert p.is_done("ablations") and not p.is_done("scaling")


def test_train_command_and_smoke_isolation(tmp_path, monkeypatch):
    full = make(tmp_path, monkeypatch)
    cmd = full.train_cmd("configs/main_34m.yaml", 2.5)
    assert cmd[1:5] == ["-m", "src.train", "--config", "configs/main_34m.yaml"]
    assert f"train.out_dir={full.runs}" in cmd and "train.max_runtime_hours=2.500" in cmd
    assert not any(c.startswith("train.hub_ckpt_repo") for c in cmd)  # drive storage

    smoke = make(tmp_path, monkeypatch, mode="smoke", storage="hub")
    assert smoke.root != full.root and smoke.data != full.data
    assert smoke.state_repo.endswith("-smoke") and smoke.model_repo.endswith("-smoke")
    monkeypatch.setenv("HF_TOKEN", "x")
    cmd = smoke.train_cmd("configs/main_34m.yaml", 1.0)
    assert "train.token_budget=1000000" in cmd
    assert f"train.hub_ckpt_repo={smoke.state_repo}" in cmd


def test_time_budget_pauses_training(tmp_path, monkeypatch):
    p = make(tmp_path, monkeypatch, session_hours=1.0, session_start=time.time() - 0.9 * 3600)
    for f in pl.DATA_NEEDED:
        touch(os.path.join(p.data, f))
    calls = []
    monkeypatch.setattr(p, "py", lambda *a: calls.append(a))
    assert p._train("main_34m", "configs/main_34m.yaml") is False  # 0.1 h left < reserve + minimum
    assert calls == []
    p.run("train_main")
    assert p.paused and p.status["train_main"][0] == "warn"
    assert p.blocked("scaling") == "this session's time budget is used up"


def test_finished_stage_is_skipped(tmp_path, monkeypatch):
    p = make(tmp_path, monkeypatch)
    touch(os.path.join(p.results, "eval_main.json"), json.dumps({"val_loss": 1.0}))
    monkeypatch.setattr(p, "py", lambda *a: (_ for _ in ()).throw(AssertionError("must not run")))
    p.run("eval")
    assert p.status["eval"] == ("ok", "already done")
    p.s.stages = [k for k in p.s.stages if k != "bench"]
    p.run("bench")
    assert p.status["bench"][0] == "off"


def _fail(*a):
    raise pl.StageError("boom")


def test_unattended_failure_is_recorded_not_raised(tmp_path, monkeypatch):
    p = make(tmp_path, monkeypatch, stop_on_error=False)
    for f in pl.DATA_NEEDED:
        touch(os.path.join(p.data, f))
    touch(os.path.join(p.runs, "main_34m", "final_metrics.json"))
    touch(os.path.join(p.runs, "main_34m", "best.pt"))
    monkeypatch.setattr(p, "py", _fail)
    p.run("eval")  # must not raise
    assert p.status["eval"] == ("err", "failed")
    monkeypatch.setattr(p, "py", lambda *a: (_ for _ in ()).throw(KeyError("not a StageError")))
    p.run("export")
    assert p.status["export"] == ("err", "failed")


def test_interactive_failure_raises(tmp_path, monkeypatch):
    p = make(tmp_path, monkeypatch)
    monkeypatch.setattr(p, "py", _fail)
    try:
        p.run("tests")
    except pl.StageError:
        pass
    else:
        raise AssertionError("stop_on_error=True must re-raise")


def test_failed_unit_tests_block_everything(tmp_path, monkeypatch):
    p = make(tmp_path, monkeypatch, stop_on_error=False)
    for f in pl.DATA_NEEDED:
        touch(os.path.join(p.data, f))
    monkeypatch.setattr(p, "py", _fail)
    p.run("tests")
    assert p.status["tests"][0] == "err"
    assert "unit tests failed" in p.blocked("train_main")
    p.run("train_main")
    assert p.status["train_main"][0] == "warn"
