import os

import pytest
import torch

from src.config import Config, ModelConfig
from src.model import GPT

ort = pytest.importorskip("onnxruntime")
pytest.importorskip("onnx")


@pytest.fixture(scope="module")
def exported(tmp_path_factory, tokenizer):
    from src.checkpoint import save_model_only
    from src.export import export_onnx

    tmp = tmp_path_factory.mktemp("export")
    torch.manual_seed(0)
    cfg = Config(model=ModelConfig(vocab_size=tokenizer.vocab_size, n_layer=2, n_head=2, d_model=32, max_seq_len=64))
    model = GPT(cfg.model).eval()
    ckpt = str(tmp / "model.pt")
    save_model_only(ckpt, model, cfg)
    onnx_path = str(tmp / "onnx" / "model.onnx")
    export_onnx(model, onnx_path)
    tokenizer.tok.save(str(tmp / "tokenizer.json"))
    return {"model": model, "ckpt": ckpt, "onnx": onnx_path, "tokenizer": str(tmp / "tokenizer.json"), "dir": str(tmp)}


def test_onnx_matches_pytorch_prefill_and_decode(exported):
    from src.export import verify

    report = verify(exported["model"], exported["onnx"])
    assert report["ok"], report


def test_onnx_and_torch_backends_generate_identically(exported, tokenizer):
    from src.generation import GenerationConfig, TorchBackend, generate
    from src.onnx_backend import OnnxBackend

    g = GenerationConfig(max_new_tokens=16, temperature=0.0, stop="none")
    prompt = "def add(a, b):\n    return "
    a = generate(TorchBackend(exported["model"]), tokenizer, prompt, g)
    b = generate(OnnxBackend(exported["onnx"]), tokenizer, prompt, g)
    assert a.token_ids == b.token_ids


def test_fastapi_complete_endpoint(exported):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from service import app as app_module
    from service.engine import Engine

    app_module._state["engine"] = Engine(model=exported["onnx"], tokenizer=exported["tokenizer"], backend="onnx")
    with TestClient(app_module.app) as client:
        assert client.get("/health").json()["status"] == "ok"
        r = client.post("/complete", json={"prompt": "def f(x):\n    return ", "max_new_tokens": 8, "stop": "line"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert isinstance(body["completion"], str) and "\n" not in body["completion"]
        assert body["backend"].startswith("onnx") and body["tokens_generated"] <= 8
        assert client.post("/complete", json={"prompt": "x", "max_new_tokens": 0}).status_code == 422
    app_module._state["engine"] = None
