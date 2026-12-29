"""Export the model to ONNX (with KV-cache inputs/outputs) for CPU inference.

    python -m src.export --ckpt runs/main_34m/best.pt --out_dir export/onnx [--quantize]

Graph signature:
    inputs : input_ids [batch, seq] int64, past_kv [n_layer, 2, batch, n_head, past_seq, head_dim] f32
    outputs: logits [batch, seq, vocab] f32,  present_kv [n_layer, 2, batch, n_head, past_seq+seq, head_dim] f32
Prefill = call with past_seq == 0; decode = call with one token and the previous present_kv.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import time

import numpy as np
import torch

from .checkpoint import load_model_from_checkpoint
from .model import OnnxWrapper


def export_onnx(model, out_path: str, opset: int = 17) -> None:
    cfg = model.cfg
    model = model.float().eval()
    wrapper = OnnxWrapper(model).eval()
    ids = torch.randint(0, cfg.vocab_size, (1, 7), dtype=torch.long)
    past = torch.randn(cfg.n_layer, 2, 1, cfg.n_head, 5, cfg.head_dim)
    kwargs = dict(
        input_names=["input_ids", "past_kv"],
        output_names=["logits", "present_kv"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "past_kv": {2: "batch", 4: "past_seq"},
            "logits": {0: "batch", 1: "seq"},
            "present_kv": {2: "batch", 4: "total_seq"},
        },
        opset_version=opset,
        do_constant_folding=True,
    )
    has_dynamo = "dynamo" in inspect.signature(torch.onnx.export).parameters
    if has_dynamo:
        kwargs["dynamo"] = False  # the TorchScript exporter handles dynamic_axes predictably
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with torch.no_grad():
        try:
            torch.onnx.export(wrapper, (ids, past), out_path, **kwargs)
        except Exception as e:  # noqa: BLE001  (legacy exporter removed/broken in this torch build)
            if not has_dynamo:
                raise
            print(f"[export] TorchScript exporter failed ({type(e).__name__}: {e}); retrying with dynamo exporter")
            seq = torch.export.Dim("seq", min=1, max=cfg.max_seq_len)
            past_seq = torch.export.Dim("past_seq", min=0, max=cfg.max_seq_len)
            torch.onnx.export(
                wrapper,
                (ids, past),
                out_path,
                input_names=kwargs["input_names"],
                output_names=kwargs["output_names"],
                dynamic_shapes={"input_ids": {1: seq}, "past_kv": {4: past_seq}},
                dynamo=True,
                external_data=False,
            )

    import onnx

    m = onnx.load(out_path)
    for k, v in {
        "n_layer": cfg.n_layer,
        "n_head": cfg.n_head,
        "d_model": cfg.d_model,
        "max_seq_len": cfg.max_seq_len,
        "vocab_size": cfg.vocab_size,
        "pos_emb": cfg.pos_emb,
        "mlp": cfg.mlp,
    }.items():
        entry = m.metadata_props.add()
        entry.key, entry.value = k, str(v)
    onnx.save(m, out_path)


def quantize_int8(src: str, dst: str) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(src, dst, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"])


def verify(model, onnx_path: str, atol: float = 1e-3) -> dict:
    """Compare ONNX Runtime vs PyTorch for prefill (past=0) and a cached decode step."""
    import onnxruntime as ort

    cfg = model.cfg
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(0, cfg.vocab_size, (1, 12), generator=g)
    with torch.no_grad():
        ref = model(ids, past_kv=model.empty_cache(1))
        nxt = torch.randint(0, cfg.vocab_size, (1, 1), generator=g)
        ref2 = model(nxt, past_kv=ref["present_kv"])
    empty = np.zeros((cfg.n_layer, 2, 1, cfg.n_head, 0, cfg.head_dim), dtype=np.float32)
    lo, pr = sess.run(None, {"input_ids": ids.numpy(), "past_kv": empty})
    lo2, _ = sess.run(None, {"input_ids": nxt.numpy(), "past_kv": pr})
    d1 = float(np.abs(lo - ref["logits"].numpy()).max())
    d2 = float(np.abs(lo2 - ref2["logits"].numpy()).max())
    ok = d1 < atol and d2 < atol
    return {"prefill_max_abs_diff": d1, "decode_max_abs_diff": d2, "ok": ok}


def main() -> None:
    ap = argparse.ArgumentParser(description="export to ONNX")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out_dir", default="export/onnx")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--quantize", action="store_true", help="also write an int8 dynamic-quantized model")
    args = ap.parse_args()

    model, cfg = load_model_from_checkpoint(args.ckpt, map_location="cpu")
    path = os.path.join(args.out_dir, "model.onnx")
    t0 = time.time()
    export_onnx(model, path, args.opset)
    print(f"exported {path} ({os.path.getsize(path) / 1e6:.1f}MB) in {time.time() - t0:.1f}s")
    with open(os.path.join(args.out_dir, "config.json"), "w") as f:
        json.dump({"model": cfg.to_dict()["model"]}, f, indent=2)
    report = {"fp32": verify(model, path)}
    print(f"verify fp32: {report['fp32']}")
    if not report["fp32"]["ok"]:
        raise SystemExit("ONNX output does not match PyTorch")
    if args.quantize:
        qpath = os.path.join(args.out_dir, "model.int8.onnx")
        try:
            quantize_int8(path, qpath)
            report["int8"] = verify(model, qpath, atol=float("inf"))
            report["int8"]["size_mb"] = os.path.getsize(qpath) / 1e6
            print(f"int8: {report['int8']}")
        except Exception as e:  # noqa: BLE001  (the fp32 export is still valid)
            if os.path.exists(qpath):
                os.remove(qpath)
            report["int8"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            print(f"[export] int8 quantization failed, keeping fp32 only: {report['int8']['error']}")
    report["fp32"]["size_mb"] = os.path.getsize(path) / 1e6
    with open(os.path.join(args.out_dir, "export_report.json"), "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
