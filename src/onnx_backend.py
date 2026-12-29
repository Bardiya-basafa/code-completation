"""ONNX Runtime CPU backend (numpy + onnxruntime only; no torch needed at serve time)."""

from __future__ import annotations

import json
import os
from typing import List, Optional

import numpy as np


class OnnxBackend:
    def __init__(self, onnx_path: str, num_threads: int = 0, config_path: Optional[str] = None):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if num_threads > 0:
            so.intra_op_num_threads = num_threads
        self.sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
        meta = dict(self.sess.get_modelmeta().custom_metadata_map)
        if not meta and config_path is None:
            config_path = os.path.join(os.path.dirname(onnx_path), "config.json")
        if config_path and os.path.exists(config_path):
            with open(config_path) as f:
                meta = {k: str(v) for k, v in json.load(f)["model"].items()}
        self.n_layer = int(meta["n_layer"])
        self.n_head = int(meta["n_head"])
        self.head_dim = int(meta["d_model"]) // self.n_head
        self.max_len = int(meta["max_seq_len"])
        self.past: Optional[np.ndarray] = None

    def _run(self, ids: List[int], past: np.ndarray):
        logits, present = self.sess.run(
            ["logits", "present_kv"],
            {"input_ids": np.asarray([ids], dtype=np.int64), "past_kv": past},
        )
        return logits[0, -1].astype(np.float32), present

    def start(self, ids: List[int]) -> np.ndarray:
        empty = np.zeros((self.n_layer, 2, 1, self.n_head, 0, self.head_dim), dtype=np.float32)
        logits, self.past = self._run(list(ids), empty)
        return logits

    def step(self, token_id: int) -> np.ndarray:
        logits, self.past = self._run([token_id], self.past)
        return logits
