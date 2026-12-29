import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

torch.set_num_threads(1)  # bit-exact, order-stable CPU math for the determinism tests

SAMPLE_CODE = [
    "def add(a, b):\n    return a + b\n",
    "class Stack:\n    def __init__(self):\n        self.items = []\n\n    def push(self, x):\n        self.items.append(x)\n",
    "import os\n\nfor name in os.listdir('.'):\n    if name.endswith('.py'):\n        print(name)\n",
    "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
    "# -*- coding: utf-8 -*-\ns = 'héllo wörld ✓ 你好'\nx = {'k': [1, 2, 3]}\n\tprint(s)\n",
] * 20


@pytest.fixture(scope="session")
def tokenizer(tmp_path_factory):
    from src.tokenizer import CodeTokenizer, train_tokenizer

    path = str(tmp_path_factory.mktemp("tok") / "tokenizer.json")
    train_tokenizer(SAMPLE_CODE, vocab_size=400, out_path=path, min_frequency=1)
    return CodeTokenizer.from_file(path)


@pytest.fixture()
def tiny_data_dir(tmp_path):
    """Synthetic token stream with learnable structure, laid out like a real data_dir."""
    import json

    vocab = 97
    for split, n in (("train", 20_000), ("val", 4_000)):
        toks = (np.arange(n) % 7) * 5  # period-7 cycle over 7 of the 97 ids: trivially learnable
        toks.astype(np.uint16).tofile(tmp_path / f"{split}.bin")
    with open(tmp_path / "meta.json", "w") as f:
        json.dump({"vocab_size": vocab, "dtype": "uint16", "val_bytes_per_token": 3.0}, f)
    return str(tmp_path)
