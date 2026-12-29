import numpy as np
import pytest

from src.tokenizer import EOT, PAD

CASES = [
    "def add(a, b):\n    return a + b\n",
    "\tif x:\n\t\tpass  # tabs\n",
    "s = 'héllo wörld ✓ 你好 🚀'\n",
    "x  =  1   \n\n\n        y = 2",
    "line\r\nwindows\r\n",
    "",
    " ",
    "\n",
    "never_seen_identifier_ΩΩΩ = 0xDEADBEEF ** 2 // 3 % 7 @ m",
    f"print('a'){EOT}print('b')",
    "\x00\x01\x7f raw control bytes",
]


@pytest.mark.parametrize("text", CASES)
def test_round_trip(tokenizer, text):
    ids = tokenizer.encode(text)
    assert tokenizer.decode(ids) == text
    assert all(0 <= i < tokenizer.vocab_size for i in ids)


def test_special_tokens(tokenizer):
    assert tokenizer.eot_id == 0 and tokenizer.pad_id == 1
    assert tokenizer.encode(EOT) == [tokenizer.eot_id]
    assert tokenizer.encode(PAD) == [tokenizer.pad_id]
    assert tokenizer.decode([tokenizer.eot_id], skip_special_tokens=True) == ""


def test_batch_matches_single(tokenizer):
    texts = CASES[:5]
    assert tokenizer.encode_batch(texts) == [tokenizer.encode(t) for t in texts]


def test_pretokenize_to_uint16_memmap(tokenizer, tmp_path):
    import json

    from src.data import tokenize_jsonl_to_bin

    docs = ["def f():\n    return 1\n", "x = [i for i in range(10)]\n", "class A:\n    pass\n"]
    src = tmp_path / "train.jsonl"
    with open(src, "w") as f:
        for d in docs:
            f.write(json.dumps({"repo_name": "r", "path": "p", "content": d}) + "\n")
    n_tok, n_bytes = tokenize_jsonl_to_bin(str(src), str(tmp_path / "train.bin"), tokenizer, batch_docs=2)
    arr = np.memmap(tmp_path / "train.bin", dtype=np.uint16, mode="r")
    assert len(arr) == n_tok and n_bytes == sum(len(d.encode()) for d in docs)
    assert int((arr == tokenizer.eot_id).sum()) == len(docs)
    recovered = tokenizer.decode(arr.tolist()).split(EOT)[:-1]
    assert recovered == docs
