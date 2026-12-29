import json
import os

import pytest

from src.config import DataConfig
from src.data import MinHasher, deduplicate_and_split, normalized_hash, repo_is_val
from src.eval import edit_similarity, extract_nextline_examples, levenshtein, pass_at_k
from src.sandbox import run_program


def _doc(i):
    body = "\n".join(f"    value_{i}_{j} = compute_{i}(arg_{j}, other_{i * j})" for j in range(40))
    return f"def function_{i}(x):\n{body}\n    return x\n"


def test_exact_and_near_dedup_and_repo_split(tmp_path):
    base = [_doc(i) for i in range(30)]
    records = [{"repo_name": f"repo{i % 10}", "path": f"f{i}.py", "content": d} for i, d in enumerate(base)]
    records.append({"repo_name": "dup", "path": "ws.py", "content": base[0].replace("    ", "\t")})  # whitespace-only diff
    records.append({"repo_name": "dup", "path": "near.py", "content": base[1] + "\n# trailing comment\n"})  # near dup
    cfg = DataConfig(near_dedup=True, num_workers=1, val_repo_fraction=0.3, target_bytes=10**9)
    stats = deduplicate_and_split(iter(records), cfg, str(tmp_path))
    assert stats["exact_dups"] == 1 and stats["near_dups"] == 1
    assert stats["kept_train"] + stats["kept_val"] == 30

    def repos(split):
        with open(os.path.join(tmp_path, f"{split}.jsonl")) as f:
            return {json.loads(l)["repo_name"] for l in f}

    assert repos("train").isdisjoint(repos("val"))  # no repository on both sides
    assert all(repo_is_val(r, 0.3) for r in repos("val"))


def test_minhash_similarity_estimate():
    mh = MinHasher(128, 16, 5, seed=0)
    a = mh.signature(_doc(1))
    near = mh.signature(_doc(1) + "\nprint('x')\n")
    far = mh.signature(_doc(2))
    assert (a == near).mean() > 0.8 and (a == far).mean() < 0.2
    assert normalized_hash("a = 1\n") == normalized_hash("a=1")


def test_metrics():
    assert levenshtein("kitten", "sitting") == 3
    assert edit_similarity("abc", "abc") == 1.0 and edit_similarity("", "abcd") == 0.0
    assert pass_at_k(1, 1, 1) == 1.0 and pass_at_k(1, 0, 1) == 0.0
    assert abs(pass_at_k(10, 3, 1) - 0.3) < 1e-9


def test_nextline_examples_are_consistent(tmp_path):
    src = "import os\n\n\ndef f(a, b):\n    \"\"\"Doc.\"\"\"\n    total = a + b\n    if total > 3:\n        total -= 1\n    return total\n"
    p = tmp_path / "val.jsonl"
    with open(p, "w") as f:
        f.write(json.dumps({"repo_name": "r", "path": "a.py", "content": src}) + "\n")
        f.write(json.dumps({"repo_name": "r", "path": "py2.py", "content": "print 'python 2'\n"}) + "\n")
    examples = extract_nextline_examples(str(p), n=50, seed=0)
    targets = {e["target"] for e in examples}
    assert targets == {"total = a + b", "total -= 1", "return total"}
    for e in examples:
        assert src.startswith(e["prompt"] + e["target"])


@pytest.mark.skipif(os.name != "posix", reason="POSIX sandbox")
def test_sandbox_pass_fail_timeout():
    assert run_program("assert 1 + 1 == 2\n")["status"] == "passed"
    r = run_program("assert 1 + 1 == 3, 'nope'\n")
    assert r["status"] == "failed" and "AssertionError" in r["detail"]
    assert run_program("while True:\n    pass\n", timeout=1.0)["status"] == "timeout"
    assert run_program("import os\nos.system('echo hi')\n")["status"] == "failed"  # guard
