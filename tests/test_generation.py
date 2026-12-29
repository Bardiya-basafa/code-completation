import numpy as np

from src.generation import StopRule, sample_token, top_k_top_p_filter


def cut(prompt, completion, mode, **kw):
    c = StopRule(prompt, mode, **kw).find_cut(completion)
    return completion if c is None else completion[:c]


def test_line_stop_mid_line():
    assert cut("x = foo(", "a, b)\ny = 2\n", "line") == "a, b)"
    assert StopRule("x = foo(", "line").find_cut("a, b") is None


def test_line_stop_on_fresh_line_skips_leading_whitespace():
    assert cut("def f():\n", "    return 1\nprint(2)", "line") == "    return 1"
    assert cut("def f():\n    ", "return 1\n", "line") == "return 1"


def test_block_stop_on_dedent_after_def():
    prompt = "def f(x):"
    completion = "\n    y = x + 1\n    return y\n\ndef g():\n    pass"
    assert cut(prompt, completion, "block") == "\n    y = x + 1\n    return y\n"


def test_block_stop_inside_indented_body():
    prompt = "class A:\n    def f(self):\n        x = 1\n        "
    completion = "y = 2\n        return x + y\n\n    def g(self):\n        pass"
    assert cut(prompt, completion, "block") == "y = 2\n        return x + y\n"


def test_block_humaneval_style_prompt():
    prompt = 'def f(x):\n    """Doc."""\n'
    completion = "    return x * 2\n\n\ndef other():\n"
    assert cut(prompt, completion, "block") == "    return x * 2\n\n"


def test_block_max_lines_and_stop_strings():
    prompt = "def f():\n"
    completion = "".join(f"    a{i} = {i}\n" for i in range(10))
    out = cut(prompt, completion, "block", max_lines=3)
    assert out == "    a0 = 0\n    a1 = 1\n    a2 = 2"
    assert cut("x = 1\n", "y = 2\nprint(y)\n", "none", stop_strings=["\nprint("]) == "y = 2"


def test_top_k_filter():
    logits = np.array([0.1, 3.0, 2.0, -1.0, 5.0])
    out = top_k_top_p_filter(logits, top_k=2)
    assert np.isfinite(out).sum() == 2 and set(np.flatnonzero(np.isfinite(out))) == {1, 4}


def test_top_p_filter_keeps_smallest_sufficient_nucleus():
    probs = np.array([0.5, 0.3, 0.15, 0.05])
    logits = np.log(probs)
    assert set(np.flatnonzero(np.isfinite(top_k_top_p_filter(logits, top_p=0.7)))) == {0, 1}
    assert set(np.flatnonzero(np.isfinite(top_k_top_p_filter(logits, top_p=0.4)))) == {0}
    assert np.isfinite(top_k_top_p_filter(logits, top_p=1.0)).all()


def test_sampling_greedy_and_distribution():
    rng = np.random.default_rng(0)
    logits = np.log(np.array([0.7, 0.2, 0.1]))
    assert sample_token(logits, 0.0, 0, 1.0, rng) == 0
    draws = np.bincount([sample_token(logits, 1.0, 0, 1.0, rng) for _ in range(4000)], minlength=3) / 4000
    assert np.abs(draws - np.array([0.7, 0.2, 0.1])).max() < 0.03
    assert {sample_token(logits, 1.0, 2, 1.0, rng) for _ in range(200)} == {0, 1}
