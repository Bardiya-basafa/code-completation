"""Small Gradio editor demo.

    TINYCODE_MODEL=export/onnx TINYCODE_TOKENIZER=data/tokenizer.json python -m service.gradio_app
    (add --share on Colab/Kaggle to get a public link)
"""

from __future__ import annotations

import argparse

import gradio as gr

from .engine import Engine

EXAMPLES = [
    "import numpy as np\n\n\ndef moving_average(values, window):\n    ",
    "class Stack:\n    def __init__(self):\n        self.items = []\n\n    def push(self, item):\n        ",
    "def read_json(path):\n    with open(path) as f:\n        ",
    "def is_prime(n):\n    if n < 2:\n        return False\n    for i in range(2, ",
]


def build(engine: Engine) -> gr.Blocks:
    def do_complete(code, mode, max_new_tokens, temperature, top_k, top_p):
        r = engine.complete(
            code or "",
            max_new_tokens=int(max_new_tokens),
            temperature=float(temperature),
            top_k=int(top_k),
            top_p=float(top_p),
            stop=mode,
        )
        info = (
            f"{r['tokens_generated']} tokens in {r['latency_ms']:.0f} ms "
            f"(first token {r['time_to_first_token_ms']:.0f} ms) | stop: {r['stop_reason']} | {r['backend']}"
        )
        return (code or "") + r["completion"], r["completion"], info

    with gr.Blocks(title="tinycode: local Python completion") as demo:
        gr.Markdown("# tinycode\nA tiny from-scratch transformer that completes Python on a laptop CPU. "
                    "Type code, then press **Complete** to continue from the end of the editor.")
        with gr.Row():
            with gr.Column(scale=3):
                code = gr.Code(value=EXAMPLES[0], language="python", label="Editor", lines=18)
                with gr.Row():
                    btn = gr.Button("Complete", variant="primary")
                    clear = gr.Button("Clear")
                info = gr.Markdown()
                last = gr.Code(label="Last completion", language="python", lines=4, interactive=False)
            with gr.Column(scale=1):
                mode = gr.Radio(["line", "block"], value="line", label="Stop at end of")
                max_new = gr.Slider(8, 256, value=48, step=8, label="Max new tokens")
                temp = gr.Slider(0.0, 1.5, value=0.0, step=0.05, label="Temperature (0 = greedy)")
                top_k = gr.Slider(0, 200, value=0, step=5, label="Top-k (0 = off)")
                top_p = gr.Slider(0.05, 1.0, value=0.95, step=0.05, label="Top-p")
        gr.Examples(EXAMPLES, inputs=code)
        btn.click(do_complete, [code, mode, max_new, temp, top_k, top_p], [code, last, info])
        clear.click(lambda: ("", "", ""), None, [code, last, info])
    return demo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    build(Engine(model=args.model, tokenizer=args.tokenizer)).launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
