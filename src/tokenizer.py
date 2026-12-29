"""Byte-level BPE tokenizer for Python source (HF `tokenizers`).

No normalizer is used, so decode(encode(text)) == text for any Unicode string.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Iterable, Iterator, List

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

EOT = "<|endoftext|>"
PAD = "<|pad|>"
SPECIAL_TOKENS = [EOT, PAD]


def build_trainer(vocab_size: int, min_frequency: int = 2) -> trainers.BpeTrainer:
    return trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )


def new_tokenizer() -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    return tok


def train_tokenizer(texts: Iterable[str], vocab_size: int, out_path: str, min_frequency: int = 2) -> Tokenizer:
    tok = new_tokenizer()
    tok.train_from_iterator(texts, trainer=build_trainer(vocab_size, min_frequency))
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    tok.save(out_path)
    return tok


class CodeTokenizer:
    """Thin wrapper exposing the handful of operations the project needs."""

    def __init__(self, tok: Tokenizer):
        self.tok = tok
        self.eot_id = tok.token_to_id(EOT)
        self.pad_id = tok.token_to_id(PAD)
        if self.eot_id is None:
            raise ValueError("tokenizer is missing the <|endoftext|> special token")

    @classmethod
    def from_file(cls, path: str) -> "CodeTokenizer":
        return cls(Tokenizer.from_file(path))

    @property
    def vocab_size(self) -> int:
        return self.tok.get_vocab_size()

    def encode(self, text: str) -> List[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    def encode_batch(self, texts: List[str]) -> List[List[int]]:
        return [e.ids for e in self.tok.encode_batch(texts, add_special_tokens=False)]

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        return self.tok.decode(list(ids), skip_special_tokens=skip_special_tokens)


def _iter_jsonl_text(path: str, max_bytes: int) -> Iterator[str]:
    seen = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            text = json.loads(line)["content"]
            seen += len(text.encode("utf-8"))
            yield text
            if seen >= max_bytes:
                break


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the byte-level BPE tokenizer on train.jsonl")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--vocab_size", type=int, default=16384)
    ap.add_argument("--max_bytes", type=int, default=300_000_000)
    args = ap.parse_args()
    src = os.path.join(args.data_dir, "train.jsonl")
    out = os.path.join(args.data_dir, "tokenizer.json")
    tok = train_tokenizer(_iter_jsonl_text(src, args.max_bytes), args.vocab_size, out)
    print(f"saved {out} (vocab={tok.get_vocab_size()})")


if __name__ == "__main__":
    main()
