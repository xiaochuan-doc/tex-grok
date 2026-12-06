#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从 xiaochuan-dev/tex-formulas 训练 LaTeX BPE tokenizer。"""

import argparse
from pathlib import Path

from datasets import load_dataset
from tqdm.auto import tqdm

from latex_tokenizer import train_tokenizer_from_iterator

DATASET_ID = "xiaochuan-dev/tex-formulas"
DATASET_SPLIT = "train"
FORMULA_COLUMN = "latex_formula"
OUTPUT_PATH = Path("./tokenizer/tokenizer.json")
VOCAB_SIZE = 8192
MIN_FREQUENCY = 2


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=DATASET_ID)
    parser.add_argument("--split", default=DATASET_SPLIT)
    parser.add_argument("--column", default=FORMULA_COLUMN)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--vocab-size", type=int, default=VOCAB_SIZE)
    parser.add_argument("--min-frequency", type=int, default=MIN_FREQUENCY)
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    ds = load_dataset(args.dataset, split=args.split)
    if args.column not in ds.column_names:
        raise KeyError(f"字段 {args.column!r} 不存在，实际字段：{ds.column_names}")
    ds = ds.select_columns([args.column])
    if args.limit > 0:
        ds = ds.select(range(min(args.limit, len(ds))))

    print(f"Dataset: {args.dataset}/{args.split}")
    print(f"Rows: {len(ds)} | Column: {args.column}")
    print(f"Vocab: {args.vocab_size} | min_frequency: {args.min_frequency}")
    print(f"Output: {args.output}")

    def formulas():
        for row in tqdm(ds, total=len(ds), desc="Reading formulas", unit="formula"):
            value = row[args.column]
            if value is not None:
                value = value if isinstance(value, str) else str(value)
                if value.strip():
                    yield value

    train_tokenizer_from_iterator(
        formulas(),
        output_file=args.output,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
    )


if __name__ == "__main__":
    main()
