#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从 Hugging Face 数据集 xiaochuan-dev/tex-formulas 构建公式 tokenizer。

默认：
- Dataset: xiaochuan-dev/tex-formulas
- Split: train
- Formula column: latex_formula
- Vocab size: 8192
- Min frequency: 2
- Output: ./tokenizer/tokenizer.json

运行：
    uv add tokenizers datasets tqdm
    uv run python build_tokenizer.py

可覆盖配置：
    uv run python build_tokenizer.py --vocab-size 12000 --min-frequency 2
"""

from __future__ import annotations

import argparse
from pathlib import Path

from latex_tokenizer import train_tokenizer_from_iterator


DATASET_ID = "xiaochuan-dev/tex-formulas"
DATASET_CONFIG = None
DATASET_SPLIT = "train"
FORMULA_COLUMN = "latex_formula"

TOKENIZER_DIR = Path("./tokenizer")
TOKENIZER_PATH = TOKENIZER_DIR / "tokenizer.json"

VOCAB_SIZE = 8192
MIN_FREQUENCY = 2


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=DATASET_ID)
    parser.add_argument("--config", default=DATASET_CONFIG)
    parser.add_argument("--split", default=DATASET_SPLIT)
    parser.add_argument("--column", default=FORMULA_COLUMN)
    parser.add_argument("--output", type=Path, default=TOKENIZER_PATH)
    parser.add_argument("--vocab-size", type=int, default=VOCAB_SIZE)
    parser.add_argument("--min-frequency", type=int, default=MIN_FREQUENCY)
    parser.add_argument("--limit", type=int, default=0,
                        help="仅用于小规模测试；0 表示使用完整训练集")
    return parser.parse_args()


def main():
    try:
        from datasets import load_dataset
        from tqdm.auto import tqdm
    except ImportError as exc:
        raise RuntimeError("缺少依赖，请执行：uv add datasets tqdm") from exc

    args = parse_args()

    print("[Dataset] loading metadata / formula column ...")
    if args.config:
        ds = load_dataset(args.dataset, args.config, split=args.split)
    else:
        ds = load_dataset(args.dataset, split=args.split)

    if args.column not in ds.column_names:
        raise KeyError(
            f"数据集不存在字段 {args.column!r}；"
            f"实际字段：{ds.column_names}"
        )

    # 只保留标签列，避免迭代时解码/加载图片。
    ds = ds.select_columns([args.column])
    if args.limit > 0:
        ds = ds.select(range(min(args.limit, len(ds))))

    print(f"[Dataset] repo={args.dataset}")
    print(f"[Dataset] split={args.split}")
    print(f"[Dataset] column={args.column}")
    print(f"[Dataset] rows={len(ds)}")
    print(f"[Tokenizer] vocab_size={args.vocab_size}")
    print(f"[Tokenizer] min_frequency={args.min_frequency}")
    print(f"[Output] {args.output}")

    def formula_iterator():
        for row in tqdm(ds, total=len(ds), desc="Reading formulas", unit="formula"):
            value = row.get(args.column)
            if value is None:
                continue
            if not isinstance(value, str):
                value = str(value)
            if value.strip():
                # 不做 strip / 正则替换 / 命令归一化，避免改变 OCR 标签。
                yield value

    train_tokenizer_from_iterator(
        formulas=formula_iterator(),
        output_file=args.output,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
    )


if __name__ == "__main__":
    main()
