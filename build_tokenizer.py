#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
从 config.py 指定的 Hugging Face 数据集构建 LaTeX Tokenizer。

所有配置均来自 config.py。
不使用 argparse，不读取命令行参数。
"""

from pathlib import Path

from datasets import load_dataset
from tqdm.auto import tqdm

from config import Config
from latex_tokenizer import (
    collect_latex_commands,
    train_tokenizer_from_iterator,
)


cfg = Config()


def main():
    print("=" * 72)
    print("Build LaTeX Tokenizer")
    print("=" * 72)

    print(f"[Dataset] {cfg.dataset_name}")
    print(f"[Split] {cfg.dataset_split}")
    print(f"[Formula column] {cfg.formula_column}")
    print(f"[Max samples] {cfg.max_samples}")
    print(f"[Vocab size target] {cfg.tokenizer_vocab_size}")
    print(f"[Min frequency] {cfg.tokenizer_min_frequency}")
    print(f"[Output] {cfg.tokenizer_path}")

    # --------------------------------------------------------
    # 1. 加载数据集
    # --------------------------------------------------------

    print("\n[1/4] Loading dataset...")

    ds = load_dataset(
        cfg.dataset_name,
        split=cfg.dataset_split,
    )

    if cfg.formula_column not in ds.column_names:
        raise KeyError(
            f"数据集不存在字段 {cfg.formula_column!r}；"
            f"实际字段：{ds.column_names}"
        )

    # 只保留公式列，避免读取/解码图片。
    ds = ds.select_columns([cfg.formula_column])

    if cfg.max_samples is not None:
        if cfg.max_samples <= 0:
            raise ValueError("cfg.max_samples 必须为正整数或 None")

        ds = ds.select(
            range(min(cfg.max_samples, len(ds)))
        )

    print(f"[Dataset] {len(ds)} formulas")

    # --------------------------------------------------------
    # 2. 公式迭代器
    # --------------------------------------------------------

    def formula_iterator(description):
        for row in tqdm(
            ds,
            total=len(ds),
            desc=description,
            unit="formula",
        ):
            formula = row[cfg.formula_column]

            if formula is None:
                continue

            if not isinstance(formula, str):
                formula = str(formula)

            if formula.strip():
                # 不清洗、不压缩空格、不改写 LaTeX。
                yield formula

    # --------------------------------------------------------
    # 3. 收集完整 LaTeX 命令
    # --------------------------------------------------------

    print("\n[2/4] Collecting LaTeX commands...")

    commands = collect_latex_commands(
        formula_iterator("Collecting commands")
    )

    print(f"[Commands] Found {len(commands)} unique commands")

    for command in commands[:30]:
        print(f"  {command}")

    if len(commands) > 30:
        print(f"  ... and {len(commands) - 30} more")

    # --------------------------------------------------------
    # 4. 训练 Tokenizer
    # --------------------------------------------------------

    print("\n[3/4] Training BPE tokenizer...")

    output_path = Path(cfg.tokenizer_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    train_tokenizer_from_iterator(
        formulas=formula_iterator("Training tokenizer"),
        output_file=output_path,
        vocab_size=cfg.tokenizer_vocab_size,
        min_frequency=cfg.tokenizer_min_frequency,
        commands=commands,
    )

    print("\n[4/4] Completed.")
    print(f"[Tokenizer] {output_path.resolve()}")


if __name__ == "__main__":
    main()
