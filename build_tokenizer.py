
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
构建 LaTeX 公式 BPE Tokenizer。

所有配置统一从 config.py 读取。
不使用 argparse，不接收命令行参数。
"""

from pathlib import Path

from datasets import load_dataset
from tqdm.auto import tqdm

from config import Config
from latex_tokenizer import train_tokenizer_from_iterator


# ============================================================
# 配置
# ============================================================

cfg = Config()

DATASET_SPLIT = "train"
FORMULA_COLUMN = "latex_formula"


# ============================================================
# 主函数
# ============================================================

def main():

    print("=" * 60)
    print("Building LaTeX Tokenizer")
    print("=" * 60)

    # --------------------------------------------------------
    # 1. 读取配置
    # --------------------------------------------------------

    dataset_name = cfg.dataset_name
    max_samples = cfg.max_samples

    output_path = Path(cfg.tokenizer_path)
    vocab_size = cfg.tokenizer_vocab_size
    min_frequency = cfg.tokenizer_min_frequency

    print(f"[Dataset]       {dataset_name}")
    print(f"[Split]         {DATASET_SPLIT}")
    print(f"[Formula column] {FORMULA_COLUMN}")
    print(f"[Max samples]   {max_samples}")
    print(f"[Vocab size]    {vocab_size}")
    print(f"[Min frequency] {min_frequency}")
    print(f"[Output]        {output_path}")

    # --------------------------------------------------------
    # 2. 加载数据集
    # --------------------------------------------------------

    print("\n[1/3] Loading dataset...")

    ds = load_dataset(
        dataset_name,
        split=DATASET_SPLIT,
    )

    if FORMULA_COLUMN not in ds.column_names:
        raise KeyError(
            f"数据集中不存在字段 {FORMULA_COLUMN!r}，"
            f"实际字段：{ds.column_names}"
        )

    # 只保留公式字段，避免加载图片数据。
    ds = ds.select_columns([FORMULA_COLUMN])

    # 根据 config.py 中的 max_samples 限制样本数量。
    if max_samples is not None:
        if max_samples <= 0:
            raise ValueError("cfg.max_samples 必须为正整数或 None")

        ds = ds.select(
            range(min(max_samples, len(ds)))
        )

    print(f"[Dataset] Loaded {len(ds)} formulas")

    # --------------------------------------------------------
    # 3. 构造公式迭代器
    # --------------------------------------------------------

    def formula_iterator():

        for item in tqdm(
            ds,
            total=len(ds),
            desc="Reading formulas",
            unit="formula",
        ):

            formula = item[FORMULA_COLUMN]

            if formula is None:
                continue

            if not isinstance(formula, str):
                formula = str(formula)

            if not formula.strip():
                continue

            # 保留原始公式，不进行正则替换、
            # 空白压缩或 LaTeX 命令归一化。
            yield formula

    # --------------------------------------------------------
    # 4. 训练 Tokenizer
    # --------------------------------------------------------

    print("\n[2/3] Training tokenizer...")

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    train_tokenizer_from_iterator(
        formulas=formula_iterator(),
        output_file=output_path,
        vocab_size=vocab_size,
        min_frequency=min_frequency,
    )

    # --------------------------------------------------------
    # 5. 完成
    # --------------------------------------------------------

    print("\n[3/3] Finished.")

    print(f"[Tokenizer] {output_path.resolve()}")
    print("[Done] Tokenizer training completed.")


if __name__ == "__main__":
    main()
