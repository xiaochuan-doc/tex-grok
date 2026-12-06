#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LaTeX 公式 BPE tokenizer。

目标：
- 使用 Hugging Face tokenizers 的 ByteLevel + BPE；
- 保留公式原始字符，不做 normalize_latex / 数学等价改写；
- 提供 [PAD]、[BOS]、[EOS]；
- 支持 encode/decode、batch_encode/batch_decode；
- 训练后执行逐字符 round-trip 检查。

安装：
    uv add tokenizers
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Sequence, Union

PAD_TOKEN = "[PAD]"
BOS_TOKEN = "[BOS]"
EOS_TOKEN = "[EOS]"
SPECIAL_TOKENS = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN]


def _imports():
    try:
        from tokenizers import Tokenizer, decoders, pre_tokenizers
        from tokenizers.models import BPE
        from tokenizers.trainers import BpeTrainer
    except ImportError as exc:
        raise RuntimeError("请先安装依赖：uv add tokenizers") from exc
    return Tokenizer, decoders, pre_tokenizers, BPE, BpeTrainer


def _make_tokenizer():
    Tokenizer, decoders, pre_tokenizers, BPE, _ = _imports()
    tok = Tokenizer(BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False,
        use_regex=True,
    )
    tok.decoder = decoders.ByteLevel()
    return tok


def train_tokenizer_from_iterator(
    formulas: Iterable[str],
    output_file: Union[str, Path],
    vocab_size: int = 8192,
    min_frequency: int = 2,
) -> None:
    """从公式迭代器训练；迭代器可直接来自 HF Dataset，避免一次性载入内存。"""
    Tokenizer, decoders, pre_tokenizers, BPE, BpeTrainer = _imports()

    if vocab_size <= len(SPECIAL_TOKENS):
        raise ValueError(f"vocab_size 必须大于 {len(SPECIAL_TOKENS)}")
    if min_frequency < 1:
        raise ValueError("min_frequency 必须 >= 1")

    tok = _make_tokenizer()
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    def valid_texts():
        for text in formulas:
            if text is None:
                continue
            if not isinstance(text, str):
                text = str(text)
            if text.strip():
                # 不 strip、不压缩空白；保留原始公式字符。
                yield text

    tok.train_from_iterator(valid_texts(), trainer=trainer)

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(output_path), pretty=True)

    print(f"[OK] tokenizer 保存到：{output_path.resolve()}")
    print(f"[INFO] vocab_size={tok.get_vocab_size()}")
    print(
        "[INFO] special ids:",
        f"PAD={tok.token_to_id(PAD_TOKEN)}",
        f"BOS={tok.token_to_id(BOS_TOKEN)}",
        f"EOS={tok.token_to_id(EOS_TOKEN)}",
    )

    # 训练后用代表性公式检查逐字符还原。
    samples = [
        r"\frac{a+b}{c} + \pi n",
        r"\alpha+\beta+\gamma",
        r"\begin{aligned}x&=a+b\\y&=c+d\end{aligned}",
        r"\text{where } x \in \mathbb{R}",
        r"\sum_{i=1}^{n} i^2",
        r"\Pr(X=x\mid Y=y)",
        r"\begin{cases}x,&x>0\\-x,&x\leq0\end{cases}",
    ]
    print("\n[Round-trip]")
    failed = 0
    for sample in samples:
        decoded = tok.decode(tok.encode(sample).ids, skip_special_tokens=True)
        ok = decoded == sample
        print(f"[{'PASS' if ok else 'FAIL'}] {sample}")
        if not ok:
            print("       decoded:", repr(decoded))
            failed += 1
    if failed:
        raise RuntimeError(f"{failed} 条 round-trip 测试失败，不能开始训练 OCR 模型。")


class LatexTokenizer:
    """供 PyTorch Dataset / train.py 调用的轻量封装。"""

    def __init__(self, tokenizer_file: Union[str, Path]):
        Tokenizer, *_ = _imports()
        path = Path(tokenizer_file)
        if not path.is_file():
            raise FileNotFoundError(f"找不到 tokenizer 文件：{path}")
        self.tokenizer = Tokenizer.from_file(str(path))

        self.pad_token = PAD_TOKEN
        self.bos_token = BOS_TOKEN
        self.eos_token = EOS_TOKEN
        self.pad_token_id = self._required_id(PAD_TOKEN)
        self.bos_token_id = self._required_id(BOS_TOKEN)
        self.eos_token_id = self._required_id(EOS_TOKEN)

    def _required_id(self, token: str) -> int:
        value = self.tokenizer.token_to_id(token)
        if value is None:
            raise ValueError(f"tokenizer.json 缺少特殊 token：{token}")
        return value

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size()

    def encode(
        self,
        text: str,
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> List[int]:
        if not isinstance(text, str):
            raise TypeError(f"公式必须是 str，收到 {type(text).__name__}")
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        if add_bos:
            ids.insert(0, self.bos_token_id)
        if add_eos:
            ids.append(self.eos_token_id)
        return ids

    def batch_encode(
        self,
        texts: Sequence[str],
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> List[List[int]]:
        return [self.encode(x, add_bos=add_bos, add_eos=add_eos) for x in texts]

    def decode(
        self,
        ids: Sequence[int],
        skip_special_tokens: bool = True,
    ) -> str:
        return self.tokenizer.decode(
            [int(x) for x in ids],
            skip_special_tokens=skip_special_tokens,
        )

    def batch_decode(
        self,
        batch_ids: Sequence[Sequence[int]],
        skip_special_tokens: bool = True,
    ) -> List[str]:
        return [
            self.decode(ids, skip_special_tokens=skip_special_tokens)
            for ids in batch_ids
        ]

    def save(self, output_file: Union[str, Path]) -> None:
        path = Path(output_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.tokenizer.save(str(path), pretty=True)
