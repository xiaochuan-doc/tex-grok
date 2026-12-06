#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LaTeX 公式 BPE tokenizer。

兼容项目原有 dataset.py / model.py 接口：
- LatexTokenizer.load(path)
- len(tokenizer)
- tokenizer.vocab_size
- encode(text, max_length=..., padding=True, truncation=True)
- encode(text, add_bos=True, add_eos=True)
- decode(ids)

使用 ByteLevel + BPE，避免未知字符；不执行 LaTeX 语义改写。
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Union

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
        raise RuntimeError("请安装依赖：uv add tokenizers") from exc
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
    _, _, pre_tokenizers, _, BpeTrainer = _imports()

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
                # 只检查是否为空，不改写原公式内容。
                yield text

    tok.train_from_iterator(valid_texts(), trainer=trainer)

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(output_path), pretty=True)

    print(f"[OK] tokenizer saved: {output_path.resolve()}")
    print(f"[INFO] vocab_size={tok.get_vocab_size()}")
    print(
        f"[INFO] PAD={tok.token_to_id(PAD_TOKEN)} "
        f"BOS={tok.token_to_id(BOS_TOKEN)} "
        f"EOS={tok.token_to_id(EOS_TOKEN)}"
    )

    samples = [
        r"\frac{a+b}{c} + \pi n",
        r"\alpha+\beta+\gamma",
        r"\begin{aligned}x&=a+b\\y&=c+d\end{aligned}",
        r"\text{where } x \in \mathbb{R}",
        r"\sum_{i=1}^{n} i^2",
        r"\Pr(X=x\mid Y=y)",
        r"\begin{cases}x,&x>0\\-x,&x\leq0\end{cases}",
    ]
    failed = []
    for sample in samples:
        decoded = tok.decode(tok.encode(sample).ids, skip_special_tokens=True)
        if decoded != sample:
            failed.append((sample, decoded))

    if failed:
        for source, decoded in failed:
            print("[FAIL]", repr(source), "=>", repr(decoded))
        raise RuntimeError(
            f"{len(failed)} 条 round-trip 测试失败，停止使用该 tokenizer。"
        )
    print(f"[PASS] {len(samples)} 条 round-trip 测试全部通过")


class LatexTokenizer:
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

    @classmethod
    def load(cls, tokenizer_file: Union[str, Path]) -> "LatexTokenizer":
        """兼容仓库原 dataset.py 中的 LatexTokenizer.load(path)。"""
        return cls(tokenizer_file)

    def _required_id(self, token: str) -> int:
        value = self.tokenizer.token_to_id(token)
        if value is None:
            raise ValueError(f"tokenizer.json 缺少特殊 token：{token}")
        return value

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size()

    def __len__(self) -> int:
        # 兼容 model.py 中 len(get_tokenizer()) 的调用。
        return self.vocab_size

    def encode(
        self,
        text: str,
        add_bos: bool = True,
        add_eos: bool = True,
        max_length: Optional[int] = None,
        padding: Union[bool, str] = False,
        truncation: bool = False,
    ) -> List[int]:
        if not isinstance(text, str):
            raise TypeError(f"公式必须是 str，收到 {type(text).__name__}")

        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        if add_bos:
            ids.insert(0, self.bos_token_id)
        if add_eos:
            ids.append(self.eos_token_id)

        if max_length is not None:
            if max_length <= 0:
                raise ValueError("max_length 必须大于 0")
            if len(ids) > max_length:
                if not truncation:
                    raise ValueError(
                        f"序列长度 {len(ids)} 超过 max_length={max_length}，"
                        "请启用 truncation 或增大 Config.max_seq_len"
                    )
                ids = ids[:max_length]
                # 截断后确保序列以 EOS 结束。
                if add_eos:
                    ids[-1] = self.eos_token_id

            should_pad = padding is True or padding == "max_length"
            if should_pad and len(ids) < max_length:
                ids.extend([self.pad_token_id] * (max_length - len(ids)))

        return ids

    def batch_encode(
        self,
        texts: Sequence[str],
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> List[List[int]]:
        return [
            self.encode(x, add_bos=add_bos, add_eos=add_eos)
            for x in texts
        ]

    def decode(
        self,
        ids: Sequence[int],
        skip_special_tokens: bool = True,
    ) -> str:
        values = [int(x) for x in ids]
        return self.tokenizer.decode(
            values,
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
