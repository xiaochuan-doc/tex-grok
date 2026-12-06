#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LaTeX 公式 BPE Tokenizer。

关键设计：
1. 继续使用 ByteLevel + BPE，保留任意公式字符的无损编码能力。
2. 从训练语料中提取完整 LaTeX 控制序列：
       \\frac, \\alpha, \\begin, \\, , \\\\ 等。
3. 将提取到的控制序列注册为 AddedToken，保证它们编码时是一个完整 Token，
   不会再被 ByteLevel 的默认正则拆成反斜杠和命令名称。
4. 不做 LaTeX normalize，不改写、不压缩公式原文。
5. 提供 dataset.py 所需的 load()、__len__() 以及 max_length/padding/truncation 参数。

安装：
    uv add tokenizers
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, List, Sequence, Union

PAD_TOKEN = "[PAD]"
BOS_TOKEN = "[BOS]"
EOS_TOKEN = "[EOS]"
SPECIAL_TOKENS = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN]

# LaTeX 控制序列：
#   \frac       控制词（反斜杠 + 一个或多个英文字母）
#   \, \% \{ \\ 控制符（反斜杠 + 一个字符）
LATEX_COMMAND_PATTERN = re.compile(r"\\[A-Za-z]+|\\.")


def _imports():
    try:
        from tokenizers import AddedToken, Regex, Tokenizer, decoders, pre_tokenizers
        from tokenizers.models import BPE
        from tokenizers.trainers import BpeTrainer
    except ImportError as exc:
        raise RuntimeError("请先安装依赖：uv add tokenizers") from exc

    return (
        AddedToken,
        Regex,
        Tokenizer,
        decoders,
        pre_tokenizers,
        BPE,
        BpeTrainer,
    )


def extract_latex_commands(text: str) -> List[str]:
    """提取一条公式中的完整 LaTeX 控制序列，去重并保留首次出现顺序。"""
    if not isinstance(text, str):
        text = str(text)

    result = []
    seen = set()

    for match in LATEX_COMMAND_PATTERN.finditer(text):
        command = match.group(0)
        if command not in seen:
            seen.add(command)
            result.append(command)

    return result


def collect_latex_commands(formulas: Iterable[str]) -> List[str]:
    """
    从完整训练语料中收集所有出现过的 LaTeX 控制序列。
    build_tokenizer.py 会先扫描一次数据集，再将结果交给训练函数。
    """
    commands = set()

    for formula in formulas:
        if formula is None:
            continue
        if not isinstance(formula, str):
            formula = str(formula)
        if not formula.strip():
            continue

        commands.update(extract_latex_commands(formula))

    return sorted(commands)


def _make_tokenizer():
    AddedToken, Regex, Tokenizer, decoders, pre_tokenizers, BPE, _ = _imports()

    tokenizer = Tokenizer(BPE(unk_token=None))

    # 先把 LaTeX 控制序列整体隔离，再进行 ByteLevel 字节映射。
    # use_regex=False 很重要：它不会再次把已经隔离的 \\frac 拆成 \\ 和 frac。
    command_split = pre_tokenizers.Split(
        Regex(r"\\[A-Za-z]+|\\."),
        behavior="isolated",
    )
    byte_level = pre_tokenizers.ByteLevel(
        add_prefix_space=False,
        use_regex=False,
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [command_split, byte_level]
    )

    tokenizer.decoder = decoders.ByteLevel()

    return tokenizer


def train_tokenizer_from_iterator(
    formulas: Iterable[str],
    output_file: Union[str, Path],
    vocab_size: int = 8192,
    min_frequency: int = 2,
    commands: Sequence[str] | None = None,
) -> None:
    """
    从公式迭代器训练 BPE，并将语料中出现的 LaTeX 控制序列注册为独立 Token。

    vocab_size 表示最终词表大小目标。训练 BPE 时预留控制序列所需的词表空间；
    已经由 BPE 学成的命令不会重复添加。
    """
    AddedToken, Regex, Tokenizer, decoders, pre_tokenizers, BPE, BpeTrainer = _imports()

    if vocab_size <= 259:
        raise ValueError(
            "vocab_size 必须大于 259（256 个 ByteLevel 字节字符 + 3 个特殊 Token）"
        )

    if min_frequency < 1:
        raise ValueError("min_frequency 必须 >= 1")

    if commands is None:
        raise ValueError(
            "必须传入从训练语料收集的 commands；"
            "请使用 build_tokenizer.py 构建 tokenizer。"
        )

    commands = sorted(set(commands))
    commands = [
        command for command in commands
        if command and command not in SPECIAL_TOKENS
    ]

    # 给独立 LaTeX 命令预留词表空间，尽量使最终词表不超过 vocab_size。
    minimum_bpe_vocab = 259
    bpe_vocab_size = vocab_size - len(commands)

    if bpe_vocab_size < minimum_bpe_vocab:
        raise ValueError(
            f"训练语料中发现 {len(commands)} 个不同的 LaTeX 控制序列，"
            f"tokenizer_vocab_size={vocab_size} 不够预留。"
            f"至少需要 {minimum_bpe_vocab + len(commands)}。"
        )

    tokenizer = _make_tokenizer()

    trainer = BpeTrainer(
        vocab_size=bpe_vocab_size,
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
                # 不 strip、不压缩空白、不做正则归一化。
                yield text

    print(f"[Tokenizer] BPE target vocab size: {bpe_vocab_size}")
    print(f"[Tokenizer] LaTeX command tokens: {len(commands)}")

    tokenizer.train_from_iterator(
        valid_texts(),
        trainer=trainer,
    )

    # 将每条控制序列注册为一个完整 AddedToken。
    # special=False：它不是 PAD/BOS/EOS，不会被 skip_special_tokens 删除。
    command_tokens = [
        AddedToken(
            command,
            single_word=False,
            lstrip=False,
            rstrip=False,
            normalized=False,
            special=False,
        )
        for command in commands
    ]

    added_count = tokenizer.add_tokens(command_tokens)

    # 验证所有收集到的命令均为一个 Token。
    atomic_failures = []

    for command in commands:
        encoded = tokenizer.encode(command, add_special_tokens=False)
        if len(encoded.ids) != 1:
            atomic_failures.append((command, encoded.tokens))

    if atomic_failures:
        preview = "\n".join(
            f"  {command!r} -> {tokens!r}"
            for command, tokens in atomic_failures[:20]
        )
        raise RuntimeError(
            "以下 LaTeX 控制序列没有被编码为单个 Token：\n" + preview
        )

    # 代表性公式的原文往返测试。
    samples = [
        r"\frac{a+b}{c} + \pi n",
        r"\alpha+\beta+\gamma",
        r"\begin{aligned}x&=a+b\\y&=c+d\end{aligned}",
        r"\text{where } x \in \mathbb{R}",
        r"\sum_{i=1}^{n} i^2",
        r"\Pr(X=x\mid Y=y)",
        r"\begin{cases}x,&x>0\\-x,&x\leq0\end{cases}",
        r"\left(\frac{\partial f}{\partial x}\right)",
        r"a\,b\;c\!d\%+\{x\}",
    ]

    print("\n[Round-trip]")
    failed = []

    for sample in samples:
        encoded = tokenizer.encode(sample, add_special_tokens=False)
        decoded = tokenizer.decode(
            encoded.ids,
            skip_special_tokens=True,
        )
        ok = decoded == sample

        print(f"[{'PASS' if ok else 'FAIL'}] {sample}")

        if not ok:
            failed.append((sample, decoded))

    if failed:
        for original, decoded in failed:
            print("[ROUND-TRIP ERROR]")
            print("  original:", repr(original))
            print("  decoded: ", repr(decoded))

        raise RuntimeError(
            f"{len(failed)} 条 round-trip 测试失败，未保存 tokenizer。"
        )

    # 明确展示用户关心的命令是否为一个 Token。
    print("\n[Command token check]")
    for command in (r"\frac", r"\alpha", r"\begin", r"\\", r"\,"):
        encoded = tokenizer.encode(command, add_special_tokens=False)
        if len(encoded.ids) == 1:
            print(f"[ONE TOKEN] {command} -> {encoded.ids[0]}")
        else:
            print(f"[NOT IN CORPUS / SPLIT] {command} -> {encoded.tokens}")

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(output_path), pretty=True)

    print("\n[Done]")
    print(f"[Output] {output_path.resolve()}")
    print(f"[BPE vocab] {tokenizer.get_vocab_size(with_added_tokens=False)}")
    print(f"[Added command tokens] {added_count}")
    print(f"[Final vocab] {tokenizer.get_vocab_size(with_added_tokens=True)}")
    print(
        "[Special IDs]",
        f"PAD={tokenizer.token_to_id(PAD_TOKEN)}",
        f"BOS={tokenizer.token_to_id(BOS_TOKEN)}",
        f"EOS={tokenizer.token_to_id(EOS_TOKEN)}",
    )


class LatexTokenizer:
    """供 PyTorch Dataset、训练脚本和推理脚本使用的 Tokenizer 封装。"""

    def __init__(self, tokenizer_file: Union[str, Path]):
        _, _, Tokenizer, *_ = _imports()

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
        """兼容 dataset.py 中的 LatexTokenizer.load(path) 调用。"""
        return cls(tokenizer_file)

    def _required_id(self, token: str) -> int:
        value = self.tokenizer.token_to_id(token)
        if value is None:
            raise ValueError(f"tokenizer.json 缺少特殊 token：{token}")
        return value

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size(with_added_tokens=True)

    def __len__(self) -> int:
        return self.vocab_size

    def encode(
        self,
        text: str,
        add_bos: bool = True,
        add_eos: bool = True,
        max_length: int | None = None,
        padding: bool = False,
        truncation: bool = False,
    ) -> List[int]:
        """
        编码公式。

        兼容旧调用：
            encode(text)
            encode(text, add_bos=False, add_eos=False)

        兼容 dataset.py：
            encode(text, max_length=256, padding=True, truncation=True)

        padding=True 时必须提供 max_length，输出长度固定为 max_length。
        截断时尽可能保留 BOS 和 EOS。
        """
        if not isinstance(text, str):
            raise TypeError(
                f"公式必须是 str，收到 {type(text).__name__}"
            )

        ids = self.tokenizer.encode(
            text,
            add_special_tokens=False,
        ).ids

        if add_bos:
            ids.insert(0, self.bos_token_id)

        if add_eos:
            ids.append(self.eos_token_id)

        if max_length is not None:
            if max_length <= 0:
                raise ValueError("max_length 必须大于 0")

            if add_bos and add_eos and max_length < 2:
                raise ValueError(
                    "同时添加 BOS/EOS 时，max_length 至少为 2"
                )

            if len(ids) > max_length:
                if not truncation:
                    raise ValueError(
                        f"编码长度 {len(ids)} 超过 max_length={max_length}，"
                        "请设置 truncation=True"
                    )

                ids = ids[:max_length]

                # 如果启用了 EOS，截断后将最后一个位置留给 EOS。
                if add_eos:
                    ids[-1] = self.eos_token_id

            if padding:
                ids.extend(
                    [self.pad_token_id] * (max_length - len(ids))
                )

        elif padding:
            raise ValueError(
                "padding=True 时必须同时提供 max_length"
            )

        return ids

    def batch_encode(
        self,
        texts: Sequence[str],
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> List[List[int]]:
        return [
            self.encode(
                text,
                add_bos=add_bos,
                add_eos=add_eos,
            )
            for text in texts
        ]

    def decode(
        self,
        ids: Sequence[int],
        skip_special_tokens: bool = True,
    ) -> str:
        return self.tokenizer.decode(
            [int(value) for value in ids],
            skip_special_tokens=skip_special_tokens,
        )

    def batch_decode(
        self,
        batch_ids: Sequence[Sequence[int]],
        skip_special_tokens: bool = True,
    ) -> List[str]:
        return [
            self.decode(
                ids,
                skip_special_tokens=skip_special_tokens,
            )
            for ids in batch_ids
        ]

    def save(self, output_file: Union[str, Path]) -> None:
        path = Path(output_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.tokenizer.save(str(path), pretty=True)
