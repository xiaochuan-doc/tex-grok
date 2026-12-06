
import json
from pathlib import Path

from tokenizers import Tokenizer, models, trainers
from tokenizers import pre_tokenizers, decoders, normalizers


class LatexPreTokenizer:
    """
    LaTeX 词法预分词器。

    先识别 LaTeX 控制序列，再交给 BPE 学习组合。
    """

    @staticmethod
    def split(text):

        tokens = []

        i = 0
        n = len(text)

        while i < n:

            ch = text[i]

            # 连续空白作为独立 token，保证可逆
            if ch.isspace():

                start = i

                while i < n and text[i].isspace():
                    i += 1

                tokens.append(text[start:i])
                continue

            # LaTeX 控制序列
            if ch == "\\":

                start = i
                i += 1

                if i >= n:
                    tokens.append("\\")
                    break

                # 控制词
                if text[i].isalpha() or text[i] == "@":

                    while i < n and (
                        text[i].isalpha()
                        or text[i] == "@"
                    ):
                        i += 1

                    tokens.append(text[start:i])
                    continue

                # 控制符，例如 \\ \{ \} \,
                tokens.append(text[start:i + 1])
                i += 1
                continue

            # 普通连续字母和数字
            if ch.isalnum():

                start = i

                while i < n and text[i].isalnum():
                    i += 1

                tokens.append(text[start:i])
                continue

            # 其他字符
            tokens.append(ch)
            i += 1

        return tokens


class LatexPreTokenizerWrapper:
    """
    tokenizers 的自定义预分词器。
    """

    def pre_tokenize(self, pretok):

        def split_fn(i, normalized):

            text = normalized.normalized

            pieces = LatexPreTokenizer.split(text)

            result = []
            cursor = 0

            for piece in pieces:

                end = cursor + len(piece)

                result.append(
                    (
                        piece,
                        (cursor, end),
                    )
                )

                cursor = end

            return result

        pretok.split(split_fn)


def create_tokenizer():

    tokenizer = Tokenizer(
        models.BPE(
            unk_token="<UNK>",
            fuse_unk=True,
        )
    )

    tokenizer.normalizer = normalizers.Sequence([])

    tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(
            pattern=pre_tokenizers.Regex(
                r"""\\[a-zA-Z@]+|\\[^a-zA-Z@]|[^\s]"""
            ),
            behavior="isolated",
        ),
        pre_tokenizers.ByteLevel(
            add_prefix_space=False,
            use_regex=False,
        ),
    ])

    tokenizer.decoder = decoders.ByteLevel()

    return tokenizer


class LatexTokenizer:

    SPECIAL_TOKENS = [
        "<PAD>",
        "<BOS>",
        "<EOS>",
        "<UNK>",
    ]

    def __init__(self, tokenizer=None):

        self.tokenizer = tokenizer

        self.pad_token_id = None
        self.bos_token_id = None
        self.eos_token_id = None
        self.unk_token_id = None

        if tokenizer is not None:
            self._init_special_ids()

    def _init_special_ids(self):

        self.pad_token_id = self.tokenizer.token_to_id("<PAD>")
        self.bos_token_id = self.tokenizer.token_to_id("<BOS>")
        self.eos_token_id = self.tokenizer.token_to_id("<EOS>")
        self.unk_token_id = self.tokenizer.token_to_id("<UNK>")

        if any(
            x is None
            for x in (
                self.pad_token_id,
                self.bos_token_id,
                self.eos_token_id,
                self.unk_token_id,
            )
        ):
            raise ValueError("Tokenizer special tokens are missing.")

    def train(
        self,
        texts,
        vocab_size=8192,
        min_frequency=2,
    ):

        tokenizer = create_tokenizer()

        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=self.SPECIAL_TOKENS,
            show_progress=True,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )

        tokenizer.train_from_iterator(
            texts,
            trainer=trainer,
        )

        self.tokenizer = tokenizer
        self._init_special_ids()

        return self

    def encode(
        self,
        text,
        max_length=None,
        padding=False,
        truncation=True,
    ):

        encoding = self.tokenizer.encode(text)

        ids = (
            [self.bos_token_id]
            + encoding.ids
            + [self.eos_token_id]
        )

        if max_length is not None:

            if truncation and len(ids) > max_length:

                if max_length < 2:
                    raise ValueError(
                        "max_length must be >= 2"
                    )

                ids = (
                    ids[:max_length - 1]
                    + [self.eos_token_id]
                )

            if padding and len(ids) < max_length:

                ids += (
                    [self.pad_token_id]
                    * (max_length - len(ids))
                )

        return ids

    def decode(self, ids):

        clean = []

        for idx in ids:

            if hasattr(idx, "item"):
                idx = idx.item()

            idx = int(idx)

            if idx == self.eos_token_id:
                break

            if idx in (
                self.pad_token_id,
                self.bos_token_id,
            ):
                continue

            clean.append(idx)

        return self.tokenizer.decode(
            clean,
            skip_special_tokens=True,
        )

    def save(self, path):

        path = Path(path)
        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.tokenizer.save(str(path))

        print(f"Saved tokenizer: {path}")
        print(f"Vocabulary size: {len(self)}")

    @classmethod
    def load(cls, path):

        tokenizer = Tokenizer.from_file(str(path))

        return cls(tokenizer)

    def __len__(self):

        return self.tokenizer.get_vocab_size(
            with_added_tokens=True
        )
