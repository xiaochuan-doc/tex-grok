import numpy as np
import torch
from datasets import load_dataset
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from config import Config
from latex_tokenizer import LatexTokenizer


cfg = Config()

_tokenizer = None


def get_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = LatexTokenizer.load(cfg.tokenizer_path)
    return _tokenizer


def get_special_ids():
    tok = get_tokenizer()
    return {
        "pad": tok.pad_token_id,
        "bos": tok.bos_token_id,
        "eos": tok.eos_token_id,
    }


def encode_latex(text: str, max_len: int | None = None) -> torch.Tensor:
    if not isinstance(text, str):
        raise TypeError(f"latex_formula must be str, got {type(text).__name__}")

    if max_len is None:
        max_len = cfg.max_seq_len

    ids = get_tokenizer().encode(text, add_bos=True, add_eos=True)

    if len(ids) > max_len:
        preview = text[:120].replace("\n", "\\n")
        raise ValueError(
            f"LaTeX sequence exceeds cfg.max_seq_len: {len(ids)} > {max_len}. "
            f"Preview: {preview!r}"
        )

    return torch.tensor(ids, dtype=torch.long)


def decode_latex(ids):
    return get_tokenizer().decode(ids)


class FormulaDataset(Dataset):
    def __init__(self, split="train", max_samples=None):
        print(f"Loading dataset: {cfg.dataset_name}")

        self.ds = load_dataset(
            cfg.dataset_name,
            split=split,
        )

        if max_samples is None:
            max_samples = cfg.max_samples

        if max_samples is not None:
            self.ds = self.ds.select(range(min(max_samples, len(self.ds))))

        print(f"Loaded {len(self.ds)} samples")

        # 支持 tuple 或 int
        if isinstance(cfg.image_size, (tuple, list)):
            self.img_h, self.img_w = cfg.image_size
        else:
            self.img_h = self.img_w = int(cfg.image_size)

        tokenizer = get_tokenizer()
        print(f"Tokenizer vocabulary size: {tokenizer.vocab_size}")
        print(f"Image size: {self.img_h} x {self.img_w} (grayscale)")

        # 灰度图常用归一化
        self.mean = 0.5
        self.std = 0.5

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        item = self.ds[idx]

        # ---------- 加载原始位图 ----------
        image_bytes = item["image_bytes"]
        img = np.frombuffer(image_bytes, dtype=np.uint8).reshape(self.img_h, self.img_w)

        # 转成 tensor 并归一化  [1, H, W]
        img = img.astype(np.float32) / 255.0
        img = (img - self.mean) / self.std
        image_tensor = torch.from_numpy(img).unsqueeze(0)  # [1, H, W]

        # ---------- 标签 ----------
        latex = item.get("latex_formula")
        if latex is None:
            raise ValueError(f"Missing latex_formula at index {idx}")
        if not isinstance(latex, str):
            latex = str(latex)

        label = encode_latex(latex)

        return {
            "image": image_tensor,
            "label": label,
            "latex": latex,
        }


def collate_fn(batch):
    if not batch:
        raise ValueError("Cannot collate an empty batch")

    pad_id = get_special_ids()["pad"]

    return {
        "image": torch.stack([item["image"] for item in batch], dim=0),
        "label": pad_sequence(
            [item["label"] for item in batch],
            batch_first=True,
            padding_value=pad_id,
        ),
        "latex": [item["latex"] for item in batch],
    }