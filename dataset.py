import io
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from config import Config
from latex_tokenizer import LatexTokenizer


cfg = Config()

_tokenizer = None


def get_tokenizer():
    """Load the tokenizer once per worker process."""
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
    """
    Encode one formula as [BOS, token_ids..., EOS].

    Do not silently truncate mathematical expressions: losing the tail of a
    formula can change its meaning. An overlength sample raises an actionable
    error so cfg.max_seq_len can be increased deliberately.
    """
    if not isinstance(text, str):
        raise TypeError(f"latex_formula must be str, got {type(text).__name__}")

    if max_len is None:
        max_len = cfg.max_seq_len

    ids = get_tokenizer().encode(text, add_bos=True, add_eos=True)

    if len(ids) > max_len:
        preview = text[:120].replace("\n", "\\n")
        raise ValueError(
            "LaTeX sequence exceeds cfg.max_seq_len: "
            f"{len(ids)} > {max_len}. "
            "The formula was not truncated. Increase cfg.max_seq_len "
            f"or inspect this sample: {preview!r}"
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
            if max_samples < 0:
                raise ValueError("max_samples must be >= 0 or None")
            self.ds = self.ds.select(range(min(max_samples, len(self.ds))))

        print(f"Loaded {len(self.ds)} samples")

        self.image_size = int(cfg.image_size)
        if self.image_size <= 0:
            raise ValueError(f"cfg.image_size must be positive, got {self.image_size}")

        tokenizer = get_tokenizer()
        print(f"Tokenizer vocabulary size: {tokenizer.vocab_size}")

        self.mean = np.asarray(
            [0.485, 0.456, 0.406],
            dtype=np.float32,
        ).reshape(1, 1, 3)
        self.std = np.asarray(
            [0.229, 0.224, 0.225],
            dtype=np.float32,
        ).reshape(1, 1, 3)

    @staticmethod
    def _load_image(image, idx):
        """Handle PIL images and Hugging Face Image feature dictionaries."""
        if image is None:
            raise ValueError(f"Missing image at dataset index {idx}")

        if isinstance(image, Image.Image):
            image.load()
            return image.copy()

        if isinstance(image, dict):
            image_bytes = image.get("bytes")
            image_path = image.get("path")

            if image_bytes is not None:
                with Image.open(io.BytesIO(image_bytes)) as img:
                    img.load()
                    return img.copy()

            if image_path is not None:
                with Image.open(image_path) as img:
                    img.load()
                    return img.copy()

            raise ValueError(
                f"Invalid image dictionary at index {idx}: "
                "both 'bytes' and 'path' are empty"
            )

        try:
            with Image.open(Path(image)) as img:
                img.load()
                return img.copy()
        except Exception as exc:
            raise ValueError(
                f"Cannot open image at dataset index {idx}: {image!r}"
            ) from exc

    def _transform(self, image):
        """
        Keep the original aspect ratio, fit inside image_size x image_size,
        and center it on a white canvas. This avoids distorting fractions,
        radicals, parentheses, and other formula structures.
        """
        image = image.convert("RGB")

        target = self.image_size
        resampling = getattr(Image, "Resampling", Image).BICUBIC

        # thumbnail() preserves aspect ratio and does not enlarge small images.
        image.thumbnail((target, target), resampling)

        canvas = Image.new("RGB", (target, target), color=(255, 255, 255))
        left = (target - image.width) // 2
        top = (target - image.height) // 2
        canvas.paste(image, (left, top))

        arr = np.asarray(canvas, dtype=np.float32) / 255.0
        arr = (arr - self.mean) / self.std

        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        item = self.ds[idx]

        image = self._load_image(item.get("image"), idx)
        image_tensor = self._transform(image)

        latex = item.get("latex_formula")
        if latex is None:
            raise ValueError(f"Missing latex_formula at dataset index {idx}")
        if not isinstance(latex, str):
            latex = str(latex)
        if not latex.strip():
            raise ValueError(f"Empty latex_formula at dataset index {idx}")

        try:
            label = encode_latex(latex)
        except ValueError as exc:
            raise ValueError(f"Invalid label at dataset index {idx}: {exc}") from exc

        return {
            "image": image_tensor,
            "label": label,
            "latex": latex,
        }


def collate_fn(batch):
    """
    Pad labels only to the longest sequence in the current batch.
    This avoids padding every sample to cfg.max_seq_len.
    """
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
