
import io

import numpy as np
import torch

from datasets import load_dataset
from torch.utils.data import Dataset
from PIL import Image

from config import Config
from latex_tokenizer import LatexTokenizer


cfg = Config()

_tokenizer = None


def get_tokenizer():

    global _tokenizer

    if _tokenizer is None:

        _tokenizer = LatexTokenizer.load(
            cfg.tokenizer_path
        )

    return _tokenizer


def get_special_ids():

    tok = get_tokenizer()

    return {
        "pad": tok.pad_token_id,
        "bos": tok.bos_token_id,
        "eos": tok.eos_token_id,
    }


def encode_latex(text, max_len=None):

    if max_len is None:
        max_len = cfg.max_seq_len

    ids = get_tokenizer().encode(
        text,
        max_length=max_len,
        padding=True,
        truncation=True,
    )

    return torch.tensor(
        ids,
        dtype=torch.long,
    )


def decode_latex(ids):

    return get_tokenizer().decode(ids)


class FormulaDataset(Dataset):

    def __init__(
        self,
        split="train",
        max_samples=None,
    ):

        print(
            f"Loading dataset: {cfg.dataset_name}"
        )

        self.ds = load_dataset(
            cfg.dataset_name,
            split=split,
        )

        if max_samples is not None:

            self.ds = self.ds.select(
                range(
                    min(
                        max_samples,
                        len(self.ds),
                    )
                )
            )

        print(
            f"Loaded {len(self.ds)} samples"
        )

        self.image_size = cfg.image_size

        tokenizer = get_tokenizer()

        print(
            f"Tokenizer vocabulary size: {len(tokenizer)}"
        )

    def _transform(self, image):

        image = image.convert("RGB")

        image = image.resize(
            (self.image_size, self.image_size),
            Image.Resampling.BICUBIC,
        )

        arr = np.asarray(
            image,
            dtype=np.float32,
        ) / 255.0

        mean = np.array(
            [0.485, 0.456, 0.406],
            dtype=np.float32,
        )

        std = np.array(
            [0.229, 0.224, 0.225],
            dtype=np.float32,
        )

        arr = (arr - mean) / std

        return torch.from_numpy(
            arr
        ).permute(2, 0, 1).contiguous()

    def __len__(self):

        return len(self.ds)

    def __getitem__(self, idx):

        item = self.ds[idx]

        image = item["image"]

        if not isinstance(image, Image.Image):

            if isinstance(image, dict):

                if image.get("bytes") is not None:

                    image = Image.open(
                        io.BytesIO(image["bytes"])
                    )

                elif image.get("path") is not None:

                    image = Image.open(
                        image["path"]
                    )

                else:
                    raise ValueError(
                        f"Invalid image at index {idx}"
                    )

            else:
                image = Image.open(image)

        image = image.convert("RGB")

        image_tensor = self._transform(image)

        latex = item["latex_formula"]

        if not isinstance(latex, str):
            latex = str(latex)

        label = encode_latex(latex)

        return {
            "image": image_tensor,
            "label": label,
            "latex": latex,
        }


def collate_fn(batch):

    return {
        "image": torch.stack(
            [item["image"] for item in batch]
        ),
        "label": torch.stack(
            [item["label"] for item in batch]
        ),
    }
