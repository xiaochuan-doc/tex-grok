# dataset.py
import re
import os
from datasets import load_dataset
from torch.utils.data import Dataset
from PIL import Image
import torch
import numpy as np
from config import Config

cfg = Config()

from transformers import AutoTokenizer

_tokenizer = None

def get_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = AutoTokenizer.from_pretrained(
            cfg.tokenizer_path,
            trust_remote_code=True,
        )
        if _tokenizer.pad_token is None:
            _tokenizer.pad_token = _tokenizer.eos_token
    return _tokenizer

def get_special_ids():
    tok = get_tokenizer()
    return {
        "pad": tok.pad_token_id,
        "bos": tok.bos_token_id if tok.bos_token_id is not None else 0,
        "eos": tok.eos_token_id if tok.eos_token_id is not None else 1,
    }

def encode_latex(text: str, max_len: int = None):
    if max_len is None:
        max_len = cfg.max_seq_len
    text = re.sub(r"\s+", "", text)
    tok = get_tokenizer()
    ids = tok.encode(text, add_special_tokens=False)
    special = get_special_ids()
    ids = [special["bos"]] + ids + [special["eos"]]
    if len(ids) > max_len:
        ids = ids[:max_len-1] + [special["eos"]]
    else:
        ids = ids + [special["pad"]] * (max_len - len(ids))
    return torch.tensor(ids, dtype=torch.long)

def decode_latex(ids):
    tok = get_tokenizer()
    special = get_special_ids()
    clean = []
    for i in ids:
        if isinstance(i, torch.Tensor):
            i = i.item()
        if i in (special["pad"], special["bos"], special["eos"]):
            if i == special["eos"]:
                break
            continue
        clean.append(i)
    return tok.decode(clean, skip_special_tokens=True)

PAD_ID, SOS_ID, EOS_ID = None, None, None

def _init_constants():
    special = get_special_ids()
    return special["pad"], special["bos"], special["eos"]

class FormulaDataset(Dataset):
    def __init__(self, split="train", max_samples=None):
        global PAD_ID, SOS_ID, EOS_ID
        PAD_ID, SOS_ID, EOS_ID = _init_constants()

        print(f"Loading dataset {cfg.dataset_name} / {cfg.dataset_config} ...")
        self.ds = load_dataset(cfg.dataset_name, cfg.dataset_config, split=split)
        if max_samples is not None:
            self.ds = self.ds.select(range(min(max_samples, len(self.ds))))
        print(f"Loaded {len(self.ds)} samples")
        print(f"Using DeepSeek-OCR tokenizer, vocab_size={len(get_tokenizer())}")
        self.image_size = cfg.image_size

    def _transform(self, image: Image.Image):
        image = image.convert("RGB").resize((self.image_size, self.image_size), Image.BICUBIC)
        arr = np.array(image).astype("float32") / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std
        tensor = torch.from_numpy(arr).permute(2, 0, 1).float()
        return tensor

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        item = self.ds[idx]
        image = item["image"]
        if not isinstance(image, Image.Image):
            image = Image.open(image).convert("RGB")
        else:
            image = image.convert("RGB")

        latex = item["latex_formula"]
        latex = re.sub(r"\s+", "", latex)

        img_tensor = self._transform(image)
        label = encode_latex(latex)

        return {
            "image": img_tensor,
            "label": label,
            "latex": latex,
        }

def collate_fn(batch):
    images = torch.stack([b["image"] for b in batch])
    labels = torch.stack([b["label"] for b in batch])
    return {"image": images, "label": labels}
