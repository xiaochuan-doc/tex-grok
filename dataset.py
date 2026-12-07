# dataset.py —— 定尺寸灰度位图数据集 (image_bytes = H*W 个 uint8) + 官方风格的序列构造
#
# 官方 DeepSeek-OCR 的序列是 decoder-only:  [<image> 占位符 x N] + 文本, 图像特征替换占位符位置的 embedding。
# 这里 collate 出:  input_ids = [<image>]*N + [BOS] + latex + [EOS],  images_seq_mask 标出占位符位置,
#                   labels 里占位符和 BOS 为 -100 (只对 LaTeX 和 EOS 算 loss)。
# <image> 的 id = 分词器词表大小 (模型词表比分词器多 1 行)。
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

import dist_utils
from config import Config
from latex_tokenizer import LatexTokenizer

cfg = Config()

_tokenizer = None
_MEAN, _STD = 0.5, 0.5


def get_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = LatexTokenizer.load(cfg.tokenizer_path)
    return _tokenizer


def get_special_ids():
    tok = get_tokenizer()
    return {"pad": tok.pad_token_id, "bos": tok.bos_token_id, "eos": tok.eos_token_id,
            "image": tok.vocab_size}                       # 模型词表 = tok.vocab_size + 1


def model_vocab_size() -> int:
    return get_tokenizer().vocab_size + 1


def strip_spaces(text: str) -> str:
    return "".join(text.split())


def clean_latex(text) -> str:
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    return strip_spaces(text) if cfg.strip_spaces else text


def decode_latex(ids):
    return get_tokenizer().decode(ids)


def preprocess_pil(image: Image.Image) -> torch.Tensor:
    """
    任意图片 -> 和数据集一致的 [1, H, W] 张量: 灰度, 保持宽高比缩放进 (H, W), 白底居中, (x/255-0.5)/0.5。
    必须和你生成 xiaochuan-dev/tex-formulas 时的做法一致 (这里假设白底黑字 + 保持比例补白), 不一致就改这个函数。
    """
    H, W = cfg.image_size
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        image = Image.alpha_composite(bg, rgba)
    image = image.convert("L")
    w, h = image.size
    scale = min(H / h, W / w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resample = getattr(Image, "Resampling", Image)
    image = image.resize((nw, nh), resample.LANCZOS if scale < 1 else resample.BICUBIC)
    canvas = Image.new("L", (W, H), 255)
    canvas.paste(image, ((W - nw) // 2, (H - nh) // 2))
    arr = (np.asarray(canvas, dtype=np.float32) / 255.0 - _MEAN) / _STD
    return torch.from_numpy(arr).unsqueeze(0)


class FormulaDataset(Dataset):
    """split="train" / "val": 同一个 train 划分里按固定种子切出 val_size 条做验证集; 超长/空公式在加载时丢弃。"""

    def __init__(self, split="train", max_samples=None, ds=None):
        if split not in ("train", "val"):
            raise ValueError("split must be 'train' or 'val'")
        if ds is None:
            from datasets import load_dataset                      # 延迟导入

            dist_utils.log(f"Loading dataset: {cfg.dataset_name}")
            args = (cfg.dataset_name, cfg.dataset_config) if cfg.dataset_config else (cfg.dataset_name,)
            ds = load_dataset(*args, split=cfg.dataset_split)

        max_samples = cfg.max_samples if max_samples is None else max_samples
        if max_samples is not None:
            ds = ds.select(range(min(max_samples, len(ds))))
        self.ds = ds
        self.img_h, self.img_w = cfg.image_size

        tok = get_tokenizer()
        dist_utils.log(f"Tokenizer vocab: {tok.vocab_size} (+1 <image>)   image: {self.img_h}x{self.img_w} gray   "
                       f"image tokens per sample: {cfg.n_image_tokens()}")

        self.texts = [clean_latex(t) for t in ds[cfg.formula_column]]
        enc = tok.tokenizer.encode_batch(self.texts, add_special_tokens=False)
        lengths = np.array([len(e.ids) for e in enc], dtype=np.int64)
        self.flat = np.fromiter((t for e in enc for t in e.ids), dtype=np.int32, count=int(lengths.sum()))
        self.offsets = np.concatenate([[0], np.cumsum(lengths)])

        keep = np.nonzero((lengths >= 1) & (lengths + 2 <= cfg.max_seq_len))[0]
        perm = np.random.RandomState(cfg.seed).permutation(keep)
        n_val = min(int(cfg.val_size), max(1, len(perm) // 10))
        self.indices = perm[:n_val] if split == "val" else perm[n_val:]
        dist_utils.log(f"[{split}] {len(self.indices)} samples (丢弃过长/空公式 {len(self.texts) - len(keep)} 条)")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        j = int(self.indices[idx])
        item = self.ds[j]
        arr = np.frombuffer(item["image_bytes"], dtype=np.uint8)
        if arr.size != self.img_h * self.img_w:
            raise ValueError(f"样本 {j}: image_bytes 有 {arr.size} 字节, 但 image_size={cfg.image_size} "
                             f"需要 {self.img_h * self.img_w} 字节")
        x = (arr.reshape(self.img_h, self.img_w).astype(np.float32) / 255.0 - _MEAN) / _STD
        ids = self.flat[self.offsets[j]: self.offsets[j + 1]].tolist()
        return {"image": torch.from_numpy(x).unsqueeze(0), "ids": ids, "latex": self.texts[j]}


def collate_fn(batch):
    if not batch:
        raise ValueError("Cannot collate an empty batch")
    sp, N = get_special_ids(), cfg.n_image_tokens()
    seqs, labs = [], []
    for b in batch:
        seqs.append([sp["image"]] * N + [sp["bos"]] + b["ids"] + [sp["eos"]])
        labs.append([-100] * (N + 1) + b["ids"] + [sp["eos"]])
    L = max(len(s) for s in seqs)
    input_ids = torch.full((len(batch), L), sp["pad"], dtype=torch.long)
    labels = torch.full((len(batch), L), -100, dtype=torch.long)
    for i, (s, l) in enumerate(zip(seqs, labs)):
        input_ids[i, :len(s)] = torch.tensor(s)
        labels[i, :len(l)] = torch.tensor(l)
    return {
        "image": torch.stack([b["image"] for b in batch]),
        "input_ids": input_ids,
        "labels": labels,
        "images_seq_mask": input_ids == sp["image"],
        "latex": [b["latex"] for b in batch],
    }
