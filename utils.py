# utils.py —— 两个训练脚本共用
import math
import random

import numpy as np
import torch
import torch.nn.functional as F

from config import Config
from dataset import get_special_ids, get_tokenizer
from model import VISION_PARAMS, VISION_PREFIXES

cfg = Config()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_autocast(device):
    """RTX 3060 支持 bf16; 其它情况 fp32。"""
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    import contextlib
    return contextlib.nullcontext


def to_device(batch, device):
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def lm_loss(logits, labels):
    """标准的"预测下一个 token"交叉熵 (官方 DeepseekV2ForCausalLM 的 shift 方式); -100 不计入。"""
    return F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1), ignore_index=-100)


def is_vision_param(name: str) -> bool:
    name = name[len("model."):] if name.startswith("model.") else name
    return name.startswith(VISION_PREFIXES) or name in VISION_PARAMS


def build_optimizer(model, lr, weight_decay, encoder_lr_mult=1.0):
    """bias / Norm / 位置编码不做 weight decay; 视觉部分可以单独设学习率倍数。"""
    groups = {}
    for name, p in model.named_parameters():
        is_enc = is_vision_param(name)
        no_decay = (p.ndim < 2 or "pos_embed" in name or "rel_pos" in name or "position_embedding" in name
                    or "class_embedding" in name or name.endswith(VISION_PARAMS))
        groups.setdefault((is_enc, no_decay), []).append(p)
    param_groups = [
        {"params": ps, "weight_decay": 0.0 if nd else weight_decay, "lr_scale": encoder_lr_mult if enc else 1.0}
        for (enc, nd), ps in groups.items()
    ]
    return torch.optim.AdamW(param_groups, lr=lr, betas=(0.9, 0.95))


def lr_at(step, total_steps, warmup_steps, base_lr, min_ratio=0.05):
    if step < warmup_steps:
        return base_lr * (step + 1) / max(1, warmup_steps)
    prog = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return base_lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog)))


def set_lr(optimizer, lr):
    for g in optimizer.param_groups:
        g["lr"] = lr * g.get("lr_scale", 1.0)


def set_vision_trainable(model, flag):
    for p in model.model.vision_parameters():
        p.requires_grad = flag


@torch.no_grad()
def evaluate_loss(model, loader, device, autocast):
    model.eval()
    tot_loss = tot_tok = correct = 0.0
    for batch in loader:
        b = to_device(batch, device)
        with autocast():
            logits = model(b["input_ids"], b["image"], b["images_seq_mask"])
        tgt = b["labels"][:, 1:]
        mask = tgt != -100
        n = int(mask.sum())
        tot_loss += lm_loss(logits, b["labels"]).item() * n
        correct += int(((logits[:, :-1].argmax(-1) == tgt) & mask).sum())
        tot_tok += n
    model.train()
    return tot_loss / max(tot_tok, 1), correct / max(tot_tok, 1)


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


@torch.no_grad()
def evaluate_generation(model, dataset, device, autocast, n=200, batch_size=16):
    """真正的自回归解码: 完全匹配率 + 归一化编辑距离。"""
    model.eval()
    sp, tok = get_special_ids(), get_tokenizer()
    n = min(n, len(dataset))
    exact, ned, examples = 0, 0.0, []
    for s in range(0, n, batch_size):
        items = [dataset[i] for i in range(s, min(n, s + batch_size))]
        images = torch.stack([it["image"] for it in items]).to(device)
        with autocast():
            out = model.generate(images, sp["bos"], sp["eos"], sp["pad"])
        for it, ids in zip(items, out.tolist()):
            hyp, ref = tok.decode(ids), it["latex"]
            exact += int(hyp == ref)
            ned += edit_distance(ref, hyp) / max(len(ref), 1)
            if len(examples) < 2:
                examples.append((ref, hyp))
    model.train()
    return exact / max(n, 1), ned / max(n, 1), examples


_ARCH_KEYS = [
    "image_size", "patch_size", "sam_embed_dim", "sam_depth", "sam_heads", "sam_window", "sam_global_attn_indexes",
    "sam_out_chans", "sam_downsample_channels", "clip_layers", "clip_heads", "clip_ffn", "hidden_size",
]
_ARCH_KEYS_FULL = _ARCH_KEYS + [
    "num_hidden_layers", "num_attention_heads", "intermediate_size", "moe_intermediate_size", "n_routed_experts",
    "n_shared_experts", "num_experts_per_tok", "first_k_dense_replace", "light_hidden_layers", "max_seq_len",
]


def arch_snapshot():
    return {k: getattr(cfg, k) for k in _ARCH_KEYS_FULL}


def check_arch(saved, keys=None):
    keys = keys or _ARCH_KEYS_FULL
    bad = [(k, saved.get(k), getattr(cfg, k)) for k in keys if k in saved and saved[k] != getattr(cfg, k)]
    if bad:
        msg = "\n".join(f"  {k}: checkpoint={a!r}  当前 config={b!r}" for k, a, b in bad)
        raise ValueError("checkpoint 的模型结构和当前 config.py 不一致:\n" + msg)
