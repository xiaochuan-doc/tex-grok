# utils.py —— 两个训练脚本共用
import math
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F

import dist_utils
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
    """验证 loss / token 准确率。多卡时每张卡只算自己那一份验证集, 再把总和合并 (结果与单卡一致)。"""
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
    tot_loss, tot_tok, correct = dist_utils.all_reduce_sum([tot_loss, tot_tok, correct], device)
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
    "image_size", "in_channels", "patch_size", "sam_embed_dim", "sam_depth", "sam_heads", "sam_window", "sam_global_attn_indexes",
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


def make_train_loader(ds, device):
    from torch.utils.data import DataLoader
    from torch.utils.data.distributed import DistributedSampler

    from dataset import collate_fn
    sampler = (DistributedSampler(ds, num_replicas=dist_utils.world_size(), rank=dist_utils.rank(),
                                  shuffle=True, seed=cfg.seed, drop_last=True) if dist_utils.is_dist() else None)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=sampler is None, sampler=sampler, drop_last=True,
                        num_workers=cfg.num_workers, collate_fn=collate_fn, pin_memory=device.type == "cuda",
                        persistent_workers=cfg.num_workers > 0)
    return loader, sampler


def make_val_loader(ds, device):
    from torch.utils.data import DataLoader, Subset

    from dataset import collate_fn
    if dist_utils.is_dist():
        ds = Subset(ds, range(dist_utils.rank(), len(ds), dist_utils.world_size()))
    return DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers,
                      collate_fn=collate_fn, pin_memory=device.type == "cuda",
                      persistent_workers=cfg.num_workers > 0)


# --------------------------------------------------------------------------- #
# 训练开始前打印: 用了几张卡 / 模型多大 / 数据和训练设置
# --------------------------------------------------------------------------- #
def print_run_summary(stage, model, device, autocast, train_ds, val_ds, steps_per_epoch, total_steps, epochs, lr,
                      warmup_steps, extra_lines=()):
    if not dist_utils.is_main():
        return
    world = dist_utils.world_size()
    bar = "=" * 64
    print(bar)
    print(f"阶段 {stage}")
    print(bar)
    print("[硬件]")
    print(f"  PyTorch {torch.__version__}   Python {sys.version.split()[0]}")
    if device.type == "cuda":
        n_visible = torch.cuda.device_count()
        print(f"  可见 GPU: {n_visible} 张    本次使用: {world} 张    并行方式: "
              f"{'DDP 数据并行 (backend=' + torch.distributed.get_backend() + ')' if world > 1 else '单卡'}")
        for i in range(world):
            p = torch.cuda.get_device_properties(i)
            print(f"    GPU {i}: {p.name}   显存 {p.total_memory / 1024 ** 3:.1f} GB   算力 {p.major}.{p.minor}")
        print(f"  CUDA {torch.version.cuda}   bf16 {'可用' if torch.cuda.is_bf16_supported() else '不可用'}")
    else:
        print(f"  设备: CPU    进程数: {world}" + ("    并行方式: DDP (backend=gloo)" if world > 1 else ""))
    precision = "bf16 autocast (权重和优化器为 fp32)" if (device.type == "cuda" and torch.cuda.is_bf16_supported()) \
        else "fp32"
    print(f"  计算精度: {precision}")

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    active = model.active_params_per_token()
    m = model.model
    cnt = lambda mod: sum(p.numel() for p in mod.parameters())
    print("[模型]")
    status = "通过" if total <= cfg.max_params else "超出!"
    print(f"  总参数量:       {total / 1e6:8.2f} M   (fp32 权重 {total * 4 / 1024 ** 2:.1f} MB)")
    print(f"  参数预算:       {cfg.max_params / 1e6:8.0f} M   -> {status}, 剩余 {(cfg.max_params - total) / 1e6:.2f} M")
    print(f"  可训练参数:     {trainable / 1e6:8.2f} M")
    print(f"  每 token 激活:  {active / 1e6:8.2f} M   (MoE 每个 token 只用 top-{cfg.num_experts_per_tok}/{cfg.n_routed_experts} 个路由专家)"
          if not model.light else f"  每 token 激活:  {active / 1e6:8.2f} M   (阶段 1 的轻量解码器是稠密的)")
    print(f"    SAM {cnt(m.sam_model) / 1e6:.2f}M | CLIP {cnt(m.vision_model) / 1e6:.2f}M | "
          f"Projector {cnt(m.projector) / 1e6:.2f}M | 解码器层 {cnt(m.layers) / 1e6:.2f}M | "
          f"embed {cnt(m.embed_tokens) / 1e6:.2f}M | lm_head {cnt(model.lm_head) / 1e6:.2f}M")
    th, tw = cfg.token_hw()
    print(f"  输入 {cfg.image_size[0]}x{cfg.image_size[1]} 灰度 -> SAM patch {cfg.patch_size} -> 压缩后 {th}x{tw} = {th * tw} 个视觉 token"
          f" (+换行/分隔符共 {cfg.n_image_tokens()} 个)")
    print(f"  解码器: {model.model.config.num_hidden_layers} 层, 宽 {cfg.hidden_size}, "
          + ("全稠密" if model.light else f"1 层稠密 + {cfg.num_hidden_layers - cfg.first_k_dense_replace} 层 MoE "
             f"({cfg.n_routed_experts} 路由 + {cfg.n_shared_experts} 共享, top-{cfg.num_experts_per_tok})")
          + f", 词表 {model.vocab_size}")
    global_bs = cfg.batch_size * world
    print("[数据与训练]")
    print(f"  训练样本 {len(train_ds)}    验证样本 {len(val_ds)}")
    print(f"  每卡 batch {cfg.batch_size}  x  {world} 卡  =  全局 batch {global_bs}")
    print(f"  每 epoch {steps_per_epoch} 步    epochs {epochs}    总步数 {total_steps}    warmup {warmup_steps} 步")
    print(f"  学习率 {lr:g} (余弦衰减)    weight decay {cfg.weight_decay}    梯度裁剪 {cfg.grad_clip}")
    for line in extra_lines:
        print(f"  {line}")
    print(bar, flush=True)
