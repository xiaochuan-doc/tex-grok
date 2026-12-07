# train_encoder.py —— 阶段 1: 预训练 DeepEncoder (对应论文先训 DeepEncoder)
#
# DeepEncoder (SAM + CLIP + 投影器) + 一个轻量 DeepSeek-V2 解码器 (稠密、cfg.light_hidden_layers 层) 联合做
# next-token 预测。训练完只保存"视觉部分" (sam_model / vision_model / projector / image_newline /
# view_seperator), 轻量解码器丢弃, 完整 MoE 解码器在 train_full.py 里从头训练。
#
#   python train_encoder.py
#   python train_encoder.py epochs=1 max_samples=20000      # 快速试跑 (key=value 覆盖 config.py)
#   python train_encoder.py resume=True                     # 从 checkpoints/encoder_last.pth 继续
import os
import sys

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import Config, apply_cli_overrides

apply_cli_overrides(sys.argv[1:])

import utils
from dataset import FormulaDataset, collate_fn, model_vocab_size
from model import DeepseekOCRForCausalLM

cfg = Config()
LAST_PATH = os.path.join(os.path.dirname(cfg.encoder_save_path) or ".", "encoder_last.pth")


def make_loader(ds, shuffle, device):
    return DataLoader(
        ds, batch_size=cfg.batch_size, shuffle=shuffle, drop_last=shuffle,
        num_workers=cfg.num_workers, collate_fn=collate_fn,
        pin_memory=device.type == "cuda", persistent_workers=cfg.num_workers > 0,
    )


def train():
    os.makedirs(cfg.save_dir, exist_ok=True)
    utils.seed_everything(cfg.seed)
    device = torch.device(cfg.device)
    autocast = utils.make_autocast(device)
    vocab_size = model_vocab_size()

    # 先检查"最终完整模型"是否在 50M 预算内, 超了立刻报错, 不用等训完阶段 1
    DeepseekOCRForCausalLM(vocab_size, light=False).assert_param_budget()

    train_ds, val_ds = FormulaDataset("train", cfg.max_samples), FormulaDataset("val", cfg.max_samples)
    train_loader, val_loader = make_loader(train_ds, True, device), make_loader(val_ds, False, device)

    model = DeepseekOCRForCausalLM(vocab_size, light=True).to(device)
    model.count_parameters()

    optimizer = utils.build_optimizer(model, cfg.lr, cfg.weight_decay)
    steps_per_epoch = len(train_loader)
    total_steps = cfg.epochs * steps_per_epoch
    warmup_steps = int(cfg.warmup_epochs * steps_per_epoch)
    step, start_epoch, best_val = 0, 0, float("inf")

    if cfg.resume and os.path.exists(LAST_PATH):
        ck = torch.load(LAST_PATH, map_location="cpu")
        utils.check_arch(ck["arch"])
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        start_epoch, step, best_val = ck["epoch"] + 1, ck["step"], ck["best_val"]
        print(f"Resumed from {LAST_PATH}, next epoch {start_epoch + 1}")

    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        running = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{cfg.epochs}", dynamic_ncols=True)
        for i, batch in enumerate(pbar):
            b = utils.to_device(batch, device)
            utils.set_lr(optimizer, utils.lr_at(step, total_steps, warmup_steps, cfg.lr))
            with autocast():
                logits = model(b["input_ids"], b["image"], b["images_seq_mask"])
            loss = utils.lm_loss(logits, b["labels"])          # MoE 辅助 loss 的梯度由 AddAuxiliaryLoss 自动加上

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            step += 1

            running += loss.item()
            if (i + 1) % cfg.print_freq == 0 or i == steps_per_epoch - 1:
                pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{optimizer.param_groups[0]['lr']:.1e}")

        val_loss, val_acc = utils.evaluate_loss(model, val_loader, device, autocast)
        print(f"Epoch {epoch + 1}: train loss {running / steps_per_epoch:.4f}  "
              f"val loss {val_loss:.4f}  val token acc {val_acc:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save({
                "vision": model.model.vision_state_dict(),
                "epoch": epoch, "val_loss": val_loss, "val_acc": val_acc, "arch": utils.arch_snapshot(),
            }, cfg.encoder_save_path)
            print(f"  -> saved best encoder to {cfg.encoder_save_path}")

        torch.save({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "epoch": epoch, "step": step, "best_val": best_val, "arch": utils.arch_snapshot(),
        }, LAST_PATH)

    print("Encoder training finished.")


if __name__ == "__main__":
    train()
