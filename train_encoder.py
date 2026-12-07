# train_encoder.py —— 阶段 1: 预训练 DeepEncoder (对应论文先训 DeepEncoder), 支持单卡 / 多卡
#
# DeepEncoder (SAM + CLIP + 投影器) + 一个轻量 DeepSeek-V2 解码器 (稠密、cfg.light_hidden_layers 层) 联合做
# next-token 预测。训练完只保存"视觉部分" (sam_model / vision_model / projector / image_newline /
# view_seperator), 轻量解码器丢弃, 完整 MoE 解码器在 train_full.py 里从头训练。
#
#   python train_encoder.py                       # 有多张 GPU 时自动用 DDP 全部使用; 单卡/CPU 照常运行
#   python train_encoder.py num_gpus=2            # 只用前两张
#   python train_encoder.py epochs=1 max_samples=20000      # 快速试跑 (key=value 覆盖 config.py)
#   python train_encoder.py resume=True           # 从 checkpoints/encoder_last.pth 继续
import os
import sys

import torch
from tqdm import tqdm

from config import Config, apply_cli_overrides

apply_cli_overrides(sys.argv[1:])

import dist_utils

dist_utils.maybe_relaunch_with_torchrun()          # 多卡: 在这里换成 torchrun 重新启动

import utils
from dataset import FormulaDataset, model_vocab_size
from model import DeepseekOCRForCausalLM

cfg = Config()
LAST_PATH = os.path.join(os.path.dirname(cfg.encoder_save_path) or ".", "encoder_last.pth")


def train():
    device, local_rank = dist_utils.setup()
    main = dist_utils.is_main()
    os.makedirs(cfg.save_dir, exist_ok=True)
    utils.seed_everything(cfg.seed)
    autocast = utils.make_autocast(device)
    vocab_size = model_vocab_size()

    # 先检查"最终完整模型"是否在 50M 预算内, 超了立刻报错, 不用等训完阶段 1
    DeepseekOCRForCausalLM(vocab_size, light=False).assert_param_budget()

    with dist_utils.main_first():                  # rank 0 先加载/缓存数据集, 其它进程再读
        train_ds, val_ds = FormulaDataset("train", cfg.max_samples), FormulaDataset("val", cfg.max_samples)
    train_loader, sampler = utils.make_train_loader(train_ds, device)
    val_loader = utils.make_val_loader(val_ds, device)

    raw = DeepseekOCRForCausalLM(vocab_size, light=True).to(device)   # DDP 会把 rank 0 的初始权重广播给其它卡
    model = dist_utils.wrap_ddp(raw, device, local_rank)
    optimizer = utils.build_optimizer(raw, cfg.lr, cfg.weight_decay)

    steps_per_epoch = len(train_loader)
    total_steps = cfg.epochs * steps_per_epoch
    warmup_steps = int(cfg.warmup_epochs * steps_per_epoch)
    utils.print_run_summary(1, raw, device, autocast, train_ds, val_ds, steps_per_epoch, total_steps,
                            cfg.epochs, cfg.lr, warmup_steps,
                            extra_lines=["本阶段训练: DeepEncoder + 轻量解码器 (训完只保留 DeepEncoder)"])

    step, start_epoch, best_val = 0, 0, float("inf")
    if cfg.resume and os.path.exists(LAST_PATH):
        ck = torch.load(LAST_PATH, map_location="cpu")
        utils.check_arch(ck["arch"])
        raw.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        start_epoch, step, best_val = ck["epoch"] + 1, ck["step"], ck["best_val"]
        dist_utils.log(f"Resumed from {LAST_PATH}, next epoch {start_epoch + 1}")

    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        if sampler is not None:
            sampler.set_epoch(epoch)                # 每个 epoch 换一种打乱方式 (各卡拿到不同的数据)
        running = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{cfg.epochs}", dynamic_ncols=True, disable=not main)
        for i, batch in enumerate(pbar):
            b = utils.to_device(batch, device)
            utils.set_lr(optimizer, utils.lr_at(step, total_steps, warmup_steps, cfg.lr))
            with autocast():
                logits = model(b["input_ids"], b["image"], b["images_seq_mask"])
            loss = utils.lm_loss(logits, b["labels"])          # MoE 辅助 loss 的梯度由 AddAuxiliaryLoss 自动加上

            optimizer.zero_grad(set_to_none=True)
            loss.backward()                                    # DDP 在这里自动做各卡梯度平均
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            step += 1

            running += loss.item()
            if (i + 1) % cfg.print_freq == 0 or i == steps_per_epoch - 1:
                pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{optimizer.param_groups[0]['lr']:.1e}")

        val_loss, val_acc = utils.evaluate_loss(raw, val_loader, device, autocast)   # 各卡算一份再合并
        dist_utils.log(f"Epoch {epoch + 1}: train loss {running / steps_per_epoch:.4f}  "
                       f"val loss {val_loss:.4f}  val token acc {val_acc:.4f}")

        if main:                                    # 只有 rank 0 存盘
            if val_loss < best_val:
                torch.save({
                    "vision": raw.model.vision_state_dict(),
                    "epoch": epoch, "val_loss": val_loss, "val_acc": val_acc, "arch": utils.arch_snapshot(),
                }, cfg.encoder_save_path)
                print(f"  -> saved best encoder to {cfg.encoder_save_path}")
            torch.save({
                "model": raw.state_dict(), "optimizer": optimizer.state_dict(),
                "epoch": epoch, "step": step, "best_val": min(best_val, val_loss), "arch": utils.arch_snapshot(),
            }, LAST_PATH)
        best_val = min(best_val, val_loss)          # 各卡的 val_loss 是合并后的, 所以大家保持一致

    dist_utils.log("Encoder training finished.")
    dist_utils.cleanup()


if __name__ == "__main__":
    train()
