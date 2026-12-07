# train_full.py —— 阶段 2: 载入预训练的 DeepEncoder, 与完整 DeepSeek-V2 MoE 解码器一起训练
#
#   python train_full.py
#   python train_full.py full_epochs=1 max_samples=20000
#   python train_full.py freeze_encoder_epochs=0      # 不冻结编码器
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

    train_ds, val_ds = FormulaDataset("train", cfg.max_samples), FormulaDataset("val", cfg.max_samples)
    train_loader, val_loader = make_loader(train_ds, True, device), make_loader(val_ds, False, device)

    model = DeepseekOCRForCausalLM(vocab_size, light=False).to(device)
    model.count_parameters()
    model.assert_param_budget()

    # 文件不存在 / 结构不一致都直接报错 (不静默从随机初始化开始)
    if not os.path.exists(cfg.encoder_save_path):
        raise FileNotFoundError(f"找不到 {cfg.encoder_save_path}, 请先运行 python train_encoder.py")
    ck = torch.load(cfg.encoder_save_path, map_location="cpu")
    utils.check_arch(ck["arch"], keys=utils._ARCH_KEYS)
    model.model.load_vision_state_dict(ck["vision"])
    print(f"Loaded DeepEncoder (epoch {ck['epoch'] + 1}, val loss {ck['val_loss']:.4f})")

    optimizer = utils.build_optimizer(model, cfg.full_lr, cfg.weight_decay, cfg.encoder_lr_mult)
    steps_per_epoch = len(train_loader)
    total_steps = cfg.full_epochs * steps_per_epoch
    warmup_steps = int(cfg.warmup_epochs * steps_per_epoch)
    step, best_val = 0, float("inf")

    for epoch in range(cfg.full_epochs):
        frozen = epoch < cfg.freeze_encoder_epochs
        utils.set_vision_trainable(model, not frozen)
        model.train()
        print(f"Epoch {epoch + 1}/{cfg.full_epochs}  DeepEncoder {'冻结' if frozen else '训练中'}")

        running = 0.0
        pbar = tqdm(train_loader, desc=f"Full {epoch + 1}/{cfg.full_epochs}", dynamic_ncols=True)
        for i, batch in enumerate(pbar):
            b = utils.to_device(batch, device)
            utils.set_lr(optimizer, utils.lr_at(step, total_steps, warmup_steps, cfg.full_lr))
            with autocast():
                logits = model(b["input_ids"], b["image"], b["images_seq_mask"])
            loss = utils.lm_loss(logits, b["labels"])

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            step += 1

            running += loss.item()
            if (i + 1) % cfg.print_freq == 0 or i == steps_per_epoch - 1:
                pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{optimizer.param_groups[0]['lr']:.1e}")

        val_loss, val_acc = utils.evaluate_loss(model, val_loader, device, autocast)
        em, ned, examples = utils.evaluate_generation(model, val_ds, device, autocast, cfg.eval_gen_samples)
        print(f"Epoch {epoch + 1}: train loss {running / steps_per_epoch:.4f}  val loss {val_loss:.4f}  "
              f"token acc {val_acc:.4f}  exact match {em:.3f}  norm. edit dist {ned:.3f}")
        for ref, hyp in examples:
            print(f"    真值: {ref}\n    预测: {hyp}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save({
                "model": model.state_dict(), "vocab_size": vocab_size, "epoch": epoch,
                "val_loss": val_loss, "exact_match": em, "arch": utils.arch_snapshot(),
            }, cfg.full_save_path)
            print(f"  -> saved best full model to {cfg.full_save_path}")

    print("Full training finished.")


if __name__ == "__main__":
    train()
