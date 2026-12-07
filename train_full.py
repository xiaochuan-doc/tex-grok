# train_full.py —— 阶段 2: 载入预训练的 DeepEncoder, 与完整 DeepSeek-V2 MoE 解码器一起训练, 支持单卡 / 多卡
#
#   python train_full.py                          # 有多张 GPU 时自动用 DDP 全部使用
#   python train_full.py num_gpus=2
#   python train_full.py full_epochs=1 max_samples=20000
#   python train_full.py freeze_encoder_epochs=0  # 不冻结编码器
import os
import sys

import torch
from tqdm import tqdm

from config import Config, apply_cli_overrides

apply_cli_overrides(sys.argv[1:])

import dist_utils

dist_utils.maybe_relaunch_with_torchrun()

import utils
from dataset import FormulaDataset, model_vocab_size
from model import DeepseekOCRForCausalLM

cfg = Config()


def train():
    device, local_rank = dist_utils.setup()
    main = dist_utils.is_main()
    os.makedirs(cfg.save_dir, exist_ok=True)
    utils.seed_everything(cfg.seed)
    autocast = utils.make_autocast(device)
    vocab_size = model_vocab_size()

    with dist_utils.main_first():
        train_ds, val_ds = FormulaDataset("train", cfg.max_samples), FormulaDataset("val", cfg.max_samples)
    train_loader, sampler = utils.make_train_loader(train_ds, device)
    val_loader = utils.make_val_loader(val_ds, device)

    raw = DeepseekOCRForCausalLM(vocab_size, light=False).to(device)
    raw.assert_param_budget()                                        # > 50M 直接报错

    # 文件不存在 / 结构不一致都直接报错 (不静默从随机初始化开始)
    if not os.path.exists(cfg.encoder_save_path):
        raise FileNotFoundError(f"找不到 {cfg.encoder_save_path}, 请先运行 python train_encoder.py")
    ck = torch.load(cfg.encoder_save_path, map_location="cpu")
    utils.check_arch(ck["arch"], keys=utils._ARCH_KEYS)
    raw.model.load_vision_state_dict(ck["vision"])                   # 先载入权重, 再包 DDP (DDP 会同步到所有卡)

    model = dist_utils.wrap_ddp(raw, device, local_rank)
    optimizer = utils.build_optimizer(raw, cfg.full_lr, cfg.weight_decay, cfg.encoder_lr_mult)

    steps_per_epoch = len(train_loader)
    total_steps = cfg.full_epochs * steps_per_epoch
    warmup_steps = int(cfg.warmup_epochs * steps_per_epoch)
    utils.print_run_summary(2, raw, device, autocast, train_ds, val_ds, steps_per_epoch, total_steps,
                            cfg.full_epochs, cfg.full_lr, warmup_steps, extra_lines=[
                                f"已载入阶段 1 的 DeepEncoder (epoch {ck['epoch'] + 1}, val loss {ck['val_loss']:.4f})",
                                f"前 {cfg.freeze_encoder_epochs} 个 epoch 冻结 DeepEncoder, 之后以 {cfg.encoder_lr_mult}x 学习率解冻",
                            ])

    step, best_val = 0, float("inf")
    for epoch in range(cfg.full_epochs):
        frozen = epoch < cfg.freeze_encoder_epochs
        utils.set_vision_trainable(raw, not frozen)     # DDP 已设置 find_unused_parameters=True, 冻结/解冻都安全
        model.train()
        if sampler is not None:
            sampler.set_epoch(epoch)
        n_train = sum(p.numel() for p in raw.parameters() if p.requires_grad)
        dist_utils.log(f"Epoch {epoch + 1}/{cfg.full_epochs}  DeepEncoder {'冻结' if frozen else '训练中'}  "
                       f"可训练参数 {n_train / 1e6:.2f}M / {sum(p.numel() for p in raw.parameters()) / 1e6:.2f}M")

        running = 0.0
        pbar = tqdm(train_loader, desc=f"Full {epoch + 1}/{cfg.full_epochs}", dynamic_ncols=True, disable=not main)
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

        val_loss, val_acc = utils.evaluate_loss(raw, val_loader, device, autocast)
        em = ned = None
        if main:                                        # 自回归解码评估只在 rank 0 做
            em, ned, examples = utils.evaluate_generation(raw, val_ds, device, autocast, cfg.eval_gen_samples)
        dist_utils.barrier()
        if main:
            print(f"Epoch {epoch + 1}: train loss {running / steps_per_epoch:.4f}  val loss {val_loss:.4f}  "
                  f"token acc {val_acc:.4f}  exact match {em:.3f}  norm. edit dist {ned:.3f}")
            for ref, hyp in examples:
                print(f"    真值: {ref}\n    预测: {hyp}")
            if val_loss < best_val:
                torch.save({
                    "model": raw.state_dict(), "vocab_size": vocab_size, "epoch": epoch,
                    "val_loss": val_loss, "exact_match": em, "arch": utils.arch_snapshot(),
                }, cfg.full_save_path)
                print(f"  -> saved best full model to {cfg.full_save_path}")
        best_val = min(best_val, val_loss)

    dist_utils.log("Full training finished.")
    dist_utils.cleanup()


if __name__ == "__main__":
    train()
