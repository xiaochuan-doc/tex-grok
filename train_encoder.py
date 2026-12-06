import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import Config
from dataset import FormulaDataset, collate_fn, get_special_ids
from model import FormulaOCR


cfg = Config()

os.makedirs(cfg.save_dir, exist_ok=True)


def train():
    torch.manual_seed(cfg.seed)

    device = torch.device(cfg.device)

    # 自动检测可用 GPU 数量
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    use_dp = n_gpus >= 2

    print(f"Detected {n_gpus} GPU(s). Using DataParallel: {use_dp}")

    train_ds = FormulaDataset(
        split="train",
        max_samples=cfg.max_samples,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    model = FormulaOCR().to(device)
    model.count_parameters()

    # 如果有多张卡，使用 DataParallel
    if use_dp:
        model = nn.DataParallel(model)
        print(f"Model wrapped with DataParallel on {n_gpus} GPUs")

    special = get_special_ids()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    criterion = nn.CrossEntropyLoss(
        ignore_index=special["pad"],
    )

    best_loss = float("inf")

    for epoch in range(cfg.epochs):
        model.train()

        total_loss = 0.0

        pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{cfg.epochs}",
            dynamic_ncols=True,
        )

        for step, batch in enumerate(pbar):
            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            logits = model(images, labels)

            loss = criterion(
                logits.reshape(-1, logits.size(-1)),
                labels[:, 1:].reshape(-1),
            )

            optimizer.zero_grad()

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0,
            )

            optimizer.step()

            # 当前 Batch 的 Loss
            current_loss = loss.item()

            total_loss += current_loss

            # 每个 Batch 立即更新实时 Loss
            pbar.set_postfix(
                current_loss=f"{current_loss:.6f}",
                refresh=True,
            )

        avg_loss = total_loss / len(train_loader)

        print(
            f"Epoch {epoch + 1} avg loss: {avg_loss:.6f}"
        )

        if avg_loss < best_loss:
            best_loss = avg_loss

            # 保存时注意处理 DataParallel 的情况
            # 如果使用了 DP，model.module 才是真正的模型
            model_to_save = model.module if use_dp else model

            torch.save(
                {
                    "epoch": epoch,
                    "model": model_to_save.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "loss": avg_loss,
                    "vocab_size": model_to_save.vocab_size,
                },
                cfg.encoder_save_path,
            )

            print(
                f"  → saved best to {cfg.encoder_save_path}"
            )

    print("Encoder training finished.")


if __name__ == "__main__":
    train()