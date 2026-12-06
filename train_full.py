# train_full.py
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
    device = torch.device(cfg.device)
    train_ds = FormulaDataset(split="train", max_samples=cfg.max_samples)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=cfg.num_workers, collate_fn=collate_fn, pin_memory=True)

    model = FormulaOCR().to(device)
    if os.path.exists(cfg.encoder_save_path):
        ckpt = torch.load(cfg.encoder_save_path, map_location=device)
        model.load_state_dict(ckpt["model"], strict=False)
        print("Loaded encoder weights.")

    model.count_parameters()
    special = get_special_ids()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr * 0.5, weight_decay=cfg.weight_decay)
    criterion = nn.CrossEntropyLoss(ignore_index=special["pad"])

    best_loss = float("inf")
    for epoch in range(cfg.epochs):
        model.train()
        total_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Full Epoch {epoch+1}")
        for batch in pbar:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            logits = model(images, labels)
            loss = criterion(logits.reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg = total_loss / len(train_loader)
        print(f"Epoch {epoch+1} loss: {avg:.4f}")
        if avg < best_loss:
            best_loss = avg
            torch.save({"model": model.state_dict(), "vocab_size": model.vocab_size}, cfg.full_save_path)
            print("Saved full model.")

if __name__ == "__main__":
    train()
