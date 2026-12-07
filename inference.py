# inference.py
#   python inference.py formula1.png formula2.png
import sys

import torch
from PIL import Image

from config import Config
from dataset import decode_latex, get_special_ids, model_vocab_size, preprocess_pil
from model import DeepseekOCRForCausalLM

cfg = Config()


def load_model(path=None, device=None):
    path = path or cfg.full_save_path
    device = torch.device(device or cfg.device)
    ckpt = torch.load(path, map_location="cpu")
    model = DeepseekOCRForCausalLM(ckpt.get("vocab_size") or model_vocab_size(), light=False)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


@torch.no_grad()
def predict(model, image_path, max_new_tokens=None):
    device = next(model.parameters()).device
    x = preprocess_pil(Image.open(image_path)).unsqueeze(0).to(device)       # [1, 1, H, W]
    sp = get_special_ids()
    out = model.generate(x, sp["bos"], sp["eos"], sp["pad"], max_new_tokens)
    return decode_latex(out[0].tolist())


if __name__ == "__main__":
    paths = sys.argv[1:]
    if not paths:
        print("用法: python inference.py 图片1.png [图片2.png ...]")
        raise SystemExit(1)
    model = load_model()
    for p in paths:
        print(f"{p}: {predict(model, p)}")
