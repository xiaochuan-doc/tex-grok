# inference.py
import torch
from PIL import Image
import numpy as np
from config import Config
from model import FormulaOCR
from dataset import decode_latex, get_special_ids

cfg = Config()
device = torch.device(cfg.device)

def load_model(path=None):
    if path is None:
        path = cfg.full_save_path
    model = FormulaOCR().to(device)
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model

def _transform(image: Image.Image):
    image = image.convert("RGB").resize((cfg.image_size, cfg.image_size), Image.BICUBIC)
    arr = np.array(image).astype("float32") / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    return torch.from_numpy(arr).permute(2, 0, 1).float()

@torch.no_grad()
def predict(model, image_path, max_len=None):
    if max_len is None:
        max_len = cfg.max_seq_len
    img = Image.open(image_path).convert("RGB")
    x = _transform(img).unsqueeze(0).to(device)
    vision = model.encoder(x)
    special = get_special_ids()
    generated = torch.tensor([[special["bos"]]], device=device)
    for _ in range(max_len - 1):
        logits = model.decoder(vision, generated)
        next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated = torch.cat([generated, next_token], dim=1)
        if next_token.item() == special["eos"]:
            break
    return decode_latex(generated[0])

if __name__ == "__main__":
    print("Inference ready. Example:")
    print('  model = load_model()')
    print('  print(predict(model, "formula.png"))')
