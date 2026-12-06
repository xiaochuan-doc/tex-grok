# config.py
import torch
import os

class Config:
    # ========== 数据 ==========
    dataset_name = "OleehyO/latex-formulas"
    dataset_config = "cleaned_formulas"
    max_samples = None
    image_size = 512
    max_seq_len = 256

    # ========== DeepSeek-OCR 官方 tokenizer ==========
    tokenizer_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "deepseek_tokenizer")
    vocab_size = 128827

    # ========== 模型尺寸（总参数严格 < 50M） ==========
    patch_size = 16
    encoder_embed_dim = 256
    encoder_depth_local = 4
    encoder_depth_global = 4
    encoder_num_heads = 8
    encoder_mlp_ratio = 4.0
    compress_channels = [256, 512]

    # Decoder（vocab 巨大，embed_dim 必须压小）
    decoder_embed_dim = 64
    decoder_depth = 3
    decoder_num_heads = 4
    decoder_mlp_ratio = 4.0

    # ========== 训练 ==========
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = 128
    num_workers = 4
    lr = 3e-4
    weight_decay = 0.05
    epochs = 20
    warmup_epochs = 2
    save_dir = "./checkpoints"
    encoder_save_path = "./checkpoints/encoder_best.pth"
    full_save_path = "./checkpoints/full_best.pth"

    seed = 42
    print_freq = 50
