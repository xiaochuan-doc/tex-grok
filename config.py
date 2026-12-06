import os
import torch


class Config:

    # ========== 数据 ==========
    dataset_name = "xiaochuan-dev/tex-formulas"
    dataset_split = "train"
    formula_column = "latex_formula"
    max_samples = None

    image_size = 512
    max_seq_len = 256

    # ========== Tokenizer ==========
    tokenizer_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "tokenizer",
        "tokenizer.json",
    )

    # 最终词表大小目标，包含 [PAD]/[BOS]/[EOS] 和独立 LaTeX 命令 Token。
    tokenizer_vocab_size = 8192
    tokenizer_min_frequency = 2

    # ========== 模型尺寸 ==========
    patch_size = 16
    encoder_embed_dim = 256
    encoder_depth_local = 4
    encoder_depth_global = 4
    encoder_num_heads = 8
    encoder_mlp_ratio = 4.0

    compress_channels = [256, 512]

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
