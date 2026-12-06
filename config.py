import os
import torch


class Config:

    # ========== 数据 ==========
    dataset_name = "xiaochuan-dev/tex-formulas"  # 改成你新上传的数据集名字
    dataset_split = "train"
    formula_column = "latex_formula"
    max_samples = None

    # 新数据集固定尺寸
    image_size = (64, 256)          # (height, width)
    max_seq_len = 256

    # ========== Tokenizer ==========
    tokenizer_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "tokenizer",
        "tokenizer.json",
    )

    tokenizer_vocab_size = 8192
    tokenizer_min_frequency = 2

    # ========== 模型尺寸 ==========
    patch_size = 8                  # 64 / 8 = 8，比较合适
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