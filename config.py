import os
import torch


class Config:
    """
    结构 = 官方 DeepSeek-OCR (SAM ViT-B + CLIP-L + 线性投影器 + DeepSeek-V2 MoE 解码器, decoder-only),
    下面的数值是把官方规模缩小到总参数 <= 50M 之后的版本; 括号里是官方的值。
    """

    # ========== 数据 (你的定尺寸灰度位图数据集) ==========
    dataset_name = "xiaochuan-dev/tex-formulas"      # 列: image_bytes (H*W 个 uint8), latex_formula
    dataset_split = "train"
    dataset_config = None
    formula_column = "latex_formula"
    max_samples = None
    val_size = 2000
    strip_spaces = True                              # 删除 latex_formula 里的全部空白字符

    image_size = (64, 256)                           # (H, W), 必须和 image_bytes 的实际尺寸一致
    in_channels = 1                                  # 强制灰度图, 单通道输入 (官方是 3 通道 RGB)
    max_seq_len = 256                                # 文本部分上限 (含 BOS/EOS), 超长样本加载时丢弃

    # ========== Tokenizer ==========
    tokenizer_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tokenizer", "tokenizer.json")
    tokenizer_vocab_size = 8192
    tokenizer_min_frequency = 2

    # ========== 模型规模 (总参数必须 <= max_params) ==========
    max_params = 50_000_000

    # --- SAM ViT-B 式编码器 (官方: 768 宽 / 12 层 / 12 头 / window 14 / 全局层 [2,5,8,11] / out 256 / 下采样 [512,1024]) ---
    patch_size = 4                                   # (官方 16)  64x256 的小图用 4, 否则压缩后只剩 4 个 token
    sam_embed_dim = 256
    sam_depth = 4
    sam_heads = 8
    sam_window = 8
    sam_global_attn_indexes = (1, 3)
    sam_out_chans = 128
    sam_downsample_channels = (256, 512)             # net_2 / net_3, 两个 stride-2 卷积 = 16x token 压缩 (和官方一致)

    # --- CLIP-L 式编码器 (官方: 1024 宽 / 24 层 / 16 头 / ffn 4096); 宽度必须等于 sam_downsample_channels[1] ---
    clip_layers = 4
    clip_heads = 8
    clip_ffn = 2048

    # --- DeepSeek-V2 MoE 解码器 (官方: 1280 / 12 层 / 10 头 / 稠密 ffn 6848 / moe ffn 896 / 64 路由 + 2 共享 / top-6) ---
    hidden_size = 384
    num_hidden_layers = 6
    num_attention_heads = 6
    intermediate_size = 2048
    moe_intermediate_size = 256
    n_routed_experts = 8
    n_shared_experts = 2
    num_experts_per_tok = 2
    first_k_dense_replace = 1

    # 阶段 1 的轻量解码器: 同样的 DeepSeek-V2 层, 但全部稠密、层数更少; 训完丢弃
    light_hidden_layers = 2

    # ========== 训练 ==========
    device = "cuda" if torch.cuda.is_available() else "cpu"
    multi_gpu = True                                 # 检测到多张 GPU 时自动用 torchrun 启动 (DDP 数据并行)
    num_gpus = None                                  # None = 用全部可见 GPU; 也可以写 2 只用前两张
    batch_size = 128                                 # 注意: 这是【每张卡】的 batch, 全局 batch = batch_size x 卡数
    num_workers = 4
    weight_decay = 0.05
    grad_clip = 1.0

    lr = 3e-4                                        # 阶段 1
    epochs = 20
    warmup_epochs = 1
    resume = False

    full_lr = 3e-4                                   # 阶段 2
    full_epochs = 20
    encoder_lr_mult = 0.3
    freeze_encoder_epochs = 1
    eval_gen_samples = 200

    save_dir = "./checkpoints"
    encoder_save_path = "./checkpoints/encoder_best.pth"
    full_save_path = "./checkpoints/full_best.pth"

    seed = 42
    print_freq = 50

    # ---------- 派生量 ----------
    @classmethod
    def token_hw(cls):
        """SAM 压缩之后的 token 网格 (th, tw): patch 化后经过 net_2、net_3 两个 stride-2 卷积。"""
        h, w = cls.image_size[0] // cls.patch_size, cls.image_size[1] // cls.patch_size
        for _ in range(2):
            h, w = (h + 1) // 2, (w + 1) // 2
        return h, w

    @classmethod
    def n_image_tokens(cls):
        """官方单视图(global view)的序列: 每行末尾一个 image_newline, 最后一个 view_seperator。"""
        th, tw = cls.token_hw()
        return th * (tw + 1) + 1


def apply_cli_overrides(argv):
    """python train_encoder.py epochs=1 max_samples=2000 device='cpu'  (直接改 Config 类属性)"""
    import ast

    for arg in argv:
        if "=" not in arg:
            raise SystemExit(f"无法识别的参数 {arg!r}, 格式应为 key=value")
        key, value = arg.split("=", 1)
        if not hasattr(Config, key):
            raise SystemExit(f"Config 里没有 {key!r}")
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            pass
        setattr(Config, key, value)
