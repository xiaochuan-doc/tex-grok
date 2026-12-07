# tex-grok (官方结构版)

公式位图 -> LaTeX。结构与官方 DeepSeek-OCR 一致, 只把规模缩小到总参数 <= 50M (默认 45.1M):

| 部分 | 官方 | 本项目 |
|---|---|---|
| SAM ViT-B (窗口注意力 + 全局层 + 相对位置编码 + neck + net_2/net_3) | 768 宽 / 12 层 / 12 头 / 全局层 2,5,8,11 | 256 宽 / 4 层 / 8 头 / 全局层 1,3 |
| CLIP-L (直接吃 SAM 特征, 带 cls + 位置编码) | 1024 宽 / 24 层 / 16 头 | 512 宽 / 4 层 / 8 头 |
| 投影器 (拼接 [CLIP, SAM] -> Linear) | 2048 -> 1280 | 1024 -> 384 |
| image_newline / view_seperator | 有 | 有 |
| 解码器 DeepSeek-V2 (decoder-only, MHA, RoPE, RMSNorm, SwiGLU) | 1280 宽 / 12 层 / 10 头 | 384 宽 / 6 层 / 6 头 |
| MoE (第 0 层稠密, 其余 MoE; 共享专家 + 路由专家, greedy top-k, 辅助 loss) | 64 路由 + 2 共享, top-6, ffn 896 | 8 路由 + 2 共享, top-2, ffn 256 |
| lm_head | 不与 embedding 共享 | 不共享 |

```bash
uv sync
python train_encoder.py    # 阶段 1: DeepEncoder + 轻量解码器 -> checkpoints/encoder_best.pth (只存视觉部分)
python train_full.py       # 阶段 2: 载入 DeepEncoder, 训练完整 MoE 模型 -> checkpoints/full_best.pth
python inference.py a.png
```

超参在 `config.py`, 命令行可覆盖: `python train_encoder.py epochs=1 max_samples=20000 batch_size=64`。
