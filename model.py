
# model.py

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config


cfg = Config()


class MLP(nn.Module):
    def __init__(self, dim, mlp_ratio=4.0):
        super().__init__()

        hidden = int(dim * mlp_ratio)

        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8):
        super().__init__()

        assert dim % num_heads == 0, (
            f"dim ({dim}) must be divisible by num_heads ({num_heads})"
        )

        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape

        # [B, N, 3 * C]
        qkv = self.qkv(x)

        # [3, B, num_heads, N, head_dim]
        qkv = qkv.reshape(
            B,
            N,
            3,
            self.num_heads,
            self.head_dim,
        ).permute(2, 0, 3, 1, 4)

        q, k, v = qkv.unbind(0)

        # 使用 PyTorch SDPA
        # 根据设备、数据类型和输入形状自动选择可用的注意力实现
        # 不再显式创建 [B, num_heads, N, N] 的注意力矩阵
        x = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=0.0,
            is_causal=False,
        )

        # [B, num_heads, N, head_dim] -> [B, N, C]
        x = x.transpose(1, 2).reshape(B, N, C)

        x = self.proj(x)

        return x


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0):
        super().__init__()

        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads)

        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, mlp_ratio)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))

        return x


class PatchEmbed(nn.Module):
    def __init__(
        self,
        img_size=(64, 256),      # 支持 tuple
        patch_size=8,
        in_chans=1,              # 灰度图
        embed_dim=256,
    ):
        super().__init__()

        if isinstance(img_size, int):
            img_size = (img_size, img_size)

        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = (img_size[0] // patch_size, img_size[1] // patch_size)
        self.num_patches = self.grid_size[0] * self.grid_size[1]

        self.proj = nn.Conv2d(
            in_chans,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, x):
        # x: [B, 1, H, W]
        x = self.proj(x)                    # [B, C, H', W']
        x = x.flatten(2).transpose(1, 2)    # [B, N, C]
        return x


class TokenCompressor(nn.Module):
    def __init__(self, in_dim=256, channels=None):
        super().__init__()

        if channels is None:
            channels = [256, 512]

        self.conv1 = nn.Conv2d(
            in_dim,
            channels[0],
            kernel_size=3,
            stride=2,
            padding=1,
        )

        self.conv2 = nn.Conv2d(
            channels[0],
            channels[1],
            kernel_size=3,
            stride=2,
            padding=1,
        )

        self.act = nn.GELU()
        self.out_dim = channels[1]

    def forward(self, x, h, w):
        B, N, C = x.shape

        x = x.transpose(1, 2).reshape(B, C, h, w)

        x = self.act(self.conv1(x))
        x = self.act(self.conv2(x))

        x = x.flatten(2).transpose(1, 2)

        return x


class DeepEncoder(nn.Module):
    def __init__(self):
        super().__init__()

        img_size = cfg.image_size
        if isinstance(img_size, int):
            img_size = (img_size, img_size)

        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=cfg.patch_size,
            in_chans=1,                     # 灰度
            embed_dim=cfg.encoder_embed_dim,
        )

        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.patch_embed.num_patches, cfg.encoder_embed_dim)
        )

        self.local_blocks = nn.ModuleList([
            TransformerBlock(
                cfg.encoder_embed_dim,
                cfg.encoder_num_heads,
                cfg.encoder_mlp_ratio,
            )
            for _ in range(cfg.encoder_depth_local)
        ])

        self.compressor = TokenCompressor(
            cfg.encoder_embed_dim,
            cfg.compress_channels,
        )

        self.global_blocks = nn.ModuleList([
            TransformerBlock(
                self.compressor.out_dim,
                cfg.encoder_num_heads,
                cfg.encoder_mlp_ratio,
            )
            for _ in range(cfg.encoder_depth_global)
        ])

        self.norm = nn.LayerNorm(self.compressor.out_dim)
        self.out_dim = self.compressor.out_dim

        # 压缩后的 token 数
        h = img_size[0] // cfg.patch_size
        w = img_size[1] // cfg.patch_size
        self.num_tokens_after_compress = (h // 4) * (w // 4)

    def forward(self, x):
        x = self.patch_embed(x)
        x = x + self.pos_embed

        for blk in self.local_blocks:
            x = blk(x)

        # 正确计算当前特征图高宽（支持矩形）
        h = self.patch_embed.grid_size[0]
        w = self.patch_embed.grid_size[1]

        x = self.compressor(x, h, w)

        for blk in self.global_blocks:
            x = blk(x)

        x = self.norm(x)
        return x

class Decoder(nn.Module):
    def __init__(self, encoder_out_dim, vocab_size):
        super().__init__()

        self.token_emb = nn.Embedding(
            vocab_size,
            cfg.decoder_embed_dim,
        )

        self.pos_emb = nn.Embedding(
            cfg.max_seq_len,
            cfg.decoder_embed_dim,
        )

        self.vision_proj = nn.Linear(
            encoder_out_dim,
            cfg.decoder_embed_dim,
        )

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=cfg.decoder_embed_dim,
            nhead=cfg.decoder_num_heads,
            dim_feedforward=int(
                cfg.decoder_embed_dim * cfg.decoder_mlp_ratio
            ),
            batch_first=True,
            activation="gelu",
        )

        self.decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=cfg.decoder_depth,
        )

        self.lm_head = nn.Linear(
            cfg.decoder_embed_dim,
            vocab_size,
        )

    def forward(self, vision_tokens, tgt_ids):
        B, L = tgt_ids.shape

        memory = self.vision_proj(vision_tokens)

        positions = torch.arange(
            L,
            device=tgt_ids.device,
        )

        tgt_emb = (
            self.token_emb(tgt_ids)
            + self.pos_emb(positions)
        )

        causal_mask = nn.Transformer.generate_square_subsequent_mask(
            L
        ).to(tgt_ids.device)

        out = self.decoder(
            tgt_emb,
            memory,
            tgt_mask=causal_mask,
        )

        logits = self.lm_head(out)

        return logits


class FormulaOCR(nn.Module):
    def __init__(self, vocab_size=None):
        super().__init__()

        if vocab_size is None:
            from dataset import get_tokenizer

            vocab_size = len(get_tokenizer())

        self.vocab_size = vocab_size

        self.encoder = DeepEncoder()

        self.decoder = Decoder(
            self.encoder.out_dim,
            vocab_size,
        )

    def forward(self, images, labels):
        vision = self.encoder(images)

        logits = self.decoder(
            vision,
            labels[:, :-1],
        )

        return logits

    def count_parameters(self):
        total = sum(
            p.numel()
            for p in self.parameters()
        )

        enc = sum(
            p.numel()
            for p in self.encoder.parameters()
        )

        dec = sum(
            p.numel()
            for p in self.decoder.parameters()
        )

        emb = self.decoder.token_emb.weight.numel()

        print(f"Total params: {total / 1e6:.2f}M")
        print(f"  Encoder: {enc / 1e6:.2f}M")
        print(f"  Decoder (excl emb): {(dec - emb) / 1e6:.2f}M")
        print(f"  Token embedding: {emb / 1e6:.2f}M (vocab={self.vocab_size})")

        return total
