"""
deepencoder.py —— DeepEncoder: SAM ViT-B 式编码器 + CLIP-L 式编码器 + 线性投影器。

结构、类名、参数名与官方 deepseek-ai/DeepSeek-OCR 的 deepencoder.py 一致 (checkpoint 键名可对应):
  * ImageEncoderViT : patch_embed -> abs pos -> N 个 Block(窗口注意力 / 少数全局层, 分解相对位置编码)
                      -> neck(1x1 conv, LN2d, 3x3 conv, LN2d) -> net_2 / net_3 两个 stride-2 卷积 (16x token 压缩)
  * VitModel(CLIP)  : 不做自己的 patch embedding, 直接吃 SAM 输出当 patch_embeds; cls + 绝对位置编码 + pre-LN
  * MlpProjector    : projector_type="linear", 输入 = [CLIP 输出, SAM 特征] 在通道维拼接

只在规模上缩小: 层数 / 宽度 / 头数 / 通道数全部来自 config。
输入通道数可配置 (官方固定 3 通道 RGB; 这里灰度图直接用 1 通道, SAM 的 patch_embed 和 CLIP 里不参与计算的
patch_embedding 都按 in_channels 建立)。
仅有的两处"为非正方形图片做的泛化" (官方假设正方形输入, 其余逻辑不变):
  1. SAM 的绝对位置编码按 (h, w) 双三次插值, 不再假设 h == w
  2. CLIP 的位置编码长度按实际 token 网格 (th * tw) 建立, 官方是 (image_size/patch)^2
"""
import math
from functools import partial
from typing import Optional, Tuple, Type

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttrDict(dict):
    """支持 cfg.xxx 和 cfg.get('xxx', default) (官方用的是 easydict)。"""
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


# =========================================================================== #
# 投影器
# =========================================================================== #
class MlpProjector(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        if cfg.projector_type == "identity":
            modules = nn.Identity()
        elif cfg.projector_type == "linear":
            modules = nn.Linear(cfg.input_dim, cfg.n_embed)
        elif cfg.projector_type == "mlp_gelu":
            mlp_depth = cfg.get("depth", 1)
            modules = [nn.Linear(cfg.input_dim, cfg.n_embed)]
            for _ in range(1, mlp_depth):
                modules.append(nn.GELU())
                modules.append(nn.Linear(cfg.n_embed, cfg.n_embed))
            modules = nn.Sequential(*modules)
        else:
            raise ValueError(f"Unknown projector type: {cfg.projector_type}")
        self.layers = modules

    def forward(self, x):
        return self.layers(x)


# =========================================================================== #
# CLIP-L 式编码器
# =========================================================================== #
class LayerNormfp32(torch.nn.LayerNorm):
    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)


def get_abs_pos(abs_pos, tgt_size):
    """官方的方形位置编码插值 (只在 token 数和位置编码长度不一致时才会被调用)。"""
    dim = abs_pos.size(-1)
    abs_pos_new = abs_pos.squeeze(0)
    cls_token, old_pos_embed = abs_pos_new[:1], abs_pos_new[1:]

    src_size = int(math.sqrt(abs_pos_new.shape[0] - 1))
    tgt_size = int(math.sqrt(tgt_size))
    dtype = abs_pos.dtype

    if src_size != tgt_size:
        old_pos_embed = old_pos_embed.view(1, src_size, src_size, dim).permute(0, 3, 1, 2).contiguous()
        old_pos_embed = old_pos_embed.to(torch.float32)
        new_pos_embed = F.interpolate(
            old_pos_embed, size=(tgt_size, tgt_size), mode='bicubic', antialias=True, align_corners=False,
        ).to(dtype)
        new_pos_embed = new_pos_embed.permute(0, 2, 3, 1)
        new_pos_embed = new_pos_embed.view(tgt_size * tgt_size, dim)
        vision_pos_embed = torch.cat([cls_token, new_pos_embed], dim=0)
        return vision_pos_embed.view(1, tgt_size * tgt_size + 1, dim)
    return abs_pos


def quick_gelu(x):
    return x * torch.sigmoid(1.702 * x)


class CLIPVisionEmbeddings(nn.Module):
    def __init__(self, hidden_size=1024, image_size=224, patch_size=14, num_channels=3, num_patches=None):
        super().__init__()
        self.embed_dim = hidden_size
        self.image_size = image_size
        self.patch_size = patch_size

        self.class_embedding = torch.nn.Parameter(torch.randn(self.embed_dim))
        self.patch_embedding = torch.nn.Conv2d(
            in_channels=num_channels, out_channels=self.embed_dim,
            kernel_size=self.patch_size, stride=self.patch_size, bias=False,
        )
        # 官方: (image_size // patch_size) ** 2; 非正方形 token 网格时直接传入 num_patches
        self.num_patches = num_patches if num_patches is not None else (self.image_size // self.patch_size) ** 2
        self.num_positions = self.num_patches + 1
        self.position_embedding = torch.nn.Embedding(self.num_positions, self.embed_dim)
        self.register_buffer("position_ids", torch.arange(self.num_positions).expand((1, -1)))

    def forward(self, pixel_values, patch_embeds):
        batch_size = pixel_values.shape[0]
        if patch_embeds is None:
            patch_embeds = self.patch_embedding(pixel_values)
        patch_embeds = patch_embeds.flatten(2).transpose(1, 2)

        class_embeds = self.class_embedding.expand(batch_size, 1, -1)
        embeddings = torch.cat([class_embeds, patch_embeds], dim=1)
        embeddings = embeddings + get_abs_pos(self.position_embedding(self.position_ids), embeddings.size(1))
        return embeddings


class NoTPFeedForward(nn.Module):
    def __init__(self, cfg, dim: int, hidden_dim: int):
        super().__init__()
        self.fc1 = torch.nn.Linear(dim, hidden_dim, bias=True)
        self.fc2 = torch.nn.Linear(hidden_dim, dim, bias=True)

    def forward(self, x):
        return self.fc2(quick_gelu(self.fc1(x)))


class NoTPAttention(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.n_local_heads = cfg.num_attention_heads
        self.head_dim = cfg.hidden_size // cfg.num_attention_heads
        self.max_seq_len = cfg.seq_length
        self.use_flash_attention = cfg.use_flash_attn
        self.qkv_proj = torch.nn.Linear(cfg.hidden_size, cfg.hidden_size * 3, bias=True)
        self.out_proj = torch.nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=True)
        self.attn_drop = cfg.attention_dropout

    def forward(self, x: torch.Tensor):
        bsz, seqlen, _ = x.shape
        xqkv = self.qkv_proj(x).view(bsz, seqlen, 3, self.num_heads, self.head_dim)
        xq, xk, xv = torch.split(xqkv, 1, dim=2)
        xq, xk, xv = xq.squeeze(2), xk.squeeze(2), xv.squeeze(2)
        xq, xk, xv = (t.permute(0, 2, 1, 3) for t in (xq, xk, xv))
        output = torch.nn.functional.scaled_dot_product_attention(xq, xk, xv, attn_mask=None)
        output = output.permute(0, 2, 1, 3).reshape(bsz, seqlen, -1)
        return self.out_proj(output)


class NoTPTransformerBlock(nn.Module):
    def __init__(self, cfg, layer_id: int, multiple_of=256):
        super().__init__()
        self.n_heads = cfg.num_attention_heads
        self.dim = cfg.hidden_size
        self.head_dim = cfg.hidden_size // cfg.num_attention_heads
        self.self_attn = NoTPAttention(cfg)
        self.mlp = NoTPFeedForward(cfg, dim=cfg.hidden_size, hidden_dim=cfg.ffn_hidden_size)
        self.layer_id = layer_id
        self.layer_norm1 = torch.nn.LayerNorm(cfg.hidden_size, eps=cfg.layernorm_epsilon)
        self.layer_norm2 = torch.nn.LayerNorm(cfg.hidden_size, eps=cfg.layernorm_epsilon)

    def forward(self, x: torch.Tensor):
        h = x + self.self_attn.forward(self.layer_norm1(x))
        return h + self.mlp.forward(self.layer_norm2(h))


class NoTPTransformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.num_layers = cfg.num_layers
        self.layers = torch.nn.ModuleList()
        for layer_id in range(self.num_layers):
            self.layers.append(NoTPTransformerBlock(cfg, layer_id + 1))

    def forward(self, hidden_states):
        for layer in self.layers:
            hidden_states = layer(hidden_states)
        return hidden_states


class VitModel(nn.Module):
    def __init__(self, cfg, freeze_embed=False, freeze_pre_norm=False, num_patches=None, num_channels=3) -> None:
        super().__init__()
        self.embeddings = CLIPVisionEmbeddings(
            hidden_size=cfg.hidden_size, image_size=cfg.image_size, patch_size=cfg.patch_size,
            num_channels=num_channels, num_patches=num_patches,
        )
        if freeze_embed:
            for _, param in self.embeddings.named_parameters():
                param.requires_grad = False

        self.transformer = NoTPTransformer(cfg=cfg)

        if cfg.get("fp32norm", False):
            self.pre_layrnorm = LayerNormfp32(cfg.hidden_size, eps=cfg.get("pre_layernorm_epsilon", 1e-5))
        else:
            self.pre_layrnorm = torch.nn.LayerNorm(cfg.hidden_size, eps=cfg.get("pre_layernorm_epsilon", 1e-5))

        if freeze_pre_norm:
            for _, param in self.pre_layrnorm.named_parameters():
                param.requires_grad = False

    def forward(self, x, patch_embeds):
        x = self.embeddings(x, patch_embeds)
        hidden_states = self.pre_layrnorm(x)
        return self.transformer(hidden_states)


def build_clip(hidden_size, num_layers, num_heads, ffn_hidden_size, num_patches, num_channels=3):
    """官方 build_clip_l(): hidden 1024 / 24 层 / 16 头 / ffn 4096。这里的数值来自 config。"""
    cfg = AttrDict(
        num_layers=num_layers, hidden_size=hidden_size, num_heads=num_heads, num_attention_heads=num_heads,
        ffn_hidden_size=ffn_hidden_size, seq_length=256, max_position_embeddings=256,
        use_flash_attn=False, understand_projector_stride=2,
        hidden_dropout=0.0, attention_dropout=0.0, no_persist_layer_norm=False,
        layernorm_epsilon=1e-5, pre_layernorm_epsilon=1e-5,
        image_size=224, patch_size=14, recompute_list=[],
    )
    return VitModel(cfg=cfg, freeze_embed=False, freeze_pre_norm=False, num_patches=num_patches,
                    num_channels=num_channels)


# =========================================================================== #
# SAM 式编码器
# =========================================================================== #
def get_abs_pos_sam(abs_pos, tgt_hw):
    """abs_pos: (1, h, w, C); 目标网格 (H, W) 不一致时双三次插值 (官方只支持方形)。"""
    dtype = abs_pos.dtype
    if tuple(abs_pos.shape[1:3]) != tuple(tgt_hw):
        old = abs_pos.permute(0, 3, 1, 2).to(torch.float32)
        new = F.interpolate(old, size=tuple(tgt_hw), mode='bicubic', antialias=True, align_corners=False).to(dtype)
        return new.permute(0, 2, 3, 1)
    return abs_pos


class MLPBlock(nn.Module):
    def __init__(self, embedding_dim: int, mlp_dim: int, act: Type[nn.Module] = nn.GELU) -> None:
        super().__init__()
        self.lin1 = nn.Linear(embedding_dim, mlp_dim)
        self.lin2 = nn.Linear(mlp_dim, embedding_dim)
        self.act = act()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin2(self.act(self.lin1(x)))


class LayerNorm2d(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class ImageEncoderViT(nn.Module):
    def __init__(
        self, img_size=(1024, 1024), patch_size: int = 16, in_chans: int = 3,
        embed_dim: int = 768, depth: int = 12, num_heads: int = 12,
        mlp_ratio: float = 4.0, out_chans: int = 256, qkv_bias: bool = True,
        norm_layer: Type[nn.Module] = nn.LayerNorm, act_layer: Type[nn.Module] = nn.GELU,
        use_abs_pos: bool = True, use_rel_pos: bool = False, rel_pos_zero_init: bool = True,
        window_size: int = 0, global_attn_indexes: Tuple[int, ...] = (),
        downsample_channels: Tuple[int, int] = (512, 1024),
    ) -> None:
        super().__init__()
        if isinstance(img_size, int):
            img_size = (img_size, img_size)
        self.img_size = img_size
        grid = (img_size[0] // patch_size, img_size[1] // patch_size)
        self.patch_embed = PatchEmbed(
            kernel_size=(patch_size, patch_size), stride=(patch_size, patch_size),
            in_chans=in_chans, embed_dim=embed_dim,
        )
        self.pos_embed: Optional[nn.Parameter] = None
        if use_abs_pos:
            self.pos_embed = nn.Parameter(torch.zeros(1, grid[0], grid[1], embed_dim))

        self.blocks = nn.ModuleList()
        for i in range(depth):
            self.blocks.append(Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                norm_layer=norm_layer, act_layer=act_layer, use_rel_pos=use_rel_pos,
                rel_pos_zero_init=rel_pos_zero_init,
                window_size=window_size if i not in global_attn_indexes else 0,
                input_size=grid,
            ))

        self.neck = nn.Sequential(
            nn.Conv2d(embed_dim, out_chans, kernel_size=1, bias=False),
            LayerNorm2d(out_chans),
            nn.Conv2d(out_chans, out_chans, kernel_size=3, padding=1, bias=False),
            LayerNorm2d(out_chans),
        )
        self.net_2 = nn.Conv2d(out_chans, downsample_channels[0], kernel_size=3, stride=2, padding=1, bias=False)
        self.net_3 = nn.Conv2d(downsample_channels[0], downsample_channels[1], kernel_size=3, stride=2, padding=1,
                               bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        if self.pos_embed is not None:
            x = x + get_abs_pos_sam(self.pos_embed, x.shape[1:3])
        for blk in self.blocks:
            x = blk(x)
        x = self.neck(x.permute(0, 3, 1, 2))
        x2 = self.net_2(x)
        x3 = self.net_3(x2.clone())
        return x3


class Block(nn.Module):
    def __init__(
        self, dim: int, num_heads: int, mlp_ratio: float = 4.0, qkv_bias: bool = True,
        norm_layer: Type[nn.Module] = nn.LayerNorm, act_layer: Type[nn.Module] = nn.GELU,
        use_rel_pos: bool = False, rel_pos_zero_init: bool = True, window_size: int = 0,
        input_size: Optional[Tuple[int, int]] = None,
    ) -> None:
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, use_rel_pos=use_rel_pos,
            rel_pos_zero_init=rel_pos_zero_init,
            input_size=input_size if window_size == 0 else (window_size, window_size),
        )
        self.norm2 = norm_layer(dim)
        self.mlp = MLPBlock(embedding_dim=dim, mlp_dim=int(dim * mlp_ratio), act=act_layer)
        self.window_size = window_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.norm1(x)
        if self.window_size > 0:
            H, W = x.shape[1], x.shape[2]
            x, pad_hw = window_partition(x, self.window_size)
        x = self.attn(x)
        if self.window_size > 0:
            x = window_unpartition(x, self.window_size, pad_hw, (H, W))
        x = shortcut + x
        return x + self.mlp(self.norm2(x))


class Attention(nn.Module):
    def __init__(
        self, dim: int, num_heads: int = 8, qkv_bias: bool = True,
        use_rel_pos: bool = False, rel_pos_zero_init: bool = True,
        input_size: Optional[Tuple[int, int]] = None,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

        self.use_rel_pos = use_rel_pos
        if self.use_rel_pos:
            assert input_size is not None, "Input size must be provided if using relative positional encoding."
            self.rel_pos_h = nn.Parameter(torch.zeros(2 * input_size[0] - 1, head_dim))
            self.rel_pos_w = nn.Parameter(torch.zeros(2 * input_size[1] - 1, head_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W, _ = x.shape
        qkv = self.qkv(x).reshape(B, H * W, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.reshape(3, B * self.num_heads, H * W, -1).unbind(0)

        rel_h, rel_w = None, None
        if self.use_rel_pos:
            rel_h, rel_w = add_decomposed_rel_pos(q, self.rel_pos_h, self.rel_pos_w, (H, W), (H, W))

        q = q.reshape(B, self.num_heads, H * W, -1)
        k = k.reshape(B, self.num_heads, H * W, -1)
        v = v.reshape(B, self.num_heads, H * W, -1)

        if self.use_rel_pos:
            rel_h = rel_h.reshape(B, self.num_heads, rel_h.size(1), rel_h.size(2), rel_h.size(3))
            rel_w = rel_w.reshape(B, self.num_heads, rel_w.size(1), rel_w.size(2), rel_w.size(3))
            attn_bias = (rel_h + rel_w).reshape(B, self.num_heads, rel_h.size(2), rel_h.size(3) * rel_w.size(4))
            x = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias.to(q.dtype))
        else:
            x = torch.nn.functional.scaled_dot_product_attention(q, k, v)

        x = x.reshape(B, self.num_heads, H, W, -1).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)
        return self.proj(x)


def window_partition(x: torch.Tensor, window_size: int) -> Tuple[torch.Tensor, Tuple[int, int]]:
    B, H, W, C = x.shape
    pad_h = (window_size - H % window_size) % window_size
    pad_w = (window_size - W % window_size) % window_size
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
    Hp, Wp = H + pad_h, W + pad_w
    x = x.view(B, Hp // window_size, window_size, Wp // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows, (Hp, Wp)


def window_unpartition(windows: torch.Tensor, window_size: int,
                       pad_hw: Tuple[int, int], hw: Tuple[int, int]) -> torch.Tensor:
    Hp, Wp = pad_hw
    H, W = hw
    B = windows.shape[0] // (Hp * Wp // window_size // window_size)
    x = windows.view(B, Hp // window_size, Wp // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, Hp, Wp, -1)
    if Hp > H or Wp > W:
        x = x[:, :H, :W, :].contiguous()
    return x


def get_rel_pos(q_size: int, k_size: int, rel_pos: torch.Tensor) -> torch.Tensor:
    max_rel_dist = int(2 * max(q_size, k_size) - 1)
    if rel_pos.shape[0] != max_rel_dist:
        dtype = rel_pos.dtype
        rel_pos = rel_pos.to(torch.float32)
        rel_pos_resized = F.interpolate(
            rel_pos.reshape(1, rel_pos.shape[0], -1).permute(0, 2, 1), size=max_rel_dist, mode="linear",
        ).to(dtype)
        rel_pos_resized = rel_pos_resized.reshape(-1, max_rel_dist).permute(1, 0)
    else:
        rel_pos_resized = rel_pos

    q_coords = torch.arange(q_size, device=rel_pos.device)[:, None] * max(k_size / q_size, 1.0)
    k_coords = torch.arange(k_size, device=rel_pos.device)[None, :] * max(q_size / k_size, 1.0)
    relative_coords = (q_coords - k_coords) + (k_size - 1) * max(q_size / k_size, 1.0)
    return rel_pos_resized[relative_coords.long()]


def add_decomposed_rel_pos(q, rel_pos_h, rel_pos_w, q_size, k_size):
    q_h, q_w = q_size
    k_h, k_w = k_size
    Rh = get_rel_pos(q_h, k_h, rel_pos_h)
    Rw = get_rel_pos(q_w, k_w, rel_pos_w)

    B, _, dim = q.shape
    r_q = q.reshape(B, q_h, q_w, dim)
    rel_h = torch.einsum("bhwc,hkc->bhwk", r_q, Rh.to(r_q.dtype))
    rel_w = torch.einsum("bhwc,wkc->bhwk", r_q, Rw.to(r_q.dtype))
    rel_h = rel_h.unsqueeze(-1)
    rel_w = rel_w.unsqueeze(-2)
    rel_h = rel_h.reshape(B, q_h * q_w, k_h, 1)
    rel_w = rel_w.reshape(B, q_h * q_w, 1, k_w)
    return rel_h, rel_w


class PatchEmbed(nn.Module):
    def __init__(self, kernel_size=(16, 16), stride=(16, 16), padding=(0, 0),
                 in_chans: int = 3, embed_dim: int = 768) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=kernel_size, stride=stride, padding=padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).permute(0, 2, 3, 1)       # B C H W -> B H W C


def build_sam_vit(img_size, patch_size, embed_dim, depth, num_heads, global_attn_indexes,
                  window_size, out_chans, downsample_channels, in_chans=3):
    """官方 build_sam_vit_b(): 768 宽 / 12 层 / 12 头 / 全局层 [2,5,8,11] / window 14 / out_chans 256 / (512,1024)。"""
    return ImageEncoderViT(
        depth=depth, embed_dim=embed_dim, img_size=img_size, mlp_ratio=4, in_chans=in_chans,
        norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
        num_heads=num_heads, patch_size=patch_size, qkv_bias=True, use_rel_pos=True,
        global_attn_indexes=list(global_attn_indexes), window_size=window_size, out_chans=out_chans,
        downsample_channels=tuple(downsample_channels),
    )
