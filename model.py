"""
model.py —— 缩小版 DeepSeek-OCR, 组装方式与官方 modeling_deepseekocr.py 一致:

  DeepseekOCRModel(DeepseekV2Model)  : 在语言模型上挂 sam_model / vision_model / projector / image_newline / view_seperator
  DeepseekOCRForCausalLM             : model + lm_head (不共享权重)

序列 (decoder-only, 全程因果注意力):  [<image> x N] [BOS] [LaTeX tokens] [EOS]
  * <image> 占位符位置的 embedding 被视觉特征替换 (官方 masked_scatter_)
  * 视觉特征 = projector( cat[ CLIP(SAM 特征 作为 patch_embeds)[1:], SAM 特征 ] ),
    每一行末尾加 image_newline, 最后加 view_seperator   (官方单视图 global-view 分支)
参数名与官方一致: model.sam_model / model.vision_model / model.projector / model.image_newline /
model.view_seperator / model.embed_tokens / model.layers.N... / model.norm / lm_head
"""
import torch
import torch.nn as nn

from config import Config
from deepencoder import AttrDict, MlpProjector, build_clip, build_sam_vit
from deepseekv2 import DeepseekV2Config, DeepseekV2Model

cfg = Config()


def make_lm_config(vocab_size: int, light: bool) -> DeepseekV2Config:
    return DeepseekV2Config(
        vocab_size=vocab_size,
        hidden_size=cfg.hidden_size,
        intermediate_size=cfg.intermediate_size,
        moe_intermediate_size=cfg.moe_intermediate_size,
        num_hidden_layers=cfg.light_hidden_layers if light else cfg.num_hidden_layers,
        num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_attention_heads,
        n_shared_experts=None if light else cfg.n_shared_experts,
        n_routed_experts=None if light else cfg.n_routed_experts,      # None -> 全稠密
        num_experts_per_tok=cfg.num_experts_per_tok,
        first_k_dense_replace=cfg.first_k_dense_replace,
        pad_token_id=None,
    )


VISION_PREFIXES = ("sam_model.", "vision_model.", "projector.")
VISION_PARAMS = ("image_newline", "view_seperator")


class DeepseekOCRModel(DeepseekV2Model):
    def __init__(self, config: DeepseekV2Config):
        super().__init__(config)
        th, tw = cfg.token_hw()
        clip_width = cfg.sam_downsample_channels[1]            # CLIP 直接吃 SAM 的输出, 宽度必须一致

        self.sam_model = build_sam_vit(
            img_size=tuple(cfg.image_size), patch_size=cfg.patch_size, embed_dim=cfg.sam_embed_dim,
            depth=cfg.sam_depth, num_heads=cfg.sam_heads, global_attn_indexes=cfg.sam_global_attn_indexes,
            window_size=cfg.sam_window, out_chans=cfg.sam_out_chans,
            downsample_channels=cfg.sam_downsample_channels, in_chans=cfg.in_channels,
        )
        self.vision_model = build_clip(
            hidden_size=clip_width, num_layers=cfg.clip_layers, num_heads=cfg.clip_heads,
            ffn_hidden_size=cfg.clip_ffn, num_patches=th * tw, num_channels=cfg.in_channels,
        )
        self.projector = MlpProjector(AttrDict(
            projector_type="linear", input_dim=2 * clip_width, n_embed=config.hidden_size))

        embed_std = 1 / torch.sqrt(torch.tensor(config.hidden_size, dtype=torch.float32))
        self.image_newline = nn.Parameter(torch.randn(config.hidden_size) * embed_std)
        self.view_seperator = nn.Parameter(torch.randn(config.hidden_size) * embed_std)

    def init_weights(self):
        super().init_weights()                                 # Linear / Embedding: N(0, 0.02)
        if self.sam_model.pos_embed is not None:
            nn.init.trunc_normal_(self.sam_model.pos_embed, std=0.02)
        nn.init.normal_(self.vision_model.embeddings.class_embedding, std=0.02)

    def encode_images(self, images):
        """images: (B, in_channels, H, W) -> (B, N, hidden), N = th*(tw+1)+1"""
        if images.dim() != 4 or images.size(1) != cfg.in_channels:
            raise ValueError(f"模型输入应为 (B, {cfg.in_channels}, H, W) 的灰度图, 实际 {tuple(images.shape)}; "
                             f"彩色图请先转成灰度 (config.in_channels={cfg.in_channels})")
        f1 = self.sam_model(images)                            # (B, C, th, tw)
        f2 = self.vision_model(images, f1)                     # (B, 1 + th*tw, C)   CLIP 吃 SAM 特征
        feats = torch.cat((f2[:, 1:], f1.flatten(2).permute(0, 2, 1)), dim=-1)     # (B, th*tw, 2C)
        z = self.projector(feats)                              # (B, th*tw, hidden)
        B, _, D = z.shape
        th, tw = f1.shape[-2:]
        z = z.view(B, th, tw, D)
        newline = self.image_newline.to(z.dtype).view(1, 1, 1, D).expand(B, th, 1, D)
        z = torch.cat([z, newline], dim=2).reshape(B, th * (tw + 1), D)
        sep = self.view_seperator.to(z.dtype).view(1, 1, D).expand(B, 1, D)
        return torch.cat([z, sep], dim=1)

    def forward(self, input_ids=None, images=None, images_seq_mask=None, inputs_embeds=None,
                past_key_values=None, use_cache=False):
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if images is not None and past_key_values is None:
            img = self.encode_images(images)
            inputs_embeds = inputs_embeds.masked_scatter(
                images_seq_mask.unsqueeze(-1), img.reshape(-1, img.size(-1)).to(inputs_embeds.dtype))
        return super().forward(inputs_embeds=inputs_embeds, past_key_values=past_key_values, use_cache=use_cache)

    # ---- 阶段 1 -> 阶段 2 传递"编码器" (SAM + CLIP + 投影器 + 两个特殊向量) ----
    def vision_state_dict(self):
        return {k: v for k, v in self.state_dict().items()
                if k.startswith(VISION_PREFIXES) or k in VISION_PARAMS}

    def load_vision_state_dict(self, sd):
        own = set(self.vision_state_dict().keys())
        if set(sd.keys()) != own:
            raise ValueError(f"编码器权重键不匹配: 多出 {sorted(set(sd) - own)[:5]}, 缺少 {sorted(own - set(sd))[:5]}")
        self.load_state_dict(sd, strict=False)

    def vision_parameters(self):
        return [p for n, p in self.named_parameters() if n.startswith(VISION_PREFIXES) or n in VISION_PARAMS]


class DeepseekOCRForCausalLM(nn.Module):
    """vocab_size = 分词器词表 + 1; 最后一行留给 <image> 占位符。"""

    def __init__(self, vocab_size: int, light: bool = False):
        super().__init__()
        self.light = light
        self.vocab_size = vocab_size
        self.image_token_id = vocab_size - 1
        config = make_lm_config(vocab_size, light)
        self.model = DeepseekOCRModel(config)
        self.lm_head = nn.Linear(config.hidden_size, vocab_size, bias=False)
        self.model.init_weights()
        self.lm_head.weight.data.normal_(mean=0.0, std=config.initializer_range)

    def forward(self, input_ids, images, images_seq_mask):
        hidden, _ = self.model(input_ids=input_ids, images=images, images_seq_mask=images_seq_mask)
        return self.lm_head(hidden).float()

    @torch.no_grad()
    def generate(self, images, bos_id, eos_id, pad_id, max_new_tokens=None):
        """批量贪心解码 + KV 缓存; 返回 (B, T) token id (不含 BOS, EOS 之后补 PAD)。"""
        max_new_tokens = max_new_tokens or (cfg.max_seq_len - 1)
        was_training = self.training
        self.eval()
        B, dev, N = images.size(0), images.device, cfg.n_image_tokens()
        ids = torch.full((B, N + 1), self.image_token_id, dtype=torch.long, device=dev)
        ids[:, -1] = bos_id
        mask = torch.zeros_like(ids, dtype=torch.bool)
        mask[:, :N] = True
        hidden, past = self.model(input_ids=ids, images=images, images_seq_mask=mask, use_cache=True)
        nxt = self.lm_head(hidden[:, -1]).argmax(-1)
        finished = torch.zeros(B, dtype=torch.bool, device=dev)
        out = []
        for _ in range(max_new_tokens):
            nxt = nxt.masked_fill(finished, pad_id)
            out.append(nxt)
            finished = finished | (nxt == eos_id)
            if finished.all():
                break
            hidden, past = self.model(input_ids=nxt[:, None], past_key_values=past, use_cache=True)
            nxt = self.lm_head(hidden[:, -1]).argmax(-1)
        self.train(was_training)
        return torch.stack(out, dim=1)

    def count_parameters(self, verbose=True):
        m = self.model
        n = lambda mod: sum(p.numel() for p in mod.parameters())
        total = sum(p.numel() for p in self.parameters())
        if verbose:
            tag = "light LM (阶段1, 之后丢弃)" if self.light else "full"
            print(f"Total params [{tag}]: {total / 1e6:.2f}M")
            print(f"  SAM:        {n(m.sam_model) / 1e6:.2f}M")
            print(f"  CLIP:       {n(m.vision_model) / 1e6:.2f}M")
            print(f"  Projector:  {n(m.projector) / 1e6:.2f}M")
            print(f"  LM layers:  {n(m.layers) / 1e6:.2f}M   embed {n(m.embed_tokens) / 1e6:.2f}M   "
                  f"lm_head {n(self.lm_head) / 1e6:.2f}M (vocab={self.vocab_size})")
        return total

    def active_params_per_token(self):
        """MoE 每个 token 只激活 top-k 个路由专家: 激活参数 = 总参数 - 未被选中的路由专家参数。"""
        total = sum(p.numel() for p in self.parameters())
        inactive = 0
        for layer in self.model.layers:
            mlp = layer.mlp
            if hasattr(mlp, "experts"):
                per_expert = sum(p.numel() for p in mlp.experts[0].parameters())
                inactive += per_expert * (len(mlp.experts) - mlp.num_experts_per_tok)
        return total - inactive

    def assert_param_budget(self):
        total = sum(p.numel() for p in self.parameters())
        if total > cfg.max_params:
            raise ValueError(f"参数量 {total / 1e6:.2f}M 超过预算 {cfg.max_params / 1e6:.0f}M, 请在 config.py 里缩小规模")
