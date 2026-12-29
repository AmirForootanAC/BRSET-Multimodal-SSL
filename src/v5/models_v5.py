import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class VisionEncoderV5(nn.Module):
    def __init__(self, embed_dim: int = 256, pretrained: bool = True):
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        resnet = models.resnet50(weights=weights)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        self.backbone_dim = resnet.fc.in_features  # 2048

        self.projection_head = nn.Sequential(
            nn.Linear(self.backbone_dim, self.backbone_dim),
            nn.BatchNorm1d(self.backbone_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.backbone_dim, embed_dim),
        )

    def forward_with_backbone(self, x):
        feat = torch.flatten(self.backbone(x), 1)
        emb = F.normalize(self.projection_head(feat), p=2, dim=1)
        return emb, feat

    def forward(self, x):
        emb, _ = self.forward_with_backbone(x)
        return emb


class FTTransformerEncoderV5(nn.Module):
    def __init__(self, num_features: int = 7, token_dim: int = 64, num_layers: int = 2, nhead: int = 4, embed_dim: int = 256):
        super().__init__()
        self.num_features = num_features
        self.feature_embeddings = nn.Parameter(torch.randn(num_features, token_dim) * 0.02)
        self.feature_biases = nn.Parameter(torch.zeros(num_features, token_dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, token_dim) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=nhead,
            dim_feedforward=token_dim * 4,
            dropout=0.1,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.projection_head = nn.Sequential(
            nn.Linear(token_dim, token_dim),
            nn.BatchNorm1d(token_dim),
            nn.ReLU(inplace=True),
            nn.Linear(token_dim, embed_dim),
        )

    def forward(self, x, mask):
        B = x.size(0)
        tokens = x.unsqueeze(-1) * self.feature_embeddings.unsqueeze(0) + self.feature_biases.unsqueeze(0)
        tokens = tokens * mask.unsqueeze(-1)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat((cls_tokens, tokens), dim=1)

        padding_mask = mask < 0.5
        cls_padding = torch.zeros(B, 1, dtype=torch.bool, device=x.device)
        key_padding_mask = torch.cat((cls_padding, padding_mask), dim=1)

        transformed = self.transformer(tokens, src_key_padding_mask=key_padding_mask)
        emb = F.normalize(self.projection_head(transformed[:, 0, :]), p=2, dim=1)
        return emb


class BRSETMultimodalSSLV5(nn.Module):
    def __init__(self, embed_dim=256, num_tabular_features=7, token_dim=64, tab_num_layers=2, tab_nhead=4, pretrained_vision=True):
        super().__init__()
        self.vision_encoder = VisionEncoderV5(embed_dim=embed_dim, pretrained=pretrained_vision)
        self.tabular_encoder = FTTransformerEncoderV5(
            num_features=num_tabular_features,
            token_dim=token_dim,
            num_layers=tab_num_layers,
            nhead=tab_nhead,
            embed_dim=embed_dim,
        )

    def forward(self, images, tabular_data, masks):
        return self.vision_encoder(images), self.tabular_encoder(tabular_data, masks)

    def forward_with_backbone(self, images, tabular_data, masks):
        img_emb, backbone_feat = self.vision_encoder.forward_with_backbone(images)
        tab_emb = self.tabular_encoder(tabular_data, masks)
        return img_emb, tab_emb, backbone_feat


class MetaFusionBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.W_img_to_tab = nn.Linear(dim, dim)
        self.W_tab_to_img = nn.Linear(dim, dim)
        self.norm_img = nn.LayerNorm(dim)
        self.norm_tab = nn.LayerNorm(dim)

    def forward(self, img_emb, tab_emb):
        img_corr = img_emb * torch.tanh(img_emb * self.W_tab_to_img(tab_emb))
        tab_corr = tab_emb * torch.tanh(tab_emb * self.W_img_to_tab(img_emb))
        return self.norm_img(img_emb + img_corr), self.norm_tab(tab_emb + tab_corr)


class CrossModalAttentionBlock(nn.Module):
    def __init__(self, embed_dim: int = 256, num_vis_tokens: int = 8, num_heads: int = 4, dropout: float = 0.20):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_vis_tokens = num_vis_tokens

        self.vis_tokenizer = nn.Sequential(
            nn.Linear(2048, num_vis_tokens * embed_dim),
            nn.LayerNorm(num_vis_tokens * embed_dim),
            nn.GELU(),
        )
        self.token_pos_emb = nn.Parameter(torch.randn(1, num_vis_tokens, embed_dim) * 0.02)
        self.mm_to_vis_attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm_q = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)
        self.norm_out = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
        )

    def forward(self, img_emb, tab_emb, backbone_feat):
        B = img_emb.size(0)
        vis_tokens = self.vis_tokenizer(backbone_feat).view(B, self.num_vis_tokens, self.embed_dim)
        vis_tokens = self.norm_kv(vis_tokens + self.token_pos_emb)
        queries = self.norm_q(torch.stack([img_emb, tab_emb], dim=1))
        attn_out, _ = self.mm_to_vis_attn(query=queries, key=vis_tokens, value=vis_tokens)
        queries = self.norm_out(queries + attn_out + self.ffn(queries + attn_out))
        return queries[:, 0, :], queries[:, 1, :], vis_tokens.mean(dim=1)


class BRSETClassifierV5(nn.Module):
    """
    Mask-aware gated residual multimodal classifier:
      logits = vis_logits + I(mask_sum > 0) * tanh(alpha) * mm_logits
    - Non-zero warm init (gate_init=0.20) avoids step-1 gradient starvation on mm_head.
    - Hard mask fallback guarantees zero degradation when 100% of clinical inputs are absent.
    """

    def __init__(self, config: dict, fusion_mode: str = "full", pretrained_vision: bool = True):
        super().__init__()
        self.fusion_mode = fusion_mode
        embed_dim = int(config["model"]["embed_dim"])
        num_tab = int(config["dataset"]["num_tabular_features"])
        token_dim = int(config["model"].get("token_dim", 64))
        tab_layers = int(config["model"].get("tab_num_layers", 2))
        tab_heads = int(config["model"].get("tab_nhead", 4))
        num_classes = int(config["task"]["num_classes"])
        hidden_dim = int(config["fusion"].get("hidden_dim", 384))
        dropout_rate = float(config["fusion"].get("dropout_rate", 0.25))
        vis_head_drop = float(config["fusion"].get("visual_head_dropout", 0.10))
        gate_init = float(config["fusion"].get("gate_init", 0.20))

        self.ssl_base = BRSETMultimodalSSLV5(
            embed_dim=embed_dim,
            num_tabular_features=num_tab,
            token_dim=token_dim,
            tab_num_layers=tab_layers,
            tab_nhead=tab_heads,
            pretrained_vision=pretrained_vision,
        )

        if self.fusion_mode == "full":
            self.meta_fusion = MetaFusionBlock(dim=embed_dim)
            self.cross_attn = CrossModalAttentionBlock(
                embed_dim=embed_dim, num_vis_tokens=8, num_heads=4, dropout=dropout_rate * 0.8
            )
            self.visual_residual_head = nn.Sequential(
                nn.Dropout(vis_head_drop),
                nn.Linear(2048, num_classes),
            )
            self.multimodal_head = nn.Sequential(
                nn.Linear(embed_dim * 3, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout_rate),
                nn.Linear(hidden_dim, num_classes),
            )
            self.multimodal_alpha = nn.Parameter(torch.full((1, num_classes), gate_init))
        elif self.fusion_mode == "simple_concat":
            self.concat_head = nn.Sequential(
                nn.LayerNorm(2048 + embed_dim),
                nn.Linear(2048 + embed_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout_rate),
                nn.Linear(hidden_dim, num_classes),
            )
        else:
            raise ValueError(f"Unsupported fusion_mode: {fusion_mode}")

    def load_ssl_weights(self, checkpoint_path: str, device):
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"SSL V5 checkpoint not found: {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=device)
        state_dict = ckpt.get("model_state_dict", ckpt)
        missing, unexpected = self.ssl_base.load_state_dict(state_dict, strict=False)
        print(f"✅ Loaded SSL V5 weights from {os.path.basename(checkpoint_path)} | Missing: {len(missing)}, Unexpected: {len(unexpected)}")

    def forward_detailed(self, images, tabular_data, masks):
        img_emb, tab_emb, backbone_feat = self.ssl_base.forward_with_backbone(images, tabular_data, masks)
        if self.fusion_mode == "full":
            new_img, new_tab = self.meta_fusion(img_emb, tab_emb)
            enr_img, enr_tab, vis_ctx = self.cross_attn(new_img, new_tab, backbone_feat)
            fused = torch.cat((enr_img, enr_tab, vis_ctx), dim=1)
            mm_logits = self.multimodal_head(fused)
            vis_logits = self.visual_residual_head(backbone_feat)
            gate = torch.tanh(self.multimodal_alpha)
            has_any_clinical = (masks.sum(dim=1, keepdim=True) > 0.5).to(logits_dtype := vis_logits.dtype)
            logits = vis_logits + has_any_clinical * gate * mm_logits
            return logits, vis_logits, mm_logits, gate
        else:
            fused = torch.cat((backbone_feat, tab_emb), dim=1)
            return self.concat_head(fused), None, None, None

    def forward(self, images, tabular_data, masks):
        logits, _, _, _ = self.forward_detailed(images, tabular_data, masks)
        return logits


class ImageOnlyResNet50V5(nn.Module):
    def __init__(self, num_classes: int = 3, dropout: float = 0.10, pretrained: bool = True):
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        resnet = models.resnet50(weights=weights)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(resnet.fc.in_features, num_classes))

    def forward(self, images, tabular_data=None, masks=None):
        return self.head(torch.flatten(self.backbone(images), 1))


class TabularOnlyFTTransformerV5(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        embed_dim = int(config["model"]["embed_dim"])
        num_tab = int(config["dataset"]["num_tabular_features"])
        token_dim = int(config["model"].get("token_dim", 64))
        tab_layers = int(config["model"].get("tab_num_layers", 2))
        tab_heads = int(config["model"].get("tab_nhead", 4))
        hidden_dim = int(config["fusion"].get("hidden_dim", 384))
        dropout_rate = float(config["fusion"].get("dropout_rate", 0.25))
        num_classes = int(config["task"]["num_classes"])

        self.tabular_encoder = FTTransformerEncoderV5(
            num_features=num_tab, token_dim=token_dim, num_layers=tab_layers, nhead=tab_heads, embed_dim=embed_dim
        )
        self.head = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, images, tabular_data, masks):
        return self.head(self.tabular_encoder(tabular_data, masks))