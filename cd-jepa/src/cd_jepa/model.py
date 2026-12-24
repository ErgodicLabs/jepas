import copy
from dataclasses import dataclass

import torch
import torch.nn as nn
from transformers import AutoModel

DEFAULT_VISION_BACKBONE = "google/siglip2-base-patch16-384"
DEFAULT_SONAR_DIM = 1024
DEFAULT_SONAR_SCALE = 0.005892742425203323


@dataclass(frozen=True)
class CDJepaConfig:
    vision_model_id: str = DEFAULT_VISION_BACKBONE
    sonar_dim: int = DEFAULT_SONAR_DIM
    visual_dim: int = 0
    dual_pool: bool = False
    predictor_dim: int = 512
    predictor_layers: int = 4
    predictor_heads: int = 8
    dropout: float = 0.1
    sonar_scale: float = DEFAULT_SONAR_SCALE


class PatchAttentionPool(nn.Module):
    """Learned single-query multi-head attention pooler over ViT patch tokens."""

    def __init__(self, dim: int, num_heads: int = 8) -> None:
        super().__init__()
        heads = num_heads if dim % num_heads == 0 else 1
        self.norm = nn.LayerNorm(dim)
        self.query = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=heads, batch_first=True)
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        kv = self.norm(patch_tokens)
        q = self.query.expand(patch_tokens.shape[0], -1, -1)
        pooled, _ = self.attn(query=q, key=kv, value=kv, need_weights=False)
        return self.out_norm(pooled.squeeze(1))


def build_dual_pool_head(vision_model: nn.Module, vision_dim: int) -> nn.Module:
    """Clone pretrained SigLIP2 attention pooler when present so OCR/visual priors stay intact."""
    pretrained_head = getattr(vision_model, "head", None)
    if isinstance(pretrained_head, nn.Module):
        cloned = copy.deepcopy(pretrained_head)
        for param in cloned.parameters():
            param.requires_grad = True
        return cloned
    return PatchAttentionPool(vision_dim)


class DialoguePredictor(nn.Module):
    def __init__(
        self,
        vision_dim: int,
        sonar_dim: int,
        predictor_dim: int,
        num_layers: int,
        num_heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.patch_proj = nn.Sequential(
            nn.LayerNorm(vision_dim),
            nn.Linear(vision_dim, predictor_dim),
        )
        self.box_encoder = nn.Sequential(
            nn.Linear(8, predictor_dim),
            nn.GELU(),
            nn.Linear(predictor_dim, predictor_dim),
            nn.LayerNorm(predictor_dim),
        )
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=predictor_dim,
            nhead=num_heads,
            dim_feedforward=predictor_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.out_head = nn.Sequential(
            nn.LayerNorm(predictor_dim),
            nn.Linear(predictor_dim, sonar_dim),
        )

    def encode_box_features(self, box_norm: torch.Tensor) -> torch.Tensor:
        x1 = box_norm[:, 0:1]
        y1 = box_norm[:, 1:2]
        x2 = box_norm[:, 2:3]
        y2 = box_norm[:, 3:4]
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        w = x2 - x1
        h = y2 - y1
        return torch.cat([x1, y1, x2, y2, cx, cy, w, h], dim=-1)

    def forward(self, patch_tokens: torch.Tensor, box_norm: torch.Tensor) -> torch.Tensor:
        memory = self.patch_proj(patch_tokens)
        query = self.box_encoder(self.encode_box_features(box_norm)).unsqueeze(1)
        attended = self.decoder(tgt=query, memory=memory).squeeze(1)
        return self.out_head(attended)


class CDJepaModel(nn.Module):
    def __init__(
        self,
        config: CDJepaConfig,
        vision_backbone: nn.Module | None = None,
        vision_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        if vision_backbone is None:
            full_model = AutoModel.from_pretrained(config.vision_model_id)
            self.vision_model: nn.Module = full_model.vision_model
            resolved_vision_dim = int(full_model.config.vision_config.hidden_size)
        else:
            if vision_dim is None:
                raise ValueError("vision_dim is required when passing a custom vision_backbone")
            self.vision_model = vision_backbone
            resolved_vision_dim = vision_dim

        self.vision_dim = resolved_vision_dim
        self.sonar_pool: nn.Module | None = (
            build_dual_pool_head(self.vision_model, resolved_vision_dim)
            if config.dual_pool
            else None
        )
        self.visual_pool: nn.Module | None = (
            build_dual_pool_head(self.vision_model, resolved_vision_dim)
            if (config.dual_pool and config.visual_dim > 0)
            else None
        )
        self.panel_proj = nn.Sequential(
            nn.LayerNorm(resolved_vision_dim),
            nn.Linear(resolved_vision_dim, config.sonar_dim),
            nn.GELU(),
            nn.Linear(config.sonar_dim, config.sonar_dim),
        )
        self.visual_proj: nn.Module | None
        if config.visual_dim > 0:
            self.visual_proj = nn.Sequential(
                nn.LayerNorm(resolved_vision_dim),
                nn.Linear(resolved_vision_dim, config.visual_dim),
                nn.GELU(),
                nn.Linear(config.visual_dim, config.visual_dim),
            )
        else:
            self.visual_proj = None
        self.predictor = DialoguePredictor(
            vision_dim=resolved_vision_dim,
            sonar_dim=config.sonar_dim,
            predictor_dim=config.predictor_dim,
            num_layers=config.predictor_layers,
            num_heads=config.predictor_heads,
            dropout=config.dropout,
        )
        self.sonar_scale: torch.Tensor
        self.register_buffer(
            "sonar_scale",
            torch.tensor(config.sonar_scale, dtype=torch.float32),
        )

    def is_direct_sum(self) -> bool:
        return self.config.visual_dim > 0

    def split_panel_emb(self, panel_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.config.visual_dim > 0:
            d_v = self.config.visual_dim
            return panel_emb[:, :d_v], panel_emb[:, d_v:]
        return panel_emb, panel_emb

    def embed_sonar_in_panel_space(self, sonar_std: torch.Tensor) -> torch.Tensor:
        if self.config.visual_dim > 0:
            zeros = torch.zeros(
                (sonar_std.shape[0], self.config.visual_dim),
                device=sonar_std.device,
                dtype=sonar_std.dtype,
            )
            return torch.cat([zeros, sonar_std], dim=-1)
        return sonar_std

    def encode_panel(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = self.vision_model(pixel_values=pixel_values)
        patch_tokens: torch.Tensor = outputs.last_hidden_state
        pooled: torch.Tensor = outputs.pooler_output
        sonar_in = self.sonar_pool(patch_tokens) if self.sonar_pool is not None else pooled
        sonar_emb: torch.Tensor = self.panel_proj(sonar_in)
        if self.visual_proj is not None:
            vis_in = self.visual_pool(patch_tokens) if self.visual_pool is not None else pooled
            vis_emb: torch.Tensor = self.visual_proj(vis_in)
            panel_emb = torch.cat([vis_emb, sonar_emb], dim=-1)
        else:
            panel_emb = sonar_emb
        return panel_emb, patch_tokens

    def predict_dialogue(
        self,
        patch_tokens: torch.Tensor,
        box_norm: torch.Tensor,
    ) -> torch.Tensor:
        return self.predictor(patch_tokens, box_norm)

    def set_backbone_trainable(self, trainable: bool) -> None:
        for param in self.vision_model.parameters():
            param.requires_grad = trainable

    def to_sonar_space(self, standardized_vec: torch.Tensor) -> torch.Tensor:
        return standardized_vec * self.sonar_scale

    def from_sonar_space(self, sonar_vec: torch.Tensor) -> torch.Tensor:
        return sonar_vec / self.sonar_scale
