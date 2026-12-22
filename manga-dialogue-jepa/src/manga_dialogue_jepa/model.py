"""Box-conditioned latent predictor on top of DINOv2 patch tokens."""

import torch
import torch.nn.functional as F
from torch import nn
from transformers import Dinov2Model

CONTEXT_ENCODER = "facebook/dinov2-small"
CONTEXT_ENCODER_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"


class DialoguePredictor(nn.Module):
    def __init__(self, dim: int = 384, depth: int = 4, heads: int = 6) -> None:
        super().__init__()
        self.encoder = Dinov2Model.from_pretrained(
            CONTEXT_ENCODER, revision=CONTEXT_ENCODER_REVISION
        )
        self.box_mlp = nn.Sequential(nn.Linear(4, dim), nn.GELU(), nn.Linear(dim, dim))
        layer = nn.TransformerDecoderLayer(
            dim, heads, 4 * dim, dropout=0.1, batch_first=True, norm_first=True
        )
        self.predictor = nn.TransformerDecoder(layer, depth)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))

    def forward(self, pixels: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
        tokens = self.encoder(pixel_values=pixels).last_hidden_state
        query = self.box_mlp(boxes)[:, None]
        out = self.predictor(query, tokens)[:, 0]
        return F.normalize(self.head(out).float(), dim=-1)
