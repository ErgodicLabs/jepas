from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from cd_jepa.page_context import MAX_PANEL_REL_OFFSET, MAX_SIB_REL_OFFSET


@dataclass(frozen=True)
class PagePredictorConfig:
    vision_dim: int = 768
    sonar_dim: int = 1024
    panel_emb_dim: int = 0
    predictor_dim: int = 512
    predictor_layers: int = 6
    predictor_heads: int = 8
    dropout: float = 0.1
    sonar_scale: float = 0.005899203475564718


def encode_box_geom(box_norm: torch.Tensor) -> torch.Tensor:
    x1 = box_norm[..., 0:1]
    y1 = box_norm[..., 1:2]
    x2 = box_norm[..., 2:3]
    y2 = box_norm[..., 3:4]
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    w = x2 - x1
    h = y2 - y1
    return torch.cat([x1, y1, x2, y2, cx, cy, w, h], dim=-1)


class PageContextPredictor(nn.Module):
    """Cross-attention JEPA predictor over target patches, surrounding page panels, and siblings."""

    def __init__(self, config: PagePredictorConfig) -> None:
        super().__init__()
        self.config = config
        d = config.predictor_dim

        self.patch_proj = nn.Sequential(
            nn.LayerNorm(config.vision_dim),
            nn.Linear(config.vision_dim, d),
        )
        resolved_panel_dim = config.panel_emb_dim if config.panel_emb_dim > 0 else config.sonar_dim
        self.ctx_panel_proj = nn.Sequential(
            nn.LayerNorm(resolved_panel_dim),
            nn.Linear(resolved_panel_dim, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.sib_sonar_proj = nn.Sequential(
            nn.LayerNorm(config.sonar_dim),
            nn.Linear(config.sonar_dim, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.box_encoder = nn.Sequential(
            nn.Linear(8, d),
            nn.GELU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )
        self.sib_box_encoder = nn.Sequential(
            nn.Linear(8, d),
            nn.GELU(),
            nn.Linear(d, d),
        )

        # Learned token type, relative panel offset, panel mask state, and sibling order embeddings.
        self.token_type_emb = nn.Embedding(3, d)  # 0=target_patch, 1=page_panel, 2=sibling_bubble
        self.panel_rel_pos_emb = nn.Embedding(2 * MAX_PANEL_REL_OFFSET + 1, d)
        self.panel_state_emb = nn.Embedding(3, d)  # 0=pad, 1=masked_art, 2=unmasked
        self.sib_rel_order_emb = nn.Embedding(2 * MAX_SIB_REL_OFFSET + 1, d)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d,
            nhead=config.predictor_heads,
            dim_feedforward=d * 4,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=config.predictor_layers)
        self.out_head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, config.sonar_dim),
        )
        self.sonar_scale: torch.Tensor
        self.register_buffer(
            "sonar_scale",
            torch.tensor(config.sonar_scale, dtype=torch.float32),
        )

    def encode_context(
        self,
        patch_tokens: torch.Tensor,
        box_norm: torch.Tensor,
        ctx_panel_embs: torch.Tensor,
        ctx_panel_rel_pos: torch.Tensor,
        ctx_panel_state: torch.Tensor,
        ctx_panel_valid: torch.Tensor,
        sib_sonar_embs: torch.Tensor,
        sib_boxes: torch.Tensor,
        sib_rel_order: torch.Tensor,
        sib_valid: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = patch_tokens.shape[0]
        device = patch_tokens.device

        patch_mem = self.patch_proj(patch_tokens) + self.token_type_emb(
            torch.zeros(1, dtype=torch.long, device=device)
        ).view(1, 1, -1)
        patch_pad_mask = torch.zeros(
            (batch_size, patch_mem.shape[1]), dtype=torch.bool, device=device
        )

        ctx_mem = (
            self.ctx_panel_proj(ctx_panel_embs)
            + self.panel_rel_pos_emb(ctx_panel_rel_pos)
            + self.panel_state_emb(ctx_panel_state)
            + self.token_type_emb(torch.ones(1, dtype=torch.long, device=device)).view(1, 1, -1)
        )
        ctx_pad_mask = ~ctx_panel_valid

        sib_mem = (
            self.sib_sonar_proj(sib_sonar_embs)
            + self.sib_box_encoder(encode_box_geom(sib_boxes))
            + self.sib_rel_order_emb(sib_rel_order)
            + self.token_type_emb(torch.full((1,), 2, dtype=torch.long, device=device)).view(
                1, 1, -1
            )
        )
        sib_pad_mask = ~sib_valid

        memory = torch.cat([patch_mem, ctx_mem, sib_mem], dim=1)
        memory_key_padding_mask = torch.cat([patch_pad_mask, ctx_pad_mask, sib_pad_mask], dim=1)

        query = self.box_encoder(encode_box_geom(box_norm)).unsqueeze(1)
        return self.decoder(
            tgt=query,
            memory=memory,
            memory_key_padding_mask=memory_key_padding_mask,
        ).squeeze(1)

    def forward(
        self,
        patch_tokens: torch.Tensor,
        box_norm: torch.Tensor,
        ctx_panel_embs: torch.Tensor,
        ctx_panel_rel_pos: torch.Tensor,
        ctx_panel_state: torch.Tensor,
        ctx_panel_valid: torch.Tensor,
        sib_sonar_embs: torch.Tensor,
        sib_boxes: torch.Tensor,
        sib_rel_order: torch.Tensor,
        sib_valid: torch.Tensor,
    ) -> torch.Tensor:
        attended = self.encode_context(
            patch_tokens=patch_tokens,
            box_norm=box_norm,
            ctx_panel_embs=ctx_panel_embs,
            ctx_panel_rel_pos=ctx_panel_rel_pos,
            ctx_panel_state=ctx_panel_state,
            ctx_panel_valid=ctx_panel_valid,
            sib_sonar_embs=sib_sonar_embs,
            sib_boxes=sib_boxes,
            sib_rel_order=sib_rel_order,
            sib_valid=sib_valid,
        )
        return self.out_head(attended)

    def to_sonar_space(self, standardized_vec: torch.Tensor) -> torch.Tensor:
        return standardized_vec * self.sonar_scale

    def from_sonar_space(self, sonar_vec: torch.Tensor) -> torch.Tensor:
        return sonar_vec / self.sonar_scale


class DuplicateAwareInfoNCEQueue(nn.Module):
    """FIFO ring buffer of frozen SONAR targets for large-negative duplicate-aware InfoNCE."""

    def __init__(
        self,
        sonar_dim: int = 1024,
        queue_size: int = 4096,
        temperature: float = 0.07,
    ) -> None:
        super().__init__()
        self.queue_size = queue_size
        self.temperature = temperature
        self.queue_vecs: torch.Tensor
        self.queue_gids: torch.Tensor
        self.queue_ptr: torch.Tensor
        self.queue_filled: torch.Tensor
        self.register_buffer(
            "queue_vecs", torch.zeros((queue_size, sonar_dim), dtype=torch.float32)
        )
        self.register_buffer("queue_gids", torch.full((queue_size,), -1, dtype=torch.long))
        self.register_buffer("queue_ptr", torch.zeros((), dtype=torch.long))
        self.register_buffer("queue_filled", torch.zeros((), dtype=torch.long))

    def compute_loss(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
        text_group_ids: torch.Tensor | None = None,
        update_queue: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        norm_p = F.normalize(preds.float(), dim=-1)
        norm_t = F.normalize(targets.float(), dim=-1)
        batch_size = norm_p.shape[0]
        device = norm_p.device
        eye = torch.eye(batch_size, dtype=torch.bool, device=device)

        filled = int(self.queue_filled.item())
        if filled > 0:
            bank_t = torch.cat([norm_t, self.queue_vecs[:filled]], dim=0)
        else:
            bank_t = norm_t

        sim_p2t = norm_p @ bank_t.T  # (B, B + Q)
        if text_group_ids is not None:
            gids = text_group_ids.to(device=device)
            if filled > 0:
                bank_gids = torch.cat([gids, self.queue_gids[:filled]], dim=0)
            else:
                bank_gids = gids
            dup_p2t = gids.unsqueeze(1) == bank_gids.unsqueeze(0)
            dup_p2t[:, :batch_size] = dup_p2t[:, :batch_size] & ~eye
            dup_t2p = (gids.unsqueeze(0) == gids.unsqueeze(1)) & ~eye
        else:
            dup_p2t = torch.zeros_like(sim_p2t, dtype=torch.bool)
            dup_t2p = torch.zeros((batch_size, batch_size), dtype=torch.bool, device=device)

        labels = torch.arange(batch_size, device=device)
        logits_p2t = (sim_p2t / self.temperature).masked_fill(dup_p2t, float("-inf"))
        sim_batch = sim_p2t[:, :batch_size]
        logits_t2p = (sim_batch.T / self.temperature).masked_fill(dup_t2p, float("-inf"))
        loss = 0.5 * (F.cross_entropy(logits_p2t, labels) + F.cross_entropy(logits_t2p, labels))

        with torch.no_grad():
            pos_cos = float(sim_batch.diag().mean().item())
            neg_mask = dup_p2t.clone()
            neg_mask[:, :batch_size] = neg_mask[:, :batch_size] | eye
            neg_sim = sim_p2t.masked_fill(neg_mask, -2.0)
            hard_neg_cos = float(neg_sim.max(dim=1).values.mean().item())
            masked_negs = float(dup_p2t.sum().item())

        if update_queue and self.queue_size > 0:
            self.enqueue(norm_t.detach(), text_group_ids)

        return loss, {
            "infonce_pos_cos": pos_cos,
            "infonce_hard_neg_cos": hard_neg_cos,
            "infonce_masked_negs": masked_negs,
            "queue_fill": float(filled),
        }

    @torch.no_grad()
    def enqueue(
        self,
        norm_targets: torch.Tensor,
        text_group_ids: torch.Tensor | None = None,
    ) -> None:
        batch_size = norm_targets.shape[0]
        device = self.queue_vecs.device
        vecs = norm_targets.to(device=device, dtype=torch.float32)
        gids = (
            text_group_ids.to(device=device, dtype=torch.long)
            if text_group_ids is not None
            else torch.full((batch_size,), -1, dtype=torch.long, device=device)
        )

        if batch_size >= self.queue_size:
            self.queue_vecs.copy_(vecs[-self.queue_size :])
            self.queue_gids.copy_(gids[-self.queue_size :])
            self.queue_ptr.zero_()
            self.queue_filled.fill_(self.queue_size)
            return

        ptr = int(self.queue_ptr.item())
        end = ptr + batch_size
        if end <= self.queue_size:
            self.queue_vecs[ptr:end].copy_(vecs)
            self.queue_gids[ptr:end].copy_(gids)
        else:
            first = self.queue_size - ptr
            self.queue_vecs[ptr:].copy_(vecs[:first])
            self.queue_gids[ptr:].copy_(gids[:first])
            rem = batch_size - first
            self.queue_vecs[:rem].copy_(vecs[first:])
            self.queue_gids[:rem].copy_(gids[first:])

        self.queue_ptr.fill_(end % self.queue_size)
        self.queue_filled.fill_(min(self.queue_size, int(self.queue_filled.item()) + batch_size))
