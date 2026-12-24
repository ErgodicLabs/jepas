import math
from dataclasses import dataclass

import torch
import torch.nn as nn

from cd_jepa.page_context import MAX_PANEL_REL_OFFSET, MAX_SIB_REL_OFFSET
from cd_jepa.page_model import encode_box_geom

DEFAULT_LLM_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
DEFAULT_LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj")
DEFAULT_DIALOGUE_PROMPT = "Write the comic speech bubble dialogue:\n"


@dataclass(frozen=True)
class JepaLlmConfig:
    llm_model_id: str = DEFAULT_LLM_MODEL_ID
    vision_dim: int = 768
    sonar_dim: int = 1024
    # Width of the cached page-panel embeddings; 0 means sonar_dim (v7 direct-sum uses 1792).
    panel_emb_dim: int = 0
    bridge_dim: int = 512
    llm_dim: int = 2560
    num_visual_queries: int = 16
    resampler_layers: int = 2
    resampler_heads: int = 8
    dropout: float = 0.1
    sonar_scale: float = 0.005899203475564718
    patch_pool: int = 2
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_dropout: float = 0.05
    prompt_text: str = DEFAULT_DIALOGUE_PROMPT


class LoRALinear(nn.Module):
    """Lightweight low-rank adapter wrapping a frozen nn.Linear layer."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.scale = alpha / float(rank)
        self.dropout = nn.Dropout(dropout)
        dtype = base.weight.dtype
        device = base.weight.device
        self.lora_a = nn.Parameter(
            torch.empty((rank, base.in_features), dtype=dtype, device=device)
        )
        self.lora_b = nn.Parameter(
            torch.zeros((base.out_features, rank), dtype=dtype, device=device)
        )
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = (self.dropout(x) @ self.lora_a.T) @ self.lora_b.T
        return out + delta * self.scale


def inject_lora_adapters(
    module: nn.Module,
    target_names: tuple[str, ...] = DEFAULT_LORA_TARGETS,
    rank: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
) -> int:
    """Replace matching nn.Linear submodules with LoRALinear wrappers and return count."""
    if rank <= 0:
        return 0
    replaced = 0
    for child_name, child in list(module.named_children()):
        if child_name in target_names and isinstance(child, nn.Linear):
            setattr(module, child_name, LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout))
            replaced += 1
        else:
            replaced += inject_lora_adapters(
                child, target_names=target_names, rank=rank, alpha=alpha, dropout=dropout
            )
    return replaced


class JepaPrefixProjector(nn.Module):
    """Maps frozen homomorphic CD-JEPA visual + page-context latents into LLM prefix tokens."""

    def __init__(self, config: JepaLlmConfig) -> None:
        super().__init__()
        self.config = config
        d = config.bridge_dim
        llm_d = config.llm_dim

        self.patch_proj = nn.Sequential(
            nn.LayerNorm(config.vision_dim),
            nn.Linear(config.vision_dim, d),
        )
        self.box_encoder = nn.Sequential(
            nn.Linear(8, d),
            nn.GELU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )
        self.visual_queries = nn.Parameter(
            torch.randn((1, config.num_visual_queries, d)) * (1.0 / math.sqrt(d))
        )
        resampler_layer = nn.TransformerDecoderLayer(
            d_model=d,
            nhead=config.resampler_heads,
            dim_feedforward=d * 4,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.visual_resampler = nn.TransformerDecoder(
            resampler_layer, num_layers=config.resampler_layers
        )
        self.visual_to_llm = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, llm_d),
            nn.GELU(),
            nn.Linear(llm_d, llm_d),
        )
        self.box_to_llm = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, llm_d),
        )

        # Surrounding page panel embeddings (homomorphic unmasked or masked E_V vectors).
        panel_emb_dim = config.panel_emb_dim or config.sonar_dim
        self.ctx_panel_proj = nn.Sequential(
            nn.LayerNorm(panel_emb_dim),
            nn.Linear(panel_emb_dim, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.panel_rel_pos_emb = nn.Embedding(2 * MAX_PANEL_REL_OFFSET + 1, d)
        self.panel_state_emb = nn.Embedding(3, d)
        self.ctx_to_llm = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, llm_d),
        )

        # Visible sibling speech bubble SONAR embeddings.
        self.sib_sonar_proj = nn.Sequential(
            nn.LayerNorm(config.sonar_dim),
            nn.Linear(config.sonar_dim, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.sib_box_encoder = nn.Sequential(
            nn.Linear(8, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.sib_rel_order_emb = nn.Embedding(2 * MAX_SIB_REL_OFFSET + 1, d)
        self.sib_to_llm = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, llm_d),
        )

        # Learned token signaling the transition from JEPA prefix to text generation.
        self.sep_token = nn.Parameter(torch.randn((1, 1, llm_d)) * 0.02)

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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = patch_tokens.shape[0]
        device = patch_tokens.device

        box_feat = self.box_encoder(encode_box_geom(box_norm))
        patch_mem = self.patch_proj(patch_tokens)
        queries = self.visual_queries.expand(batch_size, -1, -1) + box_feat.unsqueeze(1)
        vis_latent = self.visual_resampler(tgt=queries, memory=patch_mem)
        vis_tokens = self.visual_to_llm(vis_latent)
        box_token = self.box_to_llm(box_feat).unsqueeze(1)

        ctx_feat = (
            self.ctx_panel_proj(ctx_panel_embs)
            + self.panel_rel_pos_emb(ctx_panel_rel_pos)
            + self.panel_state_emb(ctx_panel_state)
        )
        ctx_tokens = self.ctx_to_llm(ctx_feat)
        ctx_tokens = ctx_tokens * ctx_panel_valid.unsqueeze(-1).to(dtype=ctx_tokens.dtype)

        sib_feat = (
            self.sib_sonar_proj(sib_sonar_embs)
            + self.sib_box_encoder(encode_box_geom(sib_boxes))
            + self.sib_rel_order_emb(sib_rel_order)
        )
        sib_tokens = self.sib_to_llm(sib_feat)
        sib_tokens = sib_tokens * sib_valid.unsqueeze(-1).to(dtype=sib_tokens.dtype)

        sep = self.sep_token.expand(batch_size, -1, -1).to(dtype=vis_tokens.dtype)
        prefix_embeds = torch.cat([vis_tokens, box_token, ctx_tokens, sib_tokens, sep], dim=1)

        vis_mask = torch.ones((batch_size, vis_tokens.shape[1]), dtype=torch.bool, device=device)
        box_mask = torch.ones((batch_size, 1), dtype=torch.bool, device=device)
        sep_mask = torch.ones((batch_size, 1), dtype=torch.bool, device=device)
        prefix_mask = torch.cat([vis_mask, box_mask, ctx_panel_valid, sib_valid, sep_mask], dim=1)
        return prefix_embeds, prefix_mask


def clean_module_key(name: str) -> str:
    return name.replace("._orig_mod.", ".").replace("_orig_mod.", "")


def extract_trainable_state_dict(
    projector: JepaPrefixProjector,
    llm_model: nn.Module,
) -> dict[str, dict[str, torch.Tensor]]:
    """Save only trainable projector and LoRA parameters (tiny portable checkpoint)."""
    lora_state = {
        clean_module_key(name): param.detach().cpu()
        for name, param in llm_model.named_parameters()
        if param.requires_grad
    }
    proj_state = {
        clean_module_key(name): tensor.detach().cpu()
        for name, tensor in projector.state_dict().items()
    }
    return {"projector": proj_state, "lora": lora_state}


def load_trainable_state_dict(
    projector: JepaPrefixProjector,
    llm_model: nn.Module,
    saved: dict[str, dict[str, torch.Tensor]],
) -> None:
    projector.load_state_dict(saved["projector"])
    lora_params = {clean_module_key(name): p for name, p in llm_model.named_parameters()}
    missing = [name for name in saved["lora"] if name not in lora_params]
    if missing:
        raise KeyError(f"Missing LoRA parameters in target LLM: {missing[:5]}")
    with torch.no_grad():
        for name, tensor in saved["lora"].items():
            lora_params[name].copy_(tensor.to(device=lora_params[name].device))
