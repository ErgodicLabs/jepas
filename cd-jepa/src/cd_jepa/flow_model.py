import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from cd_jepa.page_model import PageContextPredictor, PagePredictorConfig


@dataclass(frozen=True)
class FlowPredictorConfig:
    vision_dim: int = 768
    sonar_dim: int = 1024
    predictor_dim: int = 512
    predictor_layers: int = 6
    predictor_heads: int = 8
    dropout: float = 0.1
    sonar_scale: float = 0.005899203475564718
    flow_dim: int = 768
    flow_layers: int = 8
    flow_dropout: float = 0.1
    cfg_dropout: float = 0.1
    time_embed_dim: int = 256
    patch_pool: int = 1

    def to_page_config(self) -> PagePredictorConfig:
        return PagePredictorConfig(
            vision_dim=self.vision_dim,
            sonar_dim=self.sonar_dim,
            predictor_dim=self.predictor_dim,
            predictor_layers=self.predictor_layers,
            predictor_heads=self.predictor_heads,
            dropout=self.dropout,
            sonar_scale=self.sonar_scale,
        )


def compute_sonar_stats(train_embeddings: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-dimension mean and clamped std for zero-mean unit-variance flow normalization."""
    embs = train_embeddings.float()
    mean = embs.mean(dim=0)
    std = embs.std(dim=0, unbiased=False).clamp(min=1e-4)
    return mean, std


def sample_logit_normal_timesteps(
    batch_size: int,
    device: torch.device,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Sample flow timesteps t in (0, 1) from a logit-normal distribution."""
    z = torch.randn((batch_size,), device=device, dtype=torch.float32)
    return torch.sigmoid(z).clamp(min=eps, max=1.0 - eps)


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, embed_dim: int, out_dim: int) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = self.embed_dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=timesteps.device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        args = timesteps.float().unsqueeze(-1) * freqs.unsqueeze(0) * 1000.0
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.embed_dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb)


class AdaLNZeroResBlock(nn.Module):
    """DiT-style AdaLN-Zero residual MLP block operating on latent vectors."""

    def __init__(self, dim: int, cond_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.ada_act = nn.SiLU()
        self.ada_proj = nn.Linear(cond_dim, 3 * dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        # Zero-init adaptive gate/shift/scale so each block starts as an exact identity map.
        nn.init.zeros_(self.ada_proj.weight)
        nn.init.zeros_(self.ada_proj.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.ada_proj(self.ada_act(cond)).chunk(3, dim=-1)
        h = self.norm(x) * (1.0 + scale) + shift
        return x + gate * self.mlp(h)


class FlowVelocityNet(nn.Module):
    """Conditional Rectified Flow velocity network in normalized SONAR latent space."""

    def __init__(
        self,
        sonar_dim: int,
        cond_dim: int,
        flow_dim: int = 768,
        flow_layers: int = 8,
        dropout: float = 0.1,
        time_embed_dim: int = 256,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(sonar_dim, flow_dim)
        self.time_embed = SinusoidalTimeEmbedding(time_embed_dim, cond_dim)
        self.cond_norm = nn.LayerNorm(cond_dim)
        self.blocks = nn.ModuleList(
            [AdaLNZeroResBlock(flow_dim, cond_dim, dropout=dropout) for _ in range(flow_layers)]
        )
        self.final_norm = nn.LayerNorm(flow_dim, elementwise_affine=False)
        self.final_ada_act = nn.SiLU()
        self.final_ada_proj = nn.Linear(cond_dim, 2 * flow_dim)
        self.out_proj = nn.Linear(flow_dim, sonar_dim)
        nn.init.zeros_(self.final_ada_proj.weight)
        nn.init.zeros_(self.final_ada_proj.bias)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        x_t: torch.Tensor,
        timesteps: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        c = self.cond_norm(cond) + self.time_embed(timesteps)
        h = self.in_proj(x_t)
        for block in self.blocks:
            h = block(h, c)
        shift, scale = self.final_ada_proj(self.final_ada_act(c)).chunk(2, dim=-1)
        h = self.final_norm(h) * (1.0 + scale) + shift
        return self.out_proj(h)


class FlowPageContextModel(nn.Module):
    """Page-context JEPA encoder coupled with a Rectified Flow head in frozen SONAR space."""

    def __init__(
        self,
        config: FlowPredictorConfig,
        sonar_mean: torch.Tensor | None = None,
        sonar_std: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.context_predictor = PageContextPredictor(config.to_page_config())
        self.flow_net = FlowVelocityNet(
            sonar_dim=config.sonar_dim,
            cond_dim=config.predictor_dim,
            flow_dim=config.flow_dim,
            flow_layers=config.flow_layers,
            dropout=config.flow_dropout,
            time_embed_dim=config.time_embed_dim,
        )
        self.null_cond = nn.Parameter(torch.zeros((1, config.predictor_dim), dtype=torch.float32))

        init_mean = (
            sonar_mean.float().clone()
            if sonar_mean is not None
            else torch.zeros((config.sonar_dim,), dtype=torch.float32)
        )
        init_std = (
            sonar_std.float().clone().clamp(min=1e-4)
            if sonar_std is not None
            else torch.full((config.sonar_dim,), config.sonar_scale, dtype=torch.float32)
        )
        self.sonar_mean: torch.Tensor
        self.sonar_std: torch.Tensor
        self.register_buffer("sonar_mean", init_mean)
        self.register_buffer("sonar_std", init_std)

    def normalize_sonar(self, sonar_vec: torch.Tensor) -> torch.Tensor:
        return (sonar_vec.float() - self.sonar_mean) / self.sonar_std

    def denormalize_sonar(self, norm_vec: torch.Tensor) -> torch.Tensor:
        return norm_vec.float() * self.sonar_std + self.sonar_mean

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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cond = self.context_predictor.encode_context(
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
        retrieval_std = self.context_predictor.out_head(cond)
        return cond, retrieval_std

    def compute_flow_loss(
        self,
        cond: torch.Tensor,
        target_sonar: torch.Tensor,
        apply_cfg_dropout: bool = True,
    ) -> torch.Tensor:
        z_1 = self.normalize_sonar(target_sonar)
        batch_size = z_1.shape[0]
        device = z_1.device

        x_0 = torch.randn_like(z_1)
        t = sample_logit_normal_timesteps(batch_size, device=device)
        t_view = t.unsqueeze(-1)
        x_t = (1.0 - t_view) * x_0 + t_view * z_1
        v_target = z_1 - x_0

        flow_cond = cond
        if apply_cfg_dropout and self.config.cfg_dropout > 0.0:
            drop_mask = torch.rand((batch_size, 1), device=device) < self.config.cfg_dropout
            null_c = self.null_cond.expand(batch_size, -1).to(dtype=cond.dtype)
            flow_cond = torch.where(drop_mask, null_c, cond)

        v_pred = self.flow_net(x_t.to(dtype=cond.dtype), t, flow_cond)
        return F.mse_loss(v_pred.float(), v_target.float())

    @torch.no_grad()
    def sample_sonar(
        self,
        cond: torch.Tensor,
        num_steps: int = 25,
        guidance_scale: float = 2.0,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Integrate rectified flow ODE from noise to native SONAR space using Heun's method."""
        if num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}")

        batch_size = cond.shape[0]
        device = cond.device
        dtype = cond.dtype
        x = torch.randn(
            (batch_size, self.config.sonar_dim),
            device=device,
            dtype=torch.float32,
            generator=generator,
        )
        use_cfg = abs(guidance_scale - 1.0) > 1e-6
        null_c = self.null_cond.expand(batch_size, -1).to(device=device, dtype=dtype)
        dt = 1.0 / float(num_steps)

        def eval_velocity(state: torch.Tensor, t_scalar: float) -> torch.Tensor:
            t_vec = torch.full((batch_size,), t_scalar, device=device, dtype=torch.float32)
            state_in = state.to(dtype=dtype)
            if not use_cfg:
                return self.flow_net(state_in, t_vec, cond).float()
            x_cat = torch.cat([state_in, state_in], dim=0)
            t_cat = torch.cat([t_vec, t_vec], dim=0)
            c_cat = torch.cat([null_c, cond], dim=0)
            v_uncond, v_cond = self.flow_net(x_cat, t_cat, c_cat).float().chunk(2, dim=0)
            return v_uncond + guidance_scale * (v_cond - v_uncond)

        for step in range(num_steps):
            t0 = step * dt
            t1 = min(1.0, (step + 1) * dt)
            v0 = eval_velocity(x, t0)
            x_euler = x + dt * v0
            if step == num_steps - 1:
                x = x_euler
            else:
                v1 = eval_velocity(x_euler, t1)
                x = x + 0.5 * dt * (v0 + v1)

        return self.denormalize_sonar(x)
