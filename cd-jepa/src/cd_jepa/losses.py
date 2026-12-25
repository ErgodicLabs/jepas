import math

import torch
import torch.nn.functional as F


def sigreg_loss(
    embeddings: torch.Tensor,
    num_slices: int = 256,
    num_knots: int = 17,
    t_max: float = 3.0,
) -> torch.Tensor:
    """Epps-Pulley characteristic-function test against an isotropic standard normal."""
    x = embeddings.float()
    batch_size, dim = x.shape
    if batch_size < 2:
        raise ValueError(f"SIGReg requires batch_size >= 2, got {batch_size}")

    directions = torch.randn((dim, num_slices), device=x.device, dtype=torch.float32)
    directions = F.normalize(directions, dim=0)
    projected = x @ directions  # (B, M)

    knots = torch.linspace(0.0, t_max, num_knots, device=x.device, dtype=torch.float32)
    weights = torch.exp(-0.5 * knots * knots)
    target_cf = weights  # Characteristic function of N(0, 1) is exp(-t^2 / 2).

    angles = projected.unsqueeze(-1) * knots.view(1, 1, num_knots)  # (B, M, K)
    ecf_real = torch.cos(angles).mean(dim=0)  # (M, K)
    ecf_imag = torch.sin(angles).mean(dim=0)  # (M, K)

    diff_sq = (ecf_real - target_cf.unsqueeze(0)).square() + ecf_imag.square()
    weighted = diff_sq * weights.unsqueeze(0)
    integral = torch.trapezoid(weighted, knots, dim=-1)
    return integral.mean()


def homomorphic_loss(
    e_masked: torch.Tensor,
    dialogue_sum: torch.Tensor,
    e_unmasked: torch.Tensor,
) -> torch.Tensor:
    return F.mse_loss(e_masked.float() + dialogue_sum.float(), e_unmasked.float())


def relational_visual_anchor_loss(
    e_masked: torch.Tensor,
    f_ref: torch.Tensor,
) -> torch.Tensor:
    norm_e = F.normalize(e_masked.float(), dim=-1)
    norm_ref = F.normalize(f_ref.float(), dim=-1)
    sim_e = norm_e @ norm_e.T
    sim_ref = norm_ref @ norm_ref.T
    return F.mse_loss(sim_e, sim_ref)


def infonce_loss_with_diagnostics(
    preds: torch.Tensor,
    targets: torch.Tensor,
    temperature: float = 0.07,
    text_group_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    norm_p = F.normalize(preds.float(), dim=-1)
    norm_t = F.normalize(targets.float(), dim=-1)
    sim = norm_p @ norm_t.T
    batch_size = sim.shape[0]
    eye = torch.eye(batch_size, dtype=torch.bool, device=sim.device)

    if text_group_ids is not None:
        gids = text_group_ids.to(device=sim.device)
        # Exclude off-diagonal pairs sharing identical normalized dialogue text from negatives.
        dup_neg = (gids.unsqueeze(0) == gids.unsqueeze(1)) & ~eye
    else:
        dup_neg = torch.zeros_like(eye)

    logits = (sim / temperature).masked_fill(dup_neg, float("-inf"))
    labels = torch.arange(batch_size, device=sim.device)
    loss_p2t = F.cross_entropy(logits, labels)
    loss_t2p = F.cross_entropy(logits.T, labels)
    loss = 0.5 * (loss_p2t + loss_t2p)

    with torch.no_grad():
        pos_cos = float(sim.diag().mean().item())
        neg_mask = eye | dup_neg
        neg_sim = sim.masked_fill(neg_mask, -2.0)
        hard_neg_cos = float(neg_sim.max(dim=1).values.mean().item())
        masked_negs = float(dup_neg.sum().item())

    return loss, {
        "infonce_pos_cos": pos_cos,
        "infonce_hard_neg_cos": hard_neg_cos,
        "infonce_masked_negs": masked_negs,
    }


def inbatch_infonce_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    temperature: float = 0.07,
    text_group_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    loss, _ = infonce_loss_with_diagnostics(
        preds=preds,
        targets=targets,
        temperature=temperature,
        text_group_ids=text_group_ids,
    )
    return loss


def effective_rank(embeddings: torch.Tensor) -> float:
    x = embeddings.detach().float()
    # Callers may hold a bf16 autocast, which would downcast the Gram matmul; eigvalsh has no bf16.
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        centered = x - x.mean(dim=0, keepdim=True)
        # Use eigvalsh on the smaller Gram matrix to avoid gesdd NaNs on rank-deficient inputs.
        if centered.shape[0] >= centered.shape[1]:
            gram = centered.T @ centered
        else:
            gram = centered @ centered.T
        eigvals = torch.linalg.eigvalsh(gram).clamp(min=0.0)
    singular_values = torch.sqrt(eigvals)
    total = float(singular_values.sum().item())
    if total <= 0.0:
        return 0.0
    probs = (singular_values / total).clamp(min=1e-12)
    entropy = float(-(probs * torch.log(probs)).sum().item())
    return math.exp(entropy)
