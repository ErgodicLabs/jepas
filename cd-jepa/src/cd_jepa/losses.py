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


def inbatch_infonce_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    norm_p = F.normalize(preds.float(), dim=-1)
    norm_t = F.normalize(targets.float(), dim=-1)
    logits = (norm_p @ norm_t.T) / temperature
    labels = torch.arange(logits.shape[0], device=logits.device)
    loss_p2t = F.cross_entropy(logits, labels)
    loss_t2p = F.cross_entropy(logits.T, labels)
    return 0.5 * (loss_p2t + loss_t2p)


def effective_rank(embeddings: torch.Tensor) -> float:
    x = embeddings.detach().float()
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
