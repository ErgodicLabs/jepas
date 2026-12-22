"""Dialogue cloze: rank the true target embedding against K distractors from the same split."""

import numpy as np
import torch


def sample_distractors(texts: list[str], k: int, seed: int) -> np.ndarray:
    """For each item, draw k distinct indices whose text differs from the item's own text."""
    rng = np.random.default_rng(seed)
    n = len(texts)
    keys = [t.lower() for t in texts]
    out = np.empty((n, k), dtype=np.int64)
    for i in range(n):
        chosen: list[int] = []
        while len(chosen) < k:
            j = int(rng.integers(n))
            if keys[j] != keys[i] and j not in chosen:
                chosen.append(j)
        out[i] = chosen
    return out


def cloze_metrics(
    predictions: torch.Tensor, targets: torch.Tensor, distractors: np.ndarray
) -> dict[str, float]:
    """predictions and targets are L2-normalized [n, d]; distractors indexes targets [n, k]."""
    idx = torch.as_tensor(distractors, device=targets.device)
    true_score = (predictions * targets).sum(-1)
    distractor_score = torch.einsum("nd,nkd->nk", predictions, targets[idx])
    rank = 1 + (distractor_score > true_score[:, None]).sum(-1).float()
    return {
        "r1": (rank <= 1).float().mean().item(),
        "r5": (rank <= 5).float().mean().item(),
        "mrr": (1.0 / rank).mean().item(),
    }
