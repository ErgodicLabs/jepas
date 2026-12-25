"""Scoping probe S0: does `full - without_A ~ only_A` hold in a frozen image encoder's space for
overlapping cells, before any training?

This is the cd-jepa homomorphism with a hidden cell in place of hidden dialogue. Every vector is
measured relative to the same sample's empty background, `c(x) = E(x) - E(empty)`, so the shared
background does not count twice in the sum. Queries are scored by retrieval: among the
cell-only vectors `c(only_A)` of every test sample in the same overlap bin, does the query pick
its own sample (instance) or at least a sample of the same source cell (identity)?

Queries:
- `full`: `c(full)`, the overlapped image as is (no algebra).
- `subtract`: `c(full) - c(without_A)`, the cd-jepa algebraic recovery with no training.
- `without_a`: `c(without_A)`, a control that should be at chance.
- `ridge`: a linear predictor from `[c(full), c(without_A)]` to `c(only_A)`, fitted on cells
  from other source images. It is the cheapest stand-in for a trained JEPA predictor.
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from med_jepa.cells import Cell, load_pool, make_sample, split_by_image
from med_jepa.encoders import FrozenEncoder, short_name
from med_jepa.tracking import tracked

BINS = [(0.0, 0.0), (0.05, 0.2), (0.2, 0.35), (0.35, 0.5), (0.5, 0.7)]
DEFAULT_ENCODERS = (
    "google/siglip2-base-patch16-384",
    "google/siglip2-so400m-patch14-384",
    "facebook/dinov2-base",
)
RIDGE_LAMBDAS = [1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]


@dataclass
class ProbeConfig:
    data_dir: Path
    output_dir: Path
    encoders: list[str] = field(default_factory=lambda: list(DEFAULT_ENCODERS))
    train_per_bin: int = 400
    test_per_bin: int = 200
    test_fraction: float = 0.4
    canvas: int = 384
    seed: int = 0
    device: str = "cuda"


def bin_name(bin_range: tuple[float, float]) -> str:
    low, high = bin_range
    return "apart" if high == 0.0 else f"overlap_{low:.2f}-{high:.2f}"


def build_samples(cells: list[Cell], pool: np.ndarray, per_bin: int, cfg: ProbeConfig, seed: int):
    rng = np.random.default_rng(seed)
    samples = []
    for bin_range in BINS:
        made = 0
        while made < per_bin:
            a, b = rng.choice(len(cells), size=2, replace=False)
            sample = make_sample(cells[a], cells[b], bin_range, pool, cfg.canvas, rng)
            if sample is not None:
                samples.append((bin_name(bin_range), sample))
                made += 1
    return samples


def centred(encoder: FrozenEncoder, samples) -> dict[str, np.ndarray]:
    views = {}
    for view in ["full", "without_a", "only_a", "empty"]:
        views[view] = encoder.encode([getattr(s, view) for _, s in samples])
    return {v: views[v] - views["empty"] for v in ["full", "without_a", "only_a"]}


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return (a * b).sum(axis=1)


def retrieval(queries: np.ndarray, candidates: np.ndarray, cells: list[str]) -> dict[str, float]:
    """Recall at 1 and 5 over the candidates, and same-source-cell recall at 1."""
    q = queries / np.linalg.norm(queries, axis=1, keepdims=True)
    c = candidates / np.linalg.norm(candidates, axis=1, keepdims=True)
    order = np.argsort(-(q @ c.T), axis=1)
    own = np.arange(len(q))[:, None]
    cells_arr = np.array(cells)
    return {
        "r1": float((order[:, :1] == own).any(axis=1).mean()),
        "r5": float((order[:, :5] == own).any(axis=1).mean()),
        "cell_r1": float((cells_arr[order[:, 0]] == cells_arr).mean()),
    }


def fit_ridge(
    x: np.ndarray, y: np.ndarray, lam: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean, std = x.mean(0), x.std(0) + 1e-6
    xs = (x - mean) / std
    w = np.linalg.solve(xs.T @ xs + lam * np.eye(xs.shape[1]), xs.T @ y)
    return w, mean, std


def ridge_predict(model, x: np.ndarray) -> np.ndarray:
    w, mean, std = model
    return ((x - mean) / std) @ w


def choose_ridge(x: np.ndarray, y: np.ndarray, seed: int):
    """Pick the penalty on a 20% slice of the training samples, then refit on all of them."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(x))
    cut = len(x) // 5
    val, fit = idx[:cut], idx[cut:]
    scores = {}
    for lam in RIDGE_LAMBDAS:
        model = fit_ridge(x[fit], y[fit], lam)
        scores[lam] = float(cosine(ridge_predict(model, x[val]), y[val]).mean())
    best = max(scores, key=lambda lam: scores[lam])
    return fit_ridge(x, y, best), best, scores


def evaluate(train_vecs, test_vecs, test_samples, seed: int) -> dict:
    x_train = np.concatenate([train_vecs["full"], train_vecs["without_a"]], axis=1)
    x_test = np.concatenate([test_vecs["full"], test_vecs["without_a"]], axis=1)
    model, lam, lam_scores = choose_ridge(x_train, train_vecs["only_a"], seed)
    queries = {
        "full": test_vecs["full"],
        "subtract": test_vecs["full"] - test_vecs["without_a"],
        "without_a": test_vecs["without_a"],
        "ridge": ridge_predict(model, x_test),
    }
    bins = np.array([b for b, _ in test_samples])
    cells = [s.cell_a for _, s in test_samples]
    result: dict = {"ridge_lambda": lam, "ridge_val_cosine": lam_scores}
    for name in [bin_name(b) for b in BINS] + ["all"]:
        keep = np.ones(len(bins), bool) if name == "all" else bins == name
        target = test_vecs["only_a"][keep]
        record: dict = {"n": int(keep.sum()), "chance_r1": 1.0 / int(keep.sum())}
        record["additivity_cosine"] = float(
            cosine(test_vecs["full"][keep], test_vecs["without_a"][keep] + target).mean()
        )
        record["additivity_rel_error"] = float(
            (
                np.linalg.norm(
                    test_vecs["full"][keep] - test_vecs["without_a"][keep] - target, axis=1
                )
                / np.linalg.norm(test_vecs["full"][keep], axis=1)
            ).mean()
        )
        kept_cells = [c for c, k in zip(cells, keep, strict=True) if k]
        for query, vectors in queries.items():
            record[query] = {
                "cosine": float(cosine(vectors[keep], target).mean()),
                **retrieval(vectors[keep], target, kept_cells),
            }
        result[name] = record
    return result


def save_preview(samples, path: Path, count: int = 4) -> None:
    """A grid of a few test samples: full, without A, only A. Stays in the run directory; the
    challenge data has no stated redistribution terms."""
    rows = []
    for _, s in samples[:: max(1, len(samples) // count)][:count]:
        rows.append(np.concatenate([s.full, s.without_a, s.only_a], axis=1))
    Image.fromarray(np.concatenate(rows, axis=0)).save(path)


@tracked
def run_probe(cfg: ProbeConfig) -> dict:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    cells, pool = load_pool(cfg.data_dir)
    train_cells, test_cells = split_by_image(cells, cfg.test_fraction, cfg.seed)
    print(f"pool: {len(cells)} free cells, {len(train_cells)} train, {len(test_cells)} test")
    train_samples = build_samples(train_cells, pool, cfg.train_per_bin, cfg, cfg.seed)
    test_samples = build_samples(test_cells, pool, cfg.test_per_bin, cfg, cfg.seed + 1)
    save_preview(test_samples, cfg.output_dir / "preview.png")
    results: dict = {
        "config": json.loads(json.dumps(asdict(cfg), default=str)),
        "pool": {
            "cells": len(cells),
            "train_cells": len(train_cells),
            "test_cells": len(test_cells),
        },
        "encoders": {},
    }
    for model_id in cfg.encoders:
        encoder = FrozenEncoder(model_id, cfg.device)
        record = evaluate(
            centred(encoder, train_samples), centred(encoder, test_samples), test_samples, cfg.seed
        )
        results["encoders"][short_name(model_id)] = record
        print(json.dumps({short_name(model_id): record["all"]}, indent=1))
        del encoder
    (cfg.output_dir / "results.json").write_text(json.dumps(results, indent=1))
    return results
