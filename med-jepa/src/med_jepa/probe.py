"""Scoping probe S0: does `full - without_A ~ only_A` hold in a frozen image encoder's space for
overlapping cells, before any training?

This is the cd-jepa homomorphism with a hidden cell in place of hidden dialogue. Every vector is
measured relative to the same sample's empty background, `c(x) = E(x) - E(empty)`, so the shared
background does not count twice in the sum.

Every cell image also shares a large "a cell is present" component, so raw cosines are dominated
by it. If `c(A) = v + a` and `c(A and B) = v + a + b`, then the sum is additive up to the offset
`v`, which a trained projection absorbs. The main ("centred") scores therefore remove `mu`, the
training-set mean of `c(only_A)`, from candidates and from queries that still carry it. Raw
scores are kept for comparison.

Queries are scored by retrieval: among the `c(only_A) - mu` vectors of every test sample in the
same overlap bin, does the query pick its own sample (instance) or at least a sample of the same
source cell (identity)?

Queries:
- `full`: `c(full) - mu`, the overlapped image as is (no algebra).
- `subtract`: `c(full) - c(without_A)`, the cd-jepa algebraic recovery with no training.
- `without_a`: `c(without_A) - mu`, a control that should be at chance.
- `ridge_full`: a linear predictor from `c(full)` alone, fitted on other cells. This is the number
  a trained hidden-cell predictor (E1) has to beat, since a real slide has no `without_A` view.
- `ridge_pair`: a linear predictor from `[c(full), c(without_A)]`, an upper reference that uses
  the oracle cell-removed view.
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from med_jepa.cells import Cell, load_pool, make_sample, place, split_by_image
from med_jepa.encoders import FrozenEncoder, short_name
from med_jepa.tracking import tracked

QUANTILES = [("p10", 0.1), ("median", 0.5), ("p90", 0.9)]
BINS = [(0.0, 0.0), (0.05, 0.2), (0.2, 0.35), (0.35, 0.5), (0.5, 0.7)]
DEFAULT_ENCODERS = (
    "google/siglip2-base-patch16-384",
    "google/siglip2-so400m-patch14-384",
    "facebook/dinov2-base",
)
RIDGE_LAMBDAS = [10.0**k for k in range(-1, 7)]
WIDE_LAMBDAS = [10.0 ** (k / 2) for k in range(-6, 17)]  # 1e-3 to 1e8, half decades


@dataclass
class ProbeConfig:
    data_dir: Path
    output_dir: Path
    encoders: list[str] = field(default_factory=lambda: list(DEFAULT_ENCODERS))
    train_per_bin: int = 400
    test_per_bin: int = 200
    test_fraction: float = 0.4
    canvas: int = 384
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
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


def fit_ridge(x: np.ndarray, y: np.ndarray, lam: float) -> tuple[np.ndarray, ...]:
    """Ridge regression on standardized inputs, with an intercept (the target mean)."""
    x_mean, x_std, y_mean = x.mean(0), x.std(0) + 1e-6, y.mean(0)
    xs = (x - x_mean) / x_std
    w = np.linalg.solve(xs.T @ xs + lam * np.eye(xs.shape[1]), xs.T @ (y - y_mean))
    return w, x_mean, x_std, y_mean


def ridge_predict(model: tuple[np.ndarray, ...], x: np.ndarray) -> np.ndarray:
    w, x_mean, x_std, y_mean = model
    return ((x - x_mean) / x_std) @ w + y_mean


def choose_ridge(
    x: np.ndarray,
    y: np.ndarray,
    cells: list[str],
    seed: int,
    lambdas: list[float] = RIDGE_LAMBDAS,
    criterion: str = "cosine",
):
    """Pick the penalty on samples of 20% of the training cells held out, then refit on all.
    `criterion` is the held-out mean centred cosine, or recall at 1 (`r1`) among the held-out
    samples."""
    names = sorted(set(cells))
    rng = np.random.default_rng(seed)
    rng.shuffle(names)
    held = set(names[: max(1, len(names) // 5)])
    val = np.array([c in held for c in cells])
    val_cells = [c for c, v in zip(cells, val, strict=True) if v]
    centre = y[~val].mean(0)
    scores = {}
    for lam in lambdas:
        model = fit_ridge(x[~val], y[~val], lam)
        queries, targets = ridge_predict(model, x[val]) - centre, y[val] - centre
        if criterion == "r1":
            scores[lam] = retrieval(queries, targets, val_cells)["r1"]
        else:
            scores[lam] = float(cosine(queries, targets).mean())
    best = max(scores, key=lambda lam: scores[lam])
    return fit_ridge(x, y, best), best, scores


def additivity(full: np.ndarray, without: np.ndarray, only: np.ndarray) -> dict[str, float]:
    return {
        "additivity_cosine": float(cosine(full, without + only).mean()),
        "additivity_rel_error": float(
            (np.linalg.norm(full - without - only, axis=1) / np.linalg.norm(full, axis=1)).mean()
        ),
    }


def evaluate(train_vecs, test_vecs, train_cells: list[str], test_samples, seed: int) -> dict:
    mu = train_vecs["only_a"].mean(0)
    pair_train = np.concatenate([train_vecs["full"], train_vecs["without_a"]], axis=1)
    pair_test = np.concatenate([test_vecs["full"], test_vecs["without_a"]], axis=1)
    ridge_full, lam_full, _ = choose_ridge(
        train_vecs["full"], train_vecs["only_a"], train_cells, seed
    )
    ridge_pair, lam_pair, _ = choose_ridge(pair_train, train_vecs["only_a"], train_cells, seed)
    extra, extra_lambdas = {}, {}
    for suffix, criterion in [("wide", "cosine"), ("r1", "r1")]:
        for kind, x_train, x_test in [
            ("full", train_vecs["full"], test_vecs["full"]),
            ("pair", pair_train, pair_test),
        ]:
            model, lam, _ = choose_ridge(
                x_train, train_vecs["only_a"], train_cells, seed, WIDE_LAMBDAS, criterion
            )
            extra[f"ridge_{kind}_{suffix}"] = ridge_predict(model, x_test) - mu
            extra_lambdas[f"{kind}_{suffix}"] = lam
    print(f"seed {seed} ridge penalties:", {"full": lam_full, "pair": lam_pair, **extra_lambdas})
    full, without, only = test_vecs["full"], test_vecs["without_a"], test_vecs["only_a"]
    spaces = {
        "centred": (
            only - mu,
            {
                "full": full - mu,
                "subtract": full - without,
                "without_a": without - mu,
                "ridge_full": ridge_predict(ridge_full, full) - mu,
                "ridge_pair": ridge_predict(ridge_pair, pair_test) - mu,
                **extra,
            },
        ),
        "raw": (only, {"full": full, "subtract": full - without, "without_a": without}),
    }
    bins = np.array([b for b, _ in test_samples])
    cells = [s.cell_a for _, s in test_samples]
    result: dict = {"ridge_lambda": {"full": lam_full, "pair": lam_pair, **extra_lambdas}}
    for name in [bin_name(b) for b in BINS] + ["all"]:
        keep = np.ones(len(bins), bool) if name == "all" else bins == name
        kept_cells = [c for c, k in zip(cells, keep, strict=True) if k]
        record: dict = {"n": int(keep.sum()), "chance_r1": 1.0 / int(keep.sum())}
        record["raw"] = additivity(full[keep], without[keep], only[keep])
        record["centred"] = additivity(full[keep] - mu, without[keep] - mu, only[keep] - mu)
        for space, (target, queries) in spaces.items():
            for query, vectors in queries.items():
                record[space][query] = {
                    "cosine": float(cosine(vectors[keep], target[keep]).mean()),
                    **retrieval(vectors[keep], target[keep], kept_cells),
                }
        result[name] = record
    return result


def summarize(per_seed: list[dict]) -> dict:
    """Mean and standard deviation over seeds of every centred number."""
    out: dict = {}
    for name in per_seed[0]:
        if name == "ridge_lambda":
            continue
        out[name] = {}
        for key, value in per_seed[0][name]["centred"].items():
            if isinstance(value, dict):
                out[name][key] = {
                    metric: {
                        "mean": float(np.mean([r[name]["centred"][key][metric] for r in per_seed])),
                        "sd": float(np.std([r[name]["centred"][key][metric] for r in per_seed])),
                    }
                    for metric in value
                }
            else:
                values = [r[name]["centred"][key] for r in per_seed]
                out[name][key] = {"mean": float(np.mean(values)), "sd": float(np.std(values))}
    return out


def pool_similarity(encoder: FrozenEncoder, train: list[Cell], test: list[Cell], size: int):
    """How close each test cell is to its nearest training cell, against how close each training
    cell is to its nearest other training cell. Cells are drawn upright and unscaled on a plain
    background. Similar distributions mean the split does not separate distinct cells."""

    def draw(cell: Cell) -> np.ndarray:
        canvas = np.full((size, size), 230, np.uint8)
        pixels, mask = place(cell.pixels, cell.mask, size, size // 2, size // 2)
        canvas[mask] = pixels[mask]
        return canvas

    vectors = encoder.encode([draw(c) for c in train + test])
    vectors = vectors - vectors.mean(0)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    tr, te = vectors[: len(train)], vectors[len(train) :]
    within = tr @ tr.T
    np.fill_diagonal(within, -1)
    across = (te @ tr.T).max(1)
    near = within.max(1)
    return {
        "test_to_train_nn_cosine": {q: float(np.quantile(across, v)) for q, v in QUANTILES},
        "train_to_train_nn_cosine": {q: float(np.quantile(near, v)) for q, v in QUANTILES},
    }


def save_preview(samples, path: Path, count: int = 4) -> None:
    """A grid of a few test samples: full, without A, only A. Stays in the run directory; the
    challenge data has no stated redistribution terms."""
    rows = []
    for _, s in samples[:: max(1, len(samples) // count)][:count]:
        rows.append(np.concatenate([s.full, s.without_a, s.only_a], axis=1))
    Image.fromarray(np.concatenate(rows, axis=0)).save(path)


def save_embeddings(path: Path, train_vecs, test_vecs, train_samples, test_samples) -> None:
    np.savez_compressed(
        path,
        **{f"train_{k}": v for k, v in train_vecs.items()},
        **{f"test_{k}": v for k, v in test_vecs.items()},
        train_bins=np.array([b for b, _ in train_samples]),
        test_bins=np.array([b for b, _ in test_samples]),
        train_cell_a=np.array([s.cell_a for _, s in train_samples]),
        test_cell_a=np.array([s.cell_a for _, s in test_samples]),
    )


@tracked
def run_probe(cfg: ProbeConfig) -> dict:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    cells, pool = load_pool(cfg.data_dir)
    splits, samples = {}, {}
    for seed in cfg.seeds:
        train_cells, test_cells = split_by_image(cells, cfg.test_fraction, seed)
        splits[seed] = (train_cells, test_cells)
        samples[seed] = (
            build_samples(train_cells, pool, cfg.train_per_bin, cfg, 2 * seed),
            build_samples(test_cells, pool, cfg.test_per_bin, cfg, 2 * seed + 1),
        )
        print(f"seed {seed}: {len(train_cells)} train cells, {len(test_cells)} test cells")
    save_preview(samples[cfg.seeds[0]][1], cfg.output_dir / "preview.png")
    results: dict = {
        "config": json.loads(json.dumps(asdict(cfg), default=str)),
        "pool": {
            "cells": len(cells),
            "split": {str(s): [len(tr), len(te)] for s, (tr, te) in splits.items()},
        },
        "encoders": {},
    }
    for model_id in cfg.encoders:
        try:
            encoder = FrozenEncoder(model_id, cfg.device)
        except OSError as error:  # a gated model this environment cannot download
            print(f"SKIPPED {model_id}: {error}")
            continue
        name = short_name(model_id)
        per_seed = []
        for seed in cfg.seeds:
            train_samples, test_samples = samples[seed]
            train_vecs = centred(encoder, train_samples)
            test_vecs = centred(encoder, test_samples)
            save_embeddings(
                cfg.output_dir / f"embeddings_{name}_seed{seed}.npz",
                train_vecs,
                test_vecs,
                train_samples,
                test_samples,
            )
            train_ids = [s.cell_a for _, s in train_samples]
            per_seed.append(evaluate(train_vecs, test_vecs, train_ids, test_samples, seed))
        train_cells, test_cells = splits[cfg.seeds[0]]
        results["encoders"][name] = {
            "summary": summarize(per_seed),
            "pool_similarity": pool_similarity(encoder, train_cells, test_cells, cfg.canvas),
            "per_seed": {str(s): r for s, r in zip(cfg.seeds, per_seed, strict=True)},
        }
        print(json.dumps({name: results["encoders"][name]["summary"]["all"]}, indent=1))
        del encoder
    (cfg.output_dir / "results.json").write_text(json.dumps(results, indent=1))
    return results
