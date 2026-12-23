import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_epoch_records(
    metrics_jsonl_paths: list[Path],
    base_eval_path: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    epochs: list[dict[str, Any]] = []
    for path in metrics_jsonl_paths:
        for line in path.read_text().splitlines():
            stripped = line.strip()
            if stripped:
                epochs.append(json.loads(stripped))

    # Re-index epochs continuously across staged runs (e.g. warmup run + joint run).
    for idx, rec in enumerate(epochs, start=1):
        rec["global_epoch"] = idx

    base_eval: dict[str, Any] | None = None
    if base_eval_path is not None and base_eval_path.exists():
        base_eval = json.loads(base_eval_path.read_text())

    return epochs, base_eval


def plot_training_curves(
    epochs: list[dict[str, Any]],
    base_eval: dict[str, Any] | None,
    baselines: dict[str, Any],
    out_path: Path,
) -> None:
    if not epochs:
        raise ValueError("Cannot plot training curves with zero epoch records")

    train_x = [int(r["global_epoch"]) for r in epochs]
    unfreeze_epochs = [int(r["global_epoch"]) for r in epochs if r.get("backbone_trainable")]
    unfreeze_x = (unfreeze_epochs[0] - 0.5) if unfreeze_epochs else None

    eval_x: list[int] = []
    m_homo_10: list[float] = []
    m_homo_50: list[float] = []
    c_homo_10: list[float] = []
    c_homo_50: list[float] = []
    m_pred_10: list[float] = []
    m_pred_r5: list[float] = []
    c_pred_10: list[float] = []
    c_pred_r5: list[float] = []
    m_rank: list[float] = []
    c_rank: list[float] = []
    m_vcorr: list[float] = []
    c_vcorr: list[float] = []

    def append_eval_point(x_val: int, mv: dict[str, Any], cv: dict[str, Any]) -> None:
        eval_x.append(x_val)
        m_homo_10.append(float(mv["homomorphic_single"]["cloze_1in10"]["recall_at_1"]))
        m_homo_50.append(float(mv["homomorphic_single"]["cloze_1in50"]["recall_at_1"]))
        c_homo_10.append(float(cv["homomorphic_single"]["cloze_1in10"]["recall_at_1"]))
        c_homo_50.append(float(cv["homomorphic_single"]["cloze_1in50"]["recall_at_1"]))
        m_pred_10.append(float(mv["visual_pred"]["cloze_1in10"]["recall_at_1"]))
        m_pred_r5.append(float(mv["visual_pred"]["cloze_1in10"]["recall_at_5"]))
        c_pred_10.append(float(cv["visual_pred"]["cloze_1in10"]["recall_at_1"]))
        c_pred_r5.append(float(cv["visual_pred"]["cloze_1in10"]["recall_at_5"]))
        m_rank.append(float(mv["collapse"]["e_masked_eff_rank"]))
        c_rank.append(float(cv["collapse"]["e_masked_eff_rank"]))
        m_vcorr.append(float(mv["collapse"]["visual_anchor_corr"]))
        c_vcorr.append(float(cv["collapse"]["visual_anchor_corr"]))

    if base_eval is not None:
        append_eval_point(0, base_eval["splits"]["manga_val"], base_eval["splits"]["comix_val"])
    for rec in epochs:
        append_eval_point(int(rec["global_epoch"]), rec["manga_val"], rec["comix_val"])

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: Training Loss Components
    ax = axes[0, 0]
    loss_series = [
        ("total", "Total Loss", "#1f2937", "-"),
        ("homo_all", "Homomorphic (All-Bubble)", "#2563eb", "--"),
        ("homo_single", "Homomorphic (Single-Bubble)", "#0284c7", "-"),
        ("pred", "Visual Pred MSE", "#dc2626", "-"),
        ("sigreg", "SIGReg (Collapse)", "#7c3aed", "-."),
        ("vis_anchor", "Visual Anchor (x10)", "#059669", ":"),
    ]
    for key, label, color, style in loss_series:
        vals = [float(r["train"][key]) * (10.0 if key == "vis_anchor" else 1.0) for r in epochs]
        ax.plot(train_x, vals, marker="o", linewidth=2.2, label=label, color=color, linestyle=style)
    if unfreeze_x is not None:
        ax.axvline(unfreeze_x, color="#6b7280", linestyle="--", linewidth=1.2, alpha=0.8)
        ax.text(unfreeze_x + 0.04, ax.get_ylim()[1] * 0.94, "Unfreeze SigLIP2", fontsize=8.5)
    ax.set_title("Training Loss Components (Standardized SONAR Units)", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_xticks(train_x)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.2, frameon=True, loc="upper right")

    # Panel B: Homomorphic Subtraction Retrieval Progression
    ax = axes[0, 1]
    ax.plot(
        eval_x, m_homo_10, marker="o", linewidth=2.4, color="#2563eb", label="manga_val 1-in-10"
    )
    ax.plot(
        eval_x, c_homo_10, marker="s", linewidth=2.4, color="#ea580c", label="comix_val 1-in-10"
    )
    ax.plot(
        eval_x,
        m_homo_50,
        marker="o",
        linewidth=1.8,
        linestyle="--",
        color="#60a5fa",
        label="manga_val 1-in-50",
    )
    ax.plot(
        eval_x,
        c_homo_50,
        marker="s",
        linewidth=1.8,
        linestyle="--",
        color="#fb923c",
        label="comix_val 1-in-50",
    )
    cent_10 = float(baselines["splits"]["manga_val"]["centroid_1in10"]["recall_at_1"])
    cent_50 = float(baselines["splits"]["manga_val"]["centroid_1in50"]["recall_at_1"])
    ax.axhline(cent_10, color="#6b7280", linestyle=":", linewidth=1.3, label="Centroid 1-in-10")
    ax.axhline(cent_50, color="#9ca3af", linestyle=":", linewidth=1.1, label="Centroid 1-in-50")
    if unfreeze_x is not None:
        ax.axvline(unfreeze_x, color="#6b7280", linestyle="--", linewidth=1.2, alpha=0.8)
    for x_val, y_m, y_c in zip(eval_x, m_homo_10, c_homo_10, strict=True):
        ax.annotate(
            f"{y_m:.2f}",
            (x_val, y_m),
            textcoords="offset points",
            xytext=(0, 6),
            ha="center",
            fontsize=8,
        )
        ax.annotate(
            f"{y_c:.2f}",
            (x_val, y_c),
            textcoords="offset points",
            xytext=(0, -12),
            ha="center",
            fontsize=8,
        )
    ax.set_title("Homomorphic Subtraction: E_V(unmasked) - E_V(masked)", fontweight="bold")
    ax.set_xlabel("Epoch (0 = Untrained Base)")
    ax.set_ylabel("Retrieval Recall@1")
    ax.set_xticks(eval_x)
    ax.set_ylim(0.0, 1.04)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.0, frameon=True, loc="lower right")

    # Panel C: Pure Visual JEPA Prediction Progression
    ax = axes[1, 0]
    ax.plot(eval_x, m_pred_10, marker="o", linewidth=2.4, color="#2563eb", label="manga_val R@1")
    ax.plot(eval_x, c_pred_10, marker="s", linewidth=2.4, color="#ea580c", label="comix_val R@1")
    ax.plot(
        eval_x,
        m_pred_r5,
        marker="o",
        linewidth=1.8,
        linestyle="--",
        color="#60a5fa",
        label="manga_val R@5",
    )
    ax.plot(
        eval_x,
        c_pred_r5,
        marker="s",
        linewidth=1.8,
        linestyle="--",
        color="#fb923c",
        label="comix_val R@5",
    )
    cent_r5 = float(baselines["splits"]["manga_val"]["centroid_1in10"]["recall_at_5"])
    ax.axhline(cent_10, color="#6b7280", linestyle=":", linewidth=1.3, label="Centroid R@1")
    ax.axhline(cent_r5, color="#9ca3af", linestyle=":", linewidth=1.3, label="Centroid R@5")
    if unfreeze_x is not None:
        ax.axvline(unfreeze_x, color="#6b7280", linestyle="--", linewidth=1.2, alpha=0.8)
    ax.set_title("Pure Visual JEPA Prediction (1-in-10 Cloze, No Text Seen)", fontweight="bold")
    ax.set_xlabel("Epoch (0 = Untrained Base)")
    ax.set_ylabel("Recall")
    ax.set_xticks(eval_x)
    ax.set_ylim(0.0, 0.72)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.0, frameon=True, loc="center right")

    # Panel D: Collapse & Visual Retention Diagnostics
    ax = axes[1, 1]
    l1 = ax.plot(
        eval_x, m_rank, marker="o", linewidth=2.2, color="#7c3aed", label="manga_val Eff. Rank"
    )
    l2 = ax.plot(
        eval_x,
        c_rank,
        marker="s",
        linewidth=2.2,
        linestyle="--",
        color="#a78bfa",
        label="comix_val Eff. Rank",
    )
    ax.set_ylabel("e_masked Effective Rank (higher = no collapse)", color="#5b21b6")
    ax.set_xlabel("Epoch (0 = Untrained Base)")
    ax.set_xticks(eval_x)
    ax.set_ylim(0.0, max(m_rank + c_rank) * 1.18)
    ax.grid(True, alpha=0.3)

    ax2 = ax.twinx()
    l3 = ax2.plot(
        eval_x, m_vcorr, marker="^", linewidth=2.2, color="#059669", label="manga_val Anchor Corr"
    )
    l4 = ax2.plot(
        eval_x,
        c_vcorr,
        marker="v",
        linewidth=2.2,
        linestyle="--",
        color="#34d399",
        label="comix_val Anchor Corr",
    )
    ax2.set_ylabel("Cosine Corr vs. Frozen SigLIP2", color="#047857")
    ax2.set_ylim(0.0, 1.0)
    if unfreeze_x is not None:
        ax.axvline(unfreeze_x, color="#6b7280", linestyle="--", linewidth=1.2, alpha=0.8)
    ax.set_title("Collapse & Visual Retention Diagnostics (e_masked)", fontweight="bold")
    lines = l1 + l2 + l3 + l4
    ax.legend(lines, [str(line.get_label()) for line in lines], fontsize=8.0, loc="upper right")

    fig.suptitle(
        "CD-JEPA v1 Baseline: Losses, Retrieval Progression, and Collapse Diagnostics",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_final_eval_bars(
    eval_metrics: dict[str, Any],
    baselines: dict[str, Any],
    out_path: Path,
) -> None:
    split_order = [
        sp
        for sp in ("manga_val", "manga_test", "comix_val", "comix_test")
        if sp in eval_metrics["splits"]
    ]
    labels = [f"{sp}\n(zero-shot)" if sp.startswith("comix_") else sp for sp in split_order]
    x = np.arange(len(split_order))
    width = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    # Left: Homomorphic subtraction across all 4 splits
    ax = axes[0]
    h_r1_10 = [
        float(eval_metrics["splits"][sp]["homomorphic_single"]["cloze_1in10"]["recall_at_1"])
        for sp in split_order
    ]
    h_r1_50 = [
        float(eval_metrics["splits"][sp]["homomorphic_single"]["cloze_1in50"]["recall_at_1"])
        for sp in split_order
    ]
    h_cos = [
        float(eval_metrics["splits"][sp]["homomorphic_single"]["cosine"]) for sp in split_order
    ]

    b1 = ax.bar(x - width, h_r1_10, width, label="1-in-10 R@1", color="#2563eb")
    b2 = ax.bar(x, h_r1_50, width, label="1-in-50 R@1", color="#60a5fa")
    b3 = ax.bar(x + width, h_cos, width, label="Cosine Sim", color="#0ea5e9")
    ax.axhline(
        0.10, color="#6b7280", linestyle=":", linewidth=1.3, label="Centroid 1-in-10 (~0.10)"
    )
    ax.axhline(
        0.02, color="#9ca3af", linestyle="--", linewidth=1.1, label="Centroid 1-in-50 (~0.02)"
    )
    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            ax.annotate(
                f"{val:.2f}",
                (bar.get_x() + bar.get_width() / 2.0, val),
                textcoords="offset points",
                xytext=(0, 3),
                ha="center",
                fontsize=8,
            )
    ax.set_title("Homomorphic Subtraction (E_V(unmasked) - E_V(masked))", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.18)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.0, loc="upper center", ncol=3, frameon=True)

    # Right: Pure visual JEPA prediction vs Centroid across all 4 splits
    ax = axes[1]
    p_r1 = [
        float(eval_metrics["splits"][sp]["visual_pred"]["cloze_1in10"]["recall_at_1"])
        for sp in split_order
    ]
    c_r1 = [float(baselines["splits"][sp]["centroid_1in10"]["recall_at_1"]) for sp in split_order]
    p_r5 = [
        float(eval_metrics["splits"][sp]["visual_pred"]["cloze_1in10"]["recall_at_5"])
        for sp in split_order
    ]
    c_r5 = [float(baselines["splits"][sp]["centroid_1in10"]["recall_at_5"]) for sp in split_order]

    w2 = 0.19
    g1 = ax.bar(x - 1.5 * w2, c_r1, w2, label="Centroid R@1", color="#9ca3af")
    g2 = ax.bar(x - 0.5 * w2, p_r1, w2, label="CD-JEPA Pred R@1", color="#dc2626")
    g3 = ax.bar(x + 0.5 * w2, c_r5, w2, label="Centroid R@5", color="#d1d5db")
    g4 = ax.bar(x + 1.5 * w2, p_r5, w2, label="CD-JEPA Pred R@5", color="#f97316")
    for bars in (g1, g2, g3, g4):
        for bar in bars:
            val = bar.get_height()
            ax.annotate(
                f"{val:.2f}",
                (bar.get_x() + bar.get_width() / 2.0, val),
                textcoords="offset points",
                xytext=(0, 3),
                ha="center",
                fontsize=7.5,
            )
    ax.set_title("Pure Visual JEPA Prediction vs. Centroid (1-in-10 Cloze)", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Recall")
    ax.set_ylim(0.0, 0.78)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.0, loc="upper center", ncol=2, frameon=True)

    fig.suptitle(
        "CD-JEPA v1 Final Evaluation Across In-Domain Manga & Zero-Shot Held-Out CoMix Books",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def run_eval_plots(
    metrics_jsonl_paths: list[Path],
    eval_metrics_path: Path,
    baselines_path: Path,
    output_dir: Path,
    base_eval_path: Path | None = None,
    prefix: str = "v1",
) -> tuple[Path, Path]:
    epochs, base_eval = load_epoch_records(metrics_jsonl_paths, base_eval_path=base_eval_path)
    baselines = json.loads(baselines_path.read_text())
    eval_metrics = json.loads(eval_metrics_path.read_text())

    curves_path = output_dir / f"{prefix}_training_curves.png"
    bars_path = output_dir / f"{prefix}_final_eval_bars.png"
    plot_training_curves(epochs, base_eval, baselines, curves_path)
    plot_final_eval_bars(eval_metrics, baselines, bars_path)
    print(f"Saved training curves -> {curves_path}")
    print(f"Saved final eval bars -> {bars_path}")
    return curves_path, bars_path
