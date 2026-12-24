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
    title_prefix: str = "v1",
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
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.0, frameon=True, loc="upper left", ncol=2)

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
        f"CD-JEPA {title_prefix}: Losses, Retrieval Progression, and Collapse Diagnostics",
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
    title_prefix: str = "v1",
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
    ax.set_ylim(0.0, 1.08)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.0, loc="upper center", ncol=2, frameon=True)

    fig.suptitle(
        f"CD-JEPA {title_prefix}: Final Eval Across In-Domain Manga & Zero-Shot CoMix Books",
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
    plot_training_curves(epochs, base_eval, baselines, curves_path, title_prefix=prefix)
    plot_final_eval_bars(eval_metrics, baselines, bars_path, title_prefix=prefix)
    print(f"Saved training curves -> {curves_path}")
    print(f"Saved final eval bars -> {bars_path}")
    return curves_path, bars_path


def plot_ablation_comparison(
    run_specs: list[tuple[str, Path]],
    baselines_path: Path,
    out_path: Path,
) -> Path:
    if not run_specs:
        raise ValueError("At least one (label, eval_metrics_path) pair is required")

    baselines = json.loads(baselines_path.read_text())
    loaded = [(label, json.loads(path.read_text())) for label, path in run_specs]
    labels = [item[0] for item in loaded]
    x = np.arange(len(labels))
    width = 0.34

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    # Panel 1: Homomorphic 1-in-10 R@1 on manga_test and comix_test
    ax = axes[0]
    m_h = [
        float(d["splits"]["manga_test"]["homomorphic_single"]["cloze_1in10"]["recall_at_1"])
        for _, d in loaded
    ]
    c_h = [
        float(d["splits"]["comix_test"]["homomorphic_single"]["cloze_1in10"]["recall_at_1"])
        for _, d in loaded
    ]
    b1 = ax.bar(x - width / 2, m_h, width, label="manga_test", color="#2563eb")
    b2 = ax.bar(x + width / 2, c_h, width, label="comix_test (zero-shot)", color="#ea580c")
    ax.axhline(0.10, color="#6b7280", linestyle=":", linewidth=1.2, label="Centroid (~0.10)")
    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            ax.annotate(
                f"{val:.3f}",
                (bar.get_x() + bar.get_width() / 2.0, val),
                textcoords="offset points",
                xytext=(0, 3),
                ha="center",
                fontsize=8,
            )
    ax.set_title("Homomorphic 1-in-10 R@1", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5, rotation=10)
    ax.set_ylim(0.0, 1.18)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.0, loc="upper center", ncol=2, frameon=True)

    # Panel 2: Pure Visual JEPA Prediction 1-in-10 R@1 and R@5 on manga_test
    ax = axes[1]
    m_p1 = [
        float(d["splits"]["manga_test"]["visual_pred"]["cloze_1in10"]["recall_at_1"])
        for _, d in loaded
    ]
    c_p1 = [
        float(d["splits"]["comix_test"]["visual_pred"]["cloze_1in10"]["recall_at_1"])
        for _, d in loaded
    ]
    m_p5 = [
        float(d["splits"]["manga_test"]["visual_pred"]["cloze_1in10"]["recall_at_5"])
        for _, d in loaded
    ]
    w3 = 0.25
    g1 = ax.bar(x - w3, m_p1, w3, label="manga_test R@1", color="#dc2626")
    g2 = ax.bar(x, c_p1, w3, label="comix_test R@1", color="#f97316")
    g3 = ax.bar(x + w3, m_p5, w3, label="manga_test R@5", color="#fb7185")
    cent_r1 = float(baselines["splits"]["manga_test"]["centroid_1in10"]["recall_at_1"])
    cent_r5 = float(baselines["splits"]["manga_test"]["centroid_1in10"]["recall_at_5"])
    ax.axhline(cent_r1, color="#6b7280", linestyle=":", linewidth=1.2, label="Centroid R@1")
    ax.axhline(cent_r5, color="#9ca3af", linestyle="--", linewidth=1.1, label="Centroid R@5")
    for bars in (g1, g2, g3):
        for bar in bars:
            val = bar.get_height()
            ax.annotate(
                f"{val:.3f}",
                (bar.get_x() + bar.get_width() / 2.0, val),
                textcoords="offset points",
                xytext=(0, 3),
                ha="center",
                fontsize=7.5,
            )
    ax.set_title("Pure Visual JEPA Prediction (1-in-10)", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5, rotation=10)
    ax.set_ylim(0.0, 1.12)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper center", ncol=2, frameon=True)

    # Panel 3: Effective Rank and Visual Anchor Correlation on manga_test
    ax = axes[2]
    ranks = [float(d["splits"]["manga_test"]["collapse"]["e_masked_eff_rank"]) for _, d in loaded]
    corrs = [float(d["splits"]["manga_test"]["collapse"]["visual_anchor_corr"]) for _, d in loaded]
    r_bars = ax.bar(x - width / 2, ranks, width, label="Eff. Rank (left)", color="#7c3aed")
    ax.set_ylabel("Effective Rank", color="#5b21b6")
    ax.set_ylim(0.0, max(ranks) * 1.35)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5, rotation=10)
    ax.grid(True, axis="y", alpha=0.3)
    for bar in r_bars:
        val = bar.get_height()
        ax.annotate(
            f"{val:.0f}",
            (bar.get_x() + bar.get_width() / 2.0, val),
            textcoords="offset points",
            xytext=(0, 3),
            ha="center",
            fontsize=8,
        )

    ax2 = ax.twinx()
    c_bars = ax2.bar(x + width / 2, corrs, width, label="Anchor Corr (right)", color="#059669")
    ax2.set_ylabel("Visual Anchor Corr", color="#047857")
    ax2.set_ylim(0.0, 1.15)
    for bar in c_bars:
        val = bar.get_height()
        ax2.annotate(
            f"{val:.2f}",
            (bar.get_x() + bar.get_width() / 2.0, val),
            textcoords="offset points",
            xytext=(0, 3),
            ha="center",
            fontsize=8,
        )
    ax.set_title("Collapse & Visual Retention (manga_test)", fontweight="bold")
    handles1, labels1 = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(handles1 + handles2, labels1 + labels2, fontsize=8.0, loc="upper center", ncol=2)

    fig.suptitle(
        "CD-JEPA Anti-Averaging Regularization Ablation Comparison",
        fontsize=13.0,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Saved ablation comparison -> {out_path}")
    return out_path


def load_jsonl_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        stripped = line.strip()
        if stripped:
            records.append(json.loads(stripped))
    return records


def plot_ablation_loss_curves(
    warmup_metrics_path: Path,
    arm_specs: list[tuple[str, Path, Path | None]],
    baselines_path: Path,
    out_path: Path,
    base_eval_path: Path | None = None,
    batch_size: int = 32,
) -> Path:
    if not arm_specs:
        raise ValueError("At least one (label, metrics_jsonl, step_losses_jsonl) arm is required")

    warmup_records = load_jsonl_records(warmup_metrics_path)
    baselines = json.loads(baselines_path.read_text())
    base_eval = (
        json.loads(base_eval_path.read_text())
        if base_eval_path is not None and base_eval_path.exists()
        else None
    )

    palette = ["#4b5563", "#7c3aed", "#dc2626", "#2563eb", "#059669"]
    markers = ["o", "s", "^", "D", "v"]

    arms: list[dict[str, Any]] = []
    max_epoch = len(warmup_records)
    for idx, (label, metrics_path, step_path) in enumerate(arm_specs):
        joint_records = load_jsonl_records(metrics_path)
        combined = [dict(r) for r in warmup_records] + [dict(r) for r in joint_records]
        for ep_idx, rec in enumerate(combined, start=1):
            rec["global_epoch"] = ep_idx
        max_epoch = max(max_epoch, len(combined))
        step_records = (
            load_jsonl_records(step_path) if step_path is not None and step_path.exists() else []
        )
        arms.append(
            {
                "label": label,
                "epochs": combined,
                "steps": step_records,
                "color": palette[idx % len(palette)],
                "marker": markers[idx % len(markers)],
            }
        )

    unfreeze_x = float(len(warmup_records)) + 0.5
    all_train_epochs = list(range(1, max_epoch + 1))
    all_eval_epochs = ([0] if base_eval is not None else []) + all_train_epochs

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.6), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    # Panel A (0, 0): Homomorphic training losses across ablation arms
    ax = axes[0, 0]
    for arm in arms:
        xs = [int(r["global_epoch"]) for r in arm["epochs"]]
        hs = [float(r["train"]["homo_single"]) for r in arm["epochs"]]
        ha = [float(r["train"]["homo_all"]) for r in arm["epochs"]]
        ax.plot(
            xs,
            hs,
            marker=arm["marker"],
            linewidth=2.2,
            color=arm["color"],
            linestyle="-",
            label=f"{arm['label']} (single)",
        )
        ax.plot(
            xs,
            ha,
            marker=arm["marker"],
            linewidth=1.6,
            color=arm["color"],
            linestyle="--",
            alpha=0.75,
            label=f"{arm['label']} (all)",
        )
    ax.axvline(unfreeze_x, color="#6b7280", linestyle=":", linewidth=1.2)
    ax.set_title("Homomorphic Training Losses (Single & All)", fontweight="bold")
    ax.set_xlabel("Epoch (1 = Shared Warmup, 2-3 = Joint)")
    ax.set_ylabel("MSE Loss (Standardized SONAR)")
    ax.set_xticks(all_train_epochs)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.3, ncol=2, frameon=True, loc="upper right")

    # Panel B (0, 1): Visual Predictor MSE Loss across ablation arms
    ax = axes[0, 1]
    for arm in arms:
        xs = [int(r["global_epoch"]) for r in arm["epochs"]]
        pred = [float(r["train"]["pred"]) for r in arm["epochs"]]
        ax.plot(
            xs,
            pred,
            marker=arm["marker"],
            linewidth=2.4,
            color=arm["color"],
            label=arm["label"],
        )
        ax.annotate(
            f"{pred[-1]:.3f}",
            (xs[-1], pred[-1]),
            textcoords="offset points",
            xytext=(6, 0),
            va="center",
            fontsize=8.0,
            color=arm["color"],
        )
    ax.axvline(unfreeze_x, color="#6b7280", linestyle=":", linewidth=1.2)
    ax.set_title("Visual Predictor MSE Loss (Lower MSE != Better)", fontweight="bold")
    ax.set_xlabel("Epoch (1 = Shared Warmup, 2-3 = Joint)")
    ax.set_ylabel("Predictor MSE Loss")
    ax.set_xticks(all_train_epochs)
    ax.set_xlim(0.85, max_epoch + 0.42)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.2, frameon=True, loc="lower left")

    # Panel C (0, 2): 50-step Regularizer & SIGReg Curves (Joint Fine-Tuning)
    ax = axes[0, 2]
    ax2 = ax.twinx()
    has_left = False
    has_right = False
    for arm in arms:
        steps = arm["steps"]
        if not steps:
            continue
        sx = [int(s["global_step"]) for s in steps]
        preg = [float(s["pred_reg"]) for s in steps]
        max_preg = max(preg)
        if max_preg > 1.0:
            ax.plot(
                sx,
                preg,
                linewidth=2.3,
                color=arm["color"],
                label=f"{arm['label']} pred_reg (left)",
            )
            has_left = True
        elif max_preg > 0.0:
            ax2.plot(
                sx,
                preg,
                linewidth=2.1,
                color=arm["color"],
                linestyle="-",
                label=f"{arm['label']} pred_reg (right)",
            )
            has_right = True
    # Also plot e_masked SIGReg from the first arm that has step logs.
    for arm in arms:
        if arm["steps"]:
            sx = [int(s["global_step"]) for s in arm["steps"]]
            sig = [float(s["sigreg"]) for s in arm["steps"]]
            ax2.plot(
                sx,
                sig,
                linewidth=1.8,
                color="#059669",
                linestyle="--",
                label="e_masked SIGReg (right)",
            )
            has_right = True
            break
    if has_left:
        chance = float(np.log(batch_size))
        ax.axhline(
            chance,
            color="#9ca3af",
            linestyle=":",
            linewidth=1.3,
            label=f"InfoNCE chance ln({batch_size})={chance:.2f}",
        )
        ax.set_ylabel("InfoNCE Loss (nats)", color="#b91c1c")
    else:
        ax.set_ylabel("Predictor Regularizer")
    if has_right:
        ax2.set_ylabel("SIGReg Statistic", color="#5b21b6")
        ax2.set_ylim(0.0, 0.32)
    ax.set_title("50-Step Regularizer Losses (Joint Epochs 2-3)", fontweight="bold")
    ax.set_xlabel("Joint Training Step")
    ax.grid(True, alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    if h1 or h2:
        ax.legend(h1 + h2, l1 + l2, fontsize=7.6, frameon=True, loc="upper right")

    cent_r1 = float(baselines["splits"]["manga_val"]["centroid_1in10"]["recall_at_1"])
    cent_r5 = float(baselines["splits"]["manga_val"]["centroid_1in10"]["recall_at_5"])

    # Panel D (1, 0): Validation Homomorphic 1-in-10 R@1
    ax = axes[1, 0]
    for arm in arms:
        eval_xs: list[int] = []
        mv_vals: list[float] = []
        cv_vals: list[float] = []
        if base_eval is not None:
            eval_xs.append(0)
            mv_vals.append(
                float(
                    base_eval["splits"]["manga_val"]["homomorphic_single"]["cloze_1in10"][
                        "recall_at_1"
                    ]
                )
            )
            cv_vals.append(
                float(
                    base_eval["splits"]["comix_val"]["homomorphic_single"]["cloze_1in10"][
                        "recall_at_1"
                    ]
                )
            )
        for rec in arm["epochs"]:
            eval_xs.append(int(rec["global_epoch"]))
            mv_vals.append(
                float(rec["manga_val"]["homomorphic_single"]["cloze_1in10"]["recall_at_1"])
            )
            cv_vals.append(
                float(rec["comix_val"]["homomorphic_single"]["cloze_1in10"]["recall_at_1"])
            )
        ax.plot(
            eval_xs,
            mv_vals,
            marker=arm["marker"],
            linewidth=2.2,
            color=arm["color"],
            label=f"{arm['label']} manga_val",
        )
        ax.plot(
            eval_xs,
            cv_vals,
            marker=arm["marker"],
            linewidth=1.6,
            linestyle="--",
            color=arm["color"],
            alpha=0.75,
            label=f"{arm['label']} comix_val",
        )
    ax.axhline(cent_r1, color="#6b7280", linestyle=":", linewidth=1.2, label="Centroid (~0.10)")
    ax.axvline(unfreeze_x, color="#6b7280", linestyle=":", linewidth=1.2)
    ax.set_title("Val Homomorphic 1-in-10 R@1 (Preserved)", fontweight="bold")
    ax.set_xlabel("Epoch (0 = Untrained Base)")
    ax.set_ylabel("Recall@1")
    ax.set_xticks(all_eval_epochs)
    ax.set_ylim(0.0, 1.04)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.3, ncol=2, frameon=True, loc="lower right")

    # Panel E (1, 1): Validation Visual Prediction 1-in-10 R@1
    ax = axes[1, 1]
    for arm in arms:
        eval_xs = []
        mv_vals = []
        cv_vals = []
        if base_eval is not None:
            eval_xs.append(0)
            mv_vals.append(
                float(base_eval["splits"]["manga_val"]["visual_pred"]["cloze_1in10"]["recall_at_1"])
            )
            cv_vals.append(
                float(base_eval["splits"]["comix_val"]["visual_pred"]["cloze_1in10"]["recall_at_1"])
            )
        for rec in arm["epochs"]:
            eval_xs.append(int(rec["global_epoch"]))
            mv_vals.append(float(rec["manga_val"]["visual_pred"]["cloze_1in10"]["recall_at_1"]))
            cv_vals.append(float(rec["comix_val"]["visual_pred"]["cloze_1in10"]["recall_at_1"]))
        ax.plot(
            eval_xs,
            mv_vals,
            marker=arm["marker"],
            linewidth=2.3,
            color=arm["color"],
            label=f"{arm['label']} manga_val",
        )
        ax.plot(
            eval_xs,
            cv_vals,
            marker=arm["marker"],
            linewidth=1.7,
            linestyle="--",
            color=arm["color"],
            alpha=0.75,
            label=f"{arm['label']} comix_val",
        )
        ax.annotate(
            f"{mv_vals[-1]:.3f}",
            (eval_xs[-1], mv_vals[-1]),
            textcoords="offset points",
            xytext=(6, 0),
            va="center",
            fontsize=8.0,
            color=arm["color"],
        )
    ax.axhline(cent_r1, color="#6b7280", linestyle=":", linewidth=1.2, label="Centroid (~0.10)")
    ax.axvline(unfreeze_x, color="#6b7280", linestyle=":", linewidth=1.2)
    ax.set_title("Val Pure Visual Prediction 1-in-10 R@1", fontweight="bold")
    ax.set_xlabel("Epoch (0 = Untrained Base)")
    ax.set_ylabel("Recall@1")
    ax.set_xticks(all_eval_epochs)
    ax.set_xlim(min(all_eval_epochs) - 0.15, max_epoch + 0.48)
    ax.set_ylim(0.0, 0.39)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.3, ncol=2, frameon=True, loc="upper left")

    # Panel F (1, 2): Validation Visual Prediction 1-in-10 R@5
    ax = axes[1, 2]
    for arm in arms:
        eval_xs = []
        mv_vals = []
        cv_vals = []
        if base_eval is not None:
            eval_xs.append(0)
            mv_vals.append(
                float(base_eval["splits"]["manga_val"]["visual_pred"]["cloze_1in10"]["recall_at_5"])
            )
            cv_vals.append(
                float(base_eval["splits"]["comix_val"]["visual_pred"]["cloze_1in10"]["recall_at_5"])
            )
        for rec in arm["epochs"]:
            eval_xs.append(int(rec["global_epoch"]))
            mv_vals.append(float(rec["manga_val"]["visual_pred"]["cloze_1in10"]["recall_at_5"]))
            cv_vals.append(float(rec["comix_val"]["visual_pred"]["cloze_1in10"]["recall_at_5"]))
        ax.plot(
            eval_xs,
            mv_vals,
            marker=arm["marker"],
            linewidth=2.3,
            color=arm["color"],
            label=f"{arm['label']} manga_val",
        )
        ax.plot(
            eval_xs,
            cv_vals,
            marker=arm["marker"],
            linewidth=1.7,
            linestyle="--",
            color=arm["color"],
            alpha=0.75,
            label=f"{arm['label']} comix_val",
        )
        ax.annotate(
            f"{mv_vals[-1]:.3f}",
            (eval_xs[-1], mv_vals[-1]),
            textcoords="offset points",
            xytext=(6, 0),
            va="center",
            fontsize=8.0,
            color=arm["color"],
        )
    ax.axhline(cent_r5, color="#6b7280", linestyle=":", linewidth=1.2, label="Centroid (~0.50)")
    ax.axvline(unfreeze_x, color="#6b7280", linestyle=":", linewidth=1.2)
    ax.set_title("Val Pure Visual Prediction 1-in-10 R@5", fontweight="bold")
    ax.set_xlabel("Epoch (0 = Untrained Base)")
    ax.set_ylabel("Recall@5")
    ax.set_xticks(all_eval_epochs)
    ax.set_xlim(min(all_eval_epochs) - 0.15, max_epoch + 0.48)
    ax.set_ylim(0.42, 0.92)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.3, ncol=2, frameon=True, loc="upper left")

    fig.suptitle(
        "CD-JEPA Anti-Averaging Ablation: Training Loss Curves & Validation Retrieval Progression",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Saved ablation loss curves -> {out_path}")
    return out_path


PAGE_MODE_STYLE: tuple[tuple[str, str, str, str], ...] = (
    ("blind_single", "Blind Single (Target Only)", "#64748b", "o"),
    ("silent_page", "Silent Page (Visual Only)", "#0ea5e9", "s"),
    ("causal_context", "Causal Page Context", "#f59e0b", "^"),
    ("bidirectional_infill", "Bidirectional Page Infill", "#dc2626", "D"),
)


def plot_page_training_curves(
    metrics_jsonl_path: Path,
    baselines_path: Path,
    out_path: Path,
    v3_eval_metrics_path: Path | None = None,
    title_prefix: str = "v4",
) -> Path:
    records = load_jsonl_records(metrics_jsonl_path)
    if not records:
        raise ValueError(f"No epoch records found in {metrics_jsonl_path}")

    baselines = json.loads(baselines_path.read_text())
    v3_eval = (
        json.loads(v3_eval_metrics_path.read_text())
        if v3_eval_metrics_path is not None and v3_eval_metrics_path.exists()
        else None
    )
    epochs = [int(r["epoch"]) for r in records]

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.6), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    # Panel A (0, 0): Training losses and positive/hard-negative cosine similarity
    ax = axes[0, 0]
    l_tot = ax.plot(
        epochs,
        [float(r["train"]["total"]) for r in records],
        marker="o",
        linewidth=2.3,
        color="#1f2937",
        label="Total Loss (left)",
    )
    l_mse = ax.plot(
        epochs,
        [float(r["train"]["mse"]) for r in records],
        marker="s",
        linewidth=2.0,
        color="#2563eb",
        label="MSE Loss (left)",
    )
    l_nce = ax.plot(
        epochs,
        [float(r["train"]["infonce"]) for r in records],
        marker="^",
        linewidth=2.0,
        color="#dc2626",
        label="InfoNCE Loss (left)",
    )
    ax.set_title("Page-Context Predictor Training Losses & Contrastive Margin", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_xticks(epochs)
    ax.grid(True, alpha=0.3)

    ax2 = ax.twinx()
    l_pos = ax2.plot(
        epochs,
        [float(r["train"]["infonce_pos_cos"]) for r in records],
        marker="D",
        linewidth=1.8,
        linestyle="--",
        color="#059669",
        label="Pos Cos (right)",
    )
    l_neg = ax2.plot(
        epochs,
        [float(r["train"]["infonce_hard_neg_cos"]) for r in records],
        marker="v",
        linewidth=1.8,
        linestyle=":",
        color="#9333ea",
        label="Hard Neg Cos (right)",
    )
    ax2.set_ylabel("Cosine Similarity", color="#047857")
    ax2.set_ylim(0.0, 0.75)
    lines = l_tot + l_mse + l_nce + l_pos + l_neg
    ax.legend(lines, [str(ln.get_label()) for ln in lines], fontsize=7.8, loc="upper right")

    panel_specs = (
        (
            axes[0, 1],
            "manga_val",
            "cloze_1in10",
            "manga_val 1-in-10 Cloze R@1 by Context Mode",
            float(baselines["splits"]["manga_val"]["centroid_1in10"]["recall_at_1"]),
        ),
        (
            axes[1, 0],
            "manga_val",
            "cloze_1in50",
            "manga_val 1-in-50 Cloze R@1 by Context Mode",
            float(baselines["splits"]["manga_val"]["centroid_1in50"]["recall_at_1"]),
        ),
        (
            axes[1, 1],
            "comix_val",
            "cloze_1in10",
            "comix_val (Zero-Shot) 1-in-10 Cloze R@1 by Context Mode",
            float(baselines["splits"]["comix_val"]["centroid_1in10"]["recall_at_1"]),
        ),
    )

    best_epoch = max(records, key=lambda r: float(r.get("selection_score", 0.0)))["epoch"]

    for ax, split_name, cloze_key, title, cent_val in panel_specs:
        y_max = cent_val
        end_labels: list[tuple[float, str, str]] = []
        for mode_key, label, color, marker in PAGE_MODE_STYLE:
            vals = [
                float(r["val"][split_name][mode_key][cloze_key]["recall_at_1"]) for r in records
            ]
            y_max = max(y_max, max(vals))
            ax.plot(epochs, vals, marker=marker, linewidth=2.3, color=color, label=label)
            end_labels.append((vals[-1], f"{vals[-1]:.3f}", color))
        if v3_eval is not None and split_name in v3_eval.get("splits", {}):
            v3_val = float(v3_eval["splits"][split_name]["visual_pred"][cloze_key]["recall_at_1"])
            y_max = max(y_max, v3_val)
            ax.axhline(
                v3_val,
                color="#111827",
                linestyle="--",
                linewidth=1.4,
                label=f"v3 Single-Panel ({v3_val:.3f})",
            )
        ax.axvline(
            int(best_epoch),
            color="#6b7280",
            linestyle="-.",
            linewidth=1.1,
            alpha=0.65,
            label=f"Best Checkpoint (Ep {best_epoch})",
        )
        ax.axhline(
            cent_val,
            color="#9ca3af",
            linestyle=":",
            linewidth=1.3,
            label=f"Centroid ({cent_val:.2f})",
        )
        y_top = min(1.0, y_max * 1.24)
        min_gap = y_top * 0.042
        placed: list[tuple[float, str, str]] = []
        for raw_y, text, color in sorted(end_labels, key=lambda item: item[0]):
            adj_y = raw_y
            if placed and adj_y - placed[-1][0] < min_gap:
                adj_y = placed[-1][0] + min_gap
            placed.append((adj_y, text, color))
        for adj_y, text, color in placed:
            ax.annotate(
                text,
                (epochs[-1], adj_y),
                textcoords="offset points",
                xytext=(6, 0),
                va="center",
                fontsize=7.8,
                color=color,
            )
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Recall@1")
        ax.set_xticks(epochs)
        ax.set_xlim(min(epochs) - 0.15, max(epochs) + 0.72)
        ax.set_ylim(0.0, y_top)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.4, frameon=True, loc="lower right")

    fig.suptitle(
        f"CD-JEPA {title_prefix} Page-Context Predictor: Training Curves & Multi-Mode Validation",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Saved page training curves -> {out_path}")
    return out_path


def plot_page_eval_bars(
    eval_page_metrics_path: Path,
    baselines_path: Path,
    out_path: Path,
    v3_eval_metrics_path: Path | None = None,
    title_prefix: str = "v4",
) -> Path:
    eval_page = json.loads(eval_page_metrics_path.read_text())
    baselines = json.loads(baselines_path.read_text())
    v3_eval = (
        json.loads(v3_eval_metrics_path.read_text())
        if v3_eval_metrics_path is not None and v3_eval_metrics_path.exists()
        else None
    )

    split_order = [
        sp
        for sp in ("manga_val", "manga_test", "comix_val", "comix_test")
        if sp in eval_page["splits"]
    ]
    split_labels = [f"{sp}\n(zero-shot)" if sp.startswith("comix_") else sp for sp in split_order]
    x = np.arange(len(split_order))

    series_specs: list[tuple[str, str, str]] = []
    if v3_eval is not None:
        series_specs.append(("v3_single", "v3 Single-Panel", "#94a3b8"))
    for mode_key, label, color, _ in PAGE_MODE_STYLE:
        short_label = label.split(" (")[0]
        series_specs.append((mode_key, short_label, color))

    n_series = len(series_specs)
    bar_w = 0.78 / n_series
    offsets = (np.arange(n_series) - (n_series - 1) / 2.0) * bar_w

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.6), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    metric_panels = (
        ("cloze_1in10", "1-in-10 Cloze R@1 (Cosine)", "centroid_1in10"),
        ("cloze_1in50", "1-in-50 Cloze R@1 (Cosine)", "centroid_1in50"),
        ("cloze_1in10_l2", "1-in-10 Cloze R@1 (Strict L2)", "centroid_1in10"),
    )

    for ax, (metric_key, title, base_key) in zip(axes, metric_panels, strict=True):
        panel_max = 0.1
        for idx, (series_key, label, color) in enumerate(series_specs):
            vals: list[float] = []
            for sp in split_order:
                if series_key == "v3_single":
                    assert v3_eval is not None
                    vp = v3_eval["splits"][sp]["visual_pred"]
                    vals.append(float(vp[metric_key]["recall_at_1"]) if metric_key in vp else 0.0)
                else:
                    vals.append(
                        float(eval_page["splits"][sp][series_key][metric_key]["recall_at_1"])
                    )
            panel_max = max(panel_max, max(vals))
            bars = ax.bar(x + offsets[idx], vals, bar_w, label=label, color=color)
            for bar in bars:
                val = bar.get_height()
                if val > 0.0:
                    ax.annotate(
                        f"{val:.2f}",
                        (bar.get_x() + bar.get_width() / 2.0, val),
                        textcoords="offset points",
                        xytext=(0, 3),
                        ha="center",
                        va="bottom",
                        rotation=90,
                        fontsize=7.2,
                    )
        cent_val = float(baselines["splits"][split_order[0]][base_key]["recall_at_1"])
        ax.axhline(
            cent_val,
            color="#6b7280",
            linestyle=":",
            linewidth=1.2,
            label=f"Centroid (~{cent_val:.2f})",
        )
        ax.set_title(title, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(split_labels, fontsize=8.8)
        ax.set_ylabel("Recall@1")
        ax.set_ylim(0.0, min(1.05, panel_max * 1.36))
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=7.4, frameon=True, loc="upper right", ncol=2)

    fig.suptitle(
        f"CD-JEPA {title_prefix}: Dialogue Prediction Across Context Regimes"
        " (In-Domain & Zero-Shot)",
        fontsize=13.2,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Saved page eval bars -> {out_path}")
    return out_path


def run_page_eval_plots(
    metrics_jsonl_path: Path,
    eval_page_metrics_path: Path,
    baselines_path: Path,
    output_dir: Path,
    v3_eval_metrics_path: Path | None = None,
    prefix: str = "v4",
) -> tuple[Path, Path]:
    curves_path = output_dir / f"{prefix}_page_training_curves.png"
    bars_path = output_dir / f"{prefix}_page_eval_bars.png"
    plot_page_training_curves(
        metrics_jsonl_path=metrics_jsonl_path,
        baselines_path=baselines_path,
        out_path=curves_path,
        v3_eval_metrics_path=v3_eval_metrics_path,
        title_prefix=prefix,
    )
    plot_page_eval_bars(
        eval_page_metrics_path=eval_page_metrics_path,
        baselines_path=baselines_path,
        out_path=bars_path,
        v3_eval_metrics_path=v3_eval_metrics_path,
        title_prefix=prefix,
    )
    return curves_path, bars_path


def plot_flow_training_curves(
    metrics_jsonl_path: Path,
    out_path: Path,
    cfg_sweep: list[dict[str, float]] | None = None,
    title_prefix: str = "v5",
) -> Path:
    records = load_jsonl_records(metrics_jsonl_path)
    if not records:
        raise ValueError(f"No epoch records found in {metrics_jsonl_path}")

    epochs = [int(r["epoch"]) for r in records]
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.4), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    # Panel A (0, 0): Flow-matching velocity MSE and auxiliary InfoNCE
    ax = axes[0, 0]
    l_fm = ax.plot(
        epochs,
        [float(r["train"]["flow"]) for r in records],
        marker="o",
        linewidth=2.3,
        color="#2563eb",
        label="Flow MSE (left)",
    )
    ax.axhline(1.65, color="#9ca3af", linestyle=":", linewidth=1.3, label="Uncond. Gauss (~1.65)")
    ax.set_title("Rectified Flow Velocity Loss & Auxiliary InfoNCE", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Flow MSE", color="#1d4ed8")
    ax.set_xticks(epochs[::2] if len(epochs) > 10 else epochs)
    ax.grid(True, alpha=0.3)

    ax2 = ax.twinx()
    l_nce = ax2.plot(
        epochs,
        [float(r["train"]["infonce"]) for r in records],
        marker="^",
        linewidth=1.9,
        linestyle="--",
        color="#dc2626",
        label="Aux InfoNCE (right)",
    )
    ax2.set_ylabel("InfoNCE Loss", color="#b91c1c")
    lines = l_fm + l_nce
    ax.legend(lines, [str(ln.get_label()) for ln in lines], fontsize=8.0, loc="upper right")

    # Panel B (0, 1): manga_val single-sample Cloze R@1 (Cosine & Strict L2)
    ax = axes[0, 1]
    for mode_key, label, color, marker in PAGE_MODE_STYLE:
        vals = [
            float(r["val"]["manga_val"][mode_key]["sample_cloze_1in10"]["recall_at_1"])
            for r in records
        ]
        ax.plot(
            epochs,
            vals,
            marker=marker,
            linewidth=2.0,
            color=color,
            label=f"{label.split(' (')[0]} (Cos)",
        )
    l2_vals = [
        float(r["val"]["manga_val"]["bidirectional_infill"]["sample_cloze_1in10_l2"]["recall_at_1"])
        for r in records
    ]
    ax.plot(
        epochs,
        l2_vals,
        marker="x",
        linewidth=2.0,
        linestyle="--",
        color="#111827",
        label="Bidir Strict L2",
    )
    ax.axhline(
        0.234, color="#6b7280", linestyle=":", linewidth=1.2, label="v4 Bidir Strict L2 (0.234)"
    )
    ax.set_title("manga_val Single-Sample Flow Cloze 1-in-10 R@1 (cfg=2.0)", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Recall@1")
    ax.set_xticks(epochs[::2] if len(epochs) > 10 else epochs)
    ax.set_ylim(0.15, 0.36)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.6, frameon=True, loc="lower right", ncol=2)

    # Panel C (1, 0): SONAR manifold fidelity (norm ratio, sample cosine, homomorphic round-trip)
    ax = axes[1, 0]
    norm_r = [
        float(r["val"]["manga_val"]["bidirectional_infill"]["sample_norm_ratio"]) for r in records
    ]
    cos_v = [float(r["val"]["manga_val"]["bidirectional_infill"]["sample_cosine"]) for r in records]
    hrt_v = [
        float(r["val"]["manga_val"]["bidirectional_infill"]["homo_roundtrip_cos"]) for r in records
    ]
    l_n = ax.plot(
        epochs, norm_r, marker="o", linewidth=2.2, color="#7c3aed", label="Norm Ratio (left)"
    )
    ax.axhline(
        1.0, color="#7c3aed", linestyle=":", linewidth=1.2, alpha=0.7, label="Target Norm (1.00)"
    )
    ax.set_ylabel("Sample / True SONAR Norm", color="#5b21b6")
    ax.set_ylim(0.95, 1.15)
    ax.set_xlabel("Epoch")
    ax.set_xticks(epochs[::2] if len(epochs) > 10 else epochs)
    ax.grid(True, alpha=0.3)

    ax3 = ax.twinx()
    l_c = ax3.plot(
        epochs, cos_v, marker="s", linewidth=2.0, color="#059669", label="Sample Cos to GT (right)"
    )
    l_h = ax3.plot(
        epochs,
        hrt_v,
        marker="D",
        linewidth=2.0,
        color="#ea580c",
        label="Homo Round-Trip Cos (right)",
    )
    ax3.set_ylabel("Cosine Similarity", color="#047857")
    ax3.set_ylim(0.2, 0.85)
    ax.set_title("Native SONAR Manifold & Homomorphic Round-Trip Diagnostics", fontweight="bold")
    all_l = l_n + l_c + l_h
    ax.legend(all_l, [str(ln.get_label()) for ln in all_l], fontsize=7.8, loc="center right")

    # Panel D (1, 1): CFG scale trade-off (Cloze R@1 vs. Norm Ratio)
    ax = axes[1, 1]
    if cfg_sweep:
        gs = [float(item["cfg"]) for item in cfg_sweep]
        r1s = [float(item["r1_cos"]) for item in cfg_sweep]
        l2s = [float(item["r1_l2"]) for item in cfg_sweep]
        nrs = [float(item["norm_r"]) for item in cfg_sweep]
        l_r1 = ax.plot(
            gs, r1s, marker="o", linewidth=2.3, color="#dc2626", label="1-in-10 R@1 Cos (left)"
        )
        l_l2 = ax.plot(
            gs, l2s, marker="s", linewidth=2.3, color="#2563eb", label="1-in-10 R@1 L2 (left)"
        )
        ax.axhline(
            0.225, color="#6b7280", linestyle=":", linewidth=1.2, label="v4 Strict L2 (0.225)"
        )
        ax.set_ylabel("manga_test Cloze R@1")
        ax.set_ylim(0.15, 0.48)
        ax4 = ax.twinx()
        l_nr = ax4.plot(
            gs,
            nrs,
            marker="^",
            linewidth=2.0,
            linestyle="--",
            color="#7c3aed",
            label="Norm Ratio (right)",
        )
        ax4.axhline(1.0, color="#7c3aed", linestyle=":", linewidth=1.1, alpha=0.6)
        ax4.set_ylabel("Sample / True SONAR Norm", color="#5b21b6")
        ax4.set_ylim(0.90, 1.48)
        ax.set_title("CFG Sweep on manga_test: Sharpness vs. Norm Inflation", fontweight="bold")
        ax.set_xlabel("Classifier-Free Guidance Scale (CFG)")
        ax.grid(True, alpha=0.3)
        c_lines = l_r1 + l_l2 + l_nr
        ax.legend(c_lines, [str(ln.get_label()) for ln in c_lines], fontsize=7.8, loc="upper left")
    else:
        for mode_key, label, color, marker in PAGE_MODE_STYLE:
            vals = [
                float(r["val"]["comix_val"][mode_key]["sample_cloze_1in10"]["recall_at_1"])
                for r in records
            ]
            ax.plot(
                epochs, vals, marker=marker, linewidth=2.0, color=color, label=label.split(" (")[0]
            )
        ax.set_title("comix_val (Zero-Shot) Single-Sample Cloze 1-in-10 R@1", fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Recall@1")
        ax.set_xticks(epochs[::2] if len(epochs) > 10 else epochs)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.8, frameon=True, loc="lower right")

    fig.suptitle(
        f"CD-JEPA {title_prefix} Conditional Flow-Matching: Training Curves & CFG Trade-Off",
        fontsize=13.4,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Saved flow training curves -> {out_path}")
    return out_path


def plot_llm_eval_results(
    metrics_jsonl_path: Path,
    out_path: Path,
    eval_llm_metrics_path: Path | None = None,
    step_losses_path: Path | None = None,
    title_prefix: str = "v6",
) -> Path:
    records = load_jsonl_records(metrics_jsonl_path)
    if not records:
        raise ValueError(f"No epoch records found in {metrics_jsonl_path}")

    epochs = [int(r["epoch"]) for r in records]
    eval_data = (
        json.loads(eval_llm_metrics_path.read_text())
        if eval_llm_metrics_path is not None and eval_llm_metrics_path.exists()
        else None
    )
    step_records = (
        load_jsonl_records(step_losses_path)
        if step_losses_path is not None and step_losses_path.exists()
        else []
    )

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 9.8), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    # Panel A (0, 0): In-domain manga_val 4-mode PPL & training PPL
    ax = axes[0, 0]
    train_ppls = [float(r["train"]["ppl"]) for r in records]
    ax.plot(
        epochs,
        train_ppls,
        marker="x",
        linewidth=1.8,
        linestyle="--",
        color="#6b7280",
        label="Train PPL",
    )
    mv_vals_all = list(train_ppls)
    for mode_key, label, color, marker in PAGE_MODE_STYLE:
        vals = [float(r["val"]["manga_val"][mode_key]["ppl"]) for r in records]
        mv_vals_all.extend(vals)
        ax.plot(
            epochs,
            vals,
            marker=marker,
            linewidth=2.2,
            color=color,
            label=label.split(" (")[0],
        )
    mv_min, mv_max = min(mv_vals_all), max(mv_vals_all)
    mv_span = max(mv_max - mv_min, 1.0)
    ax.set_title("In-Domain manga_val 4-Mode Perplexity", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Perplexity (Lower is Better)")
    ax.set_xticks(epochs)
    ax.set_ylim(max(0.0, mv_min - 0.14 * mv_span), mv_max + 0.18 * mv_span)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.0, frameon=True, loc="upper right", ncol=2)

    # Panel B (0, 1): Zero-shot comix_val 4-mode PPL
    ax = axes[0, 1]
    cv_vals_all: list[float] = []
    for mode_key, label, color, marker in PAGE_MODE_STYLE:
        vals = [float(r["val"]["comix_val"][mode_key]["ppl"]) for r in records]
        cv_vals_all.extend(vals)
        ax.plot(
            epochs,
            vals,
            marker=marker,
            linewidth=2.2,
            color=color,
            label=label.split(" (")[0],
        )
    cv_min, cv_max = min(cv_vals_all), max(cv_vals_all)
    cv_span = max(cv_max - cv_min, 1.0)
    ax.set_title("Zero-Shot comix_val 4-Mode Perplexity", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Perplexity (Lower is Better)")
    ax.set_xticks(epochs)
    ax.set_ylim(max(0.0, cv_min - 0.14 * cv_span), cv_max + 0.22 * cv_span)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.0, frameon=True, loc="upper right", ncol=2)

    # Panel C (1, 0): Final held-out 4-split x 4-mode PPL (or step train PPL fallback)
    ax = axes[1, 0]
    if eval_data is not None and "splits" in eval_data:
        split_order = [
            sp
            for sp in ("manga_val", "manga_test", "comix_val", "comix_test")
            if sp in eval_data["splits"]
        ]
        split_labels = [
            sp.replace("_", "\n").replace("comix", "comix\n(0-shot)") for sp in split_order
        ]
        x = np.arange(len(split_order))
        width = 0.19
        offsets = np.linspace(-1.5 * width, 1.5 * width, len(PAGE_MODE_STYLE))
        panel_max = 0.0
        for offset, (mode_key, label, color, _) in zip(offsets, PAGE_MODE_STYLE, strict=True):
            vals = [float(eval_data["splits"][sp][mode_key]["ppl"]) for sp in split_order]
            panel_max = max(panel_max, max(vals) if vals else 0.0)
            bars = ax.bar(
                x + offset,
                vals,
                width=width,
                color=color,
                label=label.split(" (")[0],
                edgecolor="#111827",
                linewidth=0.5,
            )
            for bar in bars:
                val = bar.get_height()
                ax.annotate(
                    f"{val:.1f}",
                    (bar.get_x() + bar.get_width() / 2.0, val),
                    textcoords="offset points",
                    xytext=(0, 3),
                    ha="center",
                    va="bottom",
                    rotation=90,
                    fontsize=7.3,
                )
        ax.set_title("Final Best-Checkpoint Perplexity Across All Splits", fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(split_labels, fontsize=8.6)
        ax.set_ylabel("Perplexity (Lower is Better)")
        ax.set_ylim(0.0, panel_max * 1.28)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=7.6, frameon=True, loc="upper left", ncol=2)
    elif step_records:
        sx = [int(s["global_step"]) for s in step_records]
        sppl = [float(s["ppl"]) for s in step_records]
        ax.plot(sx, sppl, linewidth=2.0, color="#2563eb", label="Train Step PPL")
        ax.set_title("Training Perplexity Trajectory", fontweight="bold")
        ax.set_xlabel("Optimizer Step")
        ax.set_ylabel("Perplexity")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.0, frameon=True, loc="upper right")
    else:
        ax.axis("off")

    # Panel D (1, 1): Generated-dialogue SONAR Cloze R@1 and homomorphic round-trip cosine
    ax = axes[1, 1]
    if eval_data is not None and "splits" in eval_data:
        test_splits = [sp for sp in ("manga_test", "comix_test") if sp in eval_data["splits"]]
        if not test_splits:
            test_splits = list(eval_data["splits"].keys())[:2]
        mode_keys = [m[0] for m in PAGE_MODE_STYLE]
        mode_labels = [m[1].split(" (")[0] for m in PAGE_MODE_STYLE]
        x = np.arange(len(mode_keys))

        bar_series: list[tuple[str, str, list[float]]] = []
        hrt_series: list[tuple[str, str, list[float]]] = []
        split_styles = {
            "manga_test": ("#2563eb", "#93c5fd", "#dc2626"),
            "comix_test": ("#059669", "#6ee7b7", "#ea580c"),
        }
        for sp in test_splits:
            c_cos, c_l2, c_hrt = split_styles.get(sp, ("#7c3aed", "#c4b5fd", "#111827"))
            short_sp = sp.replace("_test", "")
            bar_series.append(
                (
                    f"{short_sp} R@1 Cos",
                    c_cos,
                    [
                        float(eval_data["splits"][sp][mk]["gen_cloze_1in10"]["recall_at_1"])
                        for mk in mode_keys
                    ],
                )
            )
            bar_series.append(
                (
                    f"{short_sp} R@1 L2",
                    c_l2,
                    [
                        float(eval_data["splits"][sp][mk]["gen_cloze_1in10_l2"]["recall_at_1"])
                        for mk in mode_keys
                    ],
                )
            )
            hrt_series.append(
                (
                    f"{short_sp} Homo RT Cos",
                    c_hrt,
                    [float(eval_data["splits"][sp][mk]["homo_roundtrip_cos"]) for mk in mode_keys],
                )
            )

        n_bars = len(bar_series)
        width = 0.72 / max(n_bars, 1)
        offsets = np.linspace(-0.36 + width / 2.0, 0.36 - width / 2.0, n_bars)
        max_r1 = 0.15
        for offset, (s_label, s_color, s_vals) in zip(offsets, bar_series, strict=True):
            max_r1 = max(max_r1, max(s_vals) if s_vals else 0.0)
            bars = ax.bar(
                x + offset,
                s_vals,
                width=width,
                color=s_color,
                label=s_label,
                edgecolor="#111827",
                linewidth=0.5,
            )
            for bar in bars:
                val = bar.get_height()
                ax.annotate(
                    f"{val:.2f}",
                    (bar.get_x() + bar.get_width() / 2.0, val),
                    textcoords="offset points",
                    xytext=(0, 3),
                    ha="center",
                    va="bottom",
                    rotation=90,
                    fontsize=7.0,
                )
        ax.axhline(0.10, color="#6b7280", linestyle=":", linewidth=1.2, label="Chance (0.10)")
        ax.set_title("Generated Text: Frozen SONAR Cloze R@1 & Homomorphic RT", fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(mode_labels, fontsize=8.8)
        ax.set_ylabel("Generated SONAR Cloze 1-in-10 R@1")
        ax.set_ylim(0.0, min(1.0, max_r1 * 2.15))
        ax.grid(True, axis="y", alpha=0.3)

        ax_r = ax.twinx()
        hrt_vals_all: list[float] = []
        for h_label, h_color, h_vals in hrt_series:
            hrt_vals_all.extend(h_vals)
            ax_r.plot(
                x,
                h_vals,
                marker="D",
                linewidth=2.0,
                linestyle="--",
                color=h_color,
                label=h_label,
            )
        h_min, h_max = min(hrt_vals_all), max(hrt_vals_all)
        ax_r.set_ylabel("Homomorphic Round-Trip Cosine", color="#b91c1c")
        ax_r.set_ylim(max(0.0, h_min - 0.34), min(1.02, h_max + 0.16))

        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax_r.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=7.1, frameon=True, loc="upper left", ncol=2)
    else:
        ax.axis("off")

    fig.suptitle(
        f"CD-JEPA {title_prefix} VL-JEPA Readout (Frozen Homomorphic E_V -> LoRA LLM Decoder)",
        fontsize=13.4,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Saved LLM eval results plot -> {out_path}")
    return out_path
