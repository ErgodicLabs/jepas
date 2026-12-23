import json
from pathlib import Path

import pytest
import torch

from cd_jepa.build_eval import rescale_embeddings_to_norm
from cd_jepa.cli import (
    generate_cli,
    handle_eval_ablation_curves,
    handle_eval_compare,
    handle_eval_plot,
    handle_eval_plot_flow,
    handle_eval_plot_llm,
    handle_eval_plot_page,
)
from cd_jepa.plots import (
    plot_ablation_comparison,
    plot_ablation_loss_curves,
    plot_flow_training_curves,
    plot_llm_eval_results,
    run_eval_plots,
    run_page_eval_plots,
)


def make_split_metrics(h_r1_10: float, h_r1_50: float, p_r1: float, p_r5: float) -> dict:
    return {
        "homomorphic_single": {
            "cosine": 0.5,
            "rel_l2": 0.8,
            "cloze_1in10": {"recall_at_1": h_r1_10, "recall_at_5": 0.9, "mrr": 0.7},
            "cloze_1in50": {"recall_at_1": h_r1_50, "recall_at_5": 0.8, "mrr": 0.6},
        },
        "homomorphic_all": {"cosine": 0.6},
        "visual_pred": {
            "cosine": 0.4,
            "cloze_1in10": {"recall_at_1": p_r1, "recall_at_5": p_r5, "mrr": 0.3},
            "cloze_1in50": {"recall_at_1": 0.03, "recall_at_5": 0.12, "mrr": 0.1},
        },
        "collapse": {
            "e_masked_std_mean": 0.7,
            "e_masked_eff_rank": 80.0,
            "visual_anchor_corr": 0.65,
        },
    }


def test_run_eval_plots_generates_pngs(tmp_path: Path) -> None:
    m1 = tmp_path / "m1.jsonl"
    m2 = tmp_path / "m2.jsonl"
    ep1 = {
        "epoch": 1,
        "backbone_trainable": False,
        "train": {
            "total": 3.5,
            "homo_single": 1.1,
            "homo_all": 3.6,
            "pred": 1.0,
            "sigreg": 0.22,
            "vis_anchor": 0.008,
        },
        "manga_val": make_split_metrics(0.40, 0.21, 0.12, 0.55),
        "comix_val": make_split_metrics(0.14, 0.03, 0.09, 0.50),
    }
    ep2 = {
        "epoch": 1,
        "backbone_trainable": True,
        "train": {
            "total": 2.4,
            "homo_single": 0.75,
            "homo_all": 2.1,
            "pred": 0.92,
            "sigreg": 0.13,
            "vis_anchor": 0.004,
        },
        "manga_val": make_split_metrics(0.86, 0.70, 0.14, 0.60),
        "comix_val": make_split_metrics(0.81, 0.52, 0.12, 0.57),
    }
    m1.write_text(json.dumps(ep1) + "\n")
    m2.write_text(json.dumps(ep2) + "\n")

    base_eval = tmp_path / "base.json"
    base_eval.write_text(
        json.dumps(
            {
                "epoch": 0,
                "splits": {
                    "manga_val": make_split_metrics(0.10, 0.02, 0.10, 0.49),
                    "comix_val": make_split_metrics(0.10, 0.02, 0.10, 0.49),
                },
            }
        )
    )
    baselines = tmp_path / "baselines.json"
    baselines.write_text(
        json.dumps(
            {
                "splits": {
                    sp: {
                        "centroid_1in10": {"recall_at_1": 0.10, "recall_at_5": 0.50},
                        "centroid_1in50": {"recall_at_1": 0.02},
                    }
                    for sp in ("manga_val", "manga_test", "comix_val", "comix_test")
                }
            }
        )
    )
    eval_metrics = tmp_path / "eval_metrics.json"
    eval_metrics.write_text(
        json.dumps(
            {
                "splits": {
                    "manga_val": make_split_metrics(0.90, 0.78, 0.14, 0.61),
                    "manga_test": make_split_metrics(0.88, 0.74, 0.14, 0.60),
                    "comix_val": make_split_metrics(0.83, 0.57, 0.12, 0.57),
                    "comix_test": make_split_metrics(0.83, 0.60, 0.12, 0.59),
                }
            }
        )
    )

    curves, bars = run_eval_plots(
        metrics_jsonl_paths=[m1, m2],
        eval_metrics_path=eval_metrics,
        baselines_path=baselines,
        output_dir=tmp_path / "out",
        base_eval_path=base_eval,
        prefix="test",
    )
    assert curves.exists() and curves.stat().st_size > 1000
    assert bars.exists() and bars.stat().st_size > 1000


def test_cli_parses_eval_plot() -> None:
    parser = generate_cli()
    args = parser.parse_args(
        [
            "eval",
            "plot",
            "--metrics-jsonl",
            "a.jsonl",
            "b.jsonl",
            "--eval-metrics",
            "eval.json",
        ]
    )
    assert args.func is handle_eval_plot
    assert args.metrics_jsonl == [Path("a.jsonl"), Path("b.jsonl")]
    assert args.eval_metrics == Path("eval.json")


def test_rescale_embeddings_to_norm() -> None:
    vecs = torch.tensor([[3.0, 4.0], [0.0, 10.0]])
    scaled = rescale_embeddings_to_norm(vecs, target_norm=0.215)
    norms = scaled.norm(dim=-1)
    assert norms[0].item() == pytest.approx(0.215, abs=1e-5)
    assert norms[1].item() == pytest.approx(0.215, abs=1e-5)


def test_plot_ablation_comparison_and_cli(tmp_path: Path) -> None:
    baselines = tmp_path / "baselines.json"
    baselines.write_text(
        json.dumps(
            {
                "splits": {
                    sp: {
                        "centroid_1in10": {"recall_at_1": 0.10, "recall_at_5": 0.50},
                        "centroid_1in50": {"recall_at_1": 0.02},
                    }
                    for sp in ("manga_val", "manga_test", "comix_val", "comix_test")
                }
            }
        )
    )
    e1 = tmp_path / "e1.json"
    e2 = tmp_path / "e2.json"
    e1.write_text(
        json.dumps(
            {
                "splits": {
                    "manga_test": make_split_metrics(0.88, 0.74, 0.14, 0.60),
                    "comix_test": make_split_metrics(0.83, 0.60, 0.12, 0.59),
                }
            }
        )
    )
    e2.write_text(
        json.dumps(
            {
                "splits": {
                    "manga_test": make_split_metrics(0.90, 0.78, 0.25, 0.72),
                    "comix_test": make_split_metrics(0.85, 0.64, 0.19, 0.66),
                }
            }
        )
    )
    out = plot_ablation_comparison(
        run_specs=[("none", e1), ("infonce", e2)],
        baselines_path=baselines,
        out_path=tmp_path / "cmp.png",
    )
    assert out.exists() and out.stat().st_size > 1000

    parser = generate_cli()
    args = parser.parse_args(["eval", "compare", "--runs", f"none={e1}", f"infonce={e2}"])
    assert args.func is handle_eval_compare


def test_plot_ablation_loss_curves_and_cli(tmp_path: Path) -> None:
    warmup = tmp_path / "warmup.jsonl"
    warmup.write_text(
        json.dumps(
            {
                "epoch": 1,
                "backbone_trainable": False,
                "train": {
                    "total": 3.5,
                    "homo_single": 1.08,
                    "homo_all": 3.68,
                    "pred": 1.00,
                    "pred_reg": 0.0,
                    "sigreg": 0.22,
                    "vis_anchor": 0.008,
                },
                "manga_val": make_split_metrics(0.40, 0.21, 0.12, 0.56),
                "comix_val": make_split_metrics(0.14, 0.03, 0.09, 0.50),
            }
        )
        + "\n"
    )
    arm_a = tmp_path / "arm_none"
    arm_b = tmp_path / "arm_infonce"
    arm_a.mkdir()
    arm_b.mkdir()
    (arm_a / "metrics.jsonl").write_text(
        json.dumps(
            {
                "epoch": 1,
                "backbone_trainable": True,
                "train": {
                    "total": 2.4,
                    "homo_single": 0.76,
                    "homo_all": 1.95,
                    "pred": 0.97,
                    "pred_reg": 0.0,
                    "sigreg": 0.11,
                    "vis_anchor": 0.003,
                },
                "manga_val": make_split_metrics(0.90, 0.78, 0.14, 0.61),
                "comix_val": make_split_metrics(0.83, 0.57, 0.12, 0.57),
            }
        )
        + "\n"
    )
    (arm_b / "metrics.jsonl").write_text(
        json.dumps(
            {
                "epoch": 1,
                "backbone_trainable": True,
                "train": {
                    "total": 3.0,
                    "homo_single": 0.76,
                    "homo_all": 1.98,
                    "pred": 1.01,
                    "pred_reg": 2.82,
                    "sigreg": 0.12,
                    "vis_anchor": 0.003,
                },
                "manga_val": make_split_metrics(0.89, 0.76, 0.32, 0.84),
                "comix_val": make_split_metrics(0.83, 0.55, 0.27, 0.77),
            }
        )
        + "\n"
    )
    (arm_b / "step_losses.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"global_step": 50, "pred_reg": 3.5, "sigreg": 0.19}),
                json.dumps({"global_step": 100, "pred_reg": 2.9, "sigreg": 0.12}),
            ]
        )
        + "\n"
    )
    baselines = tmp_path / "baselines.json"
    baselines.write_text(
        json.dumps(
            {
                "splits": {
                    sp: {
                        "centroid_1in10": {"recall_at_1": 0.10, "recall_at_5": 0.50},
                        "centroid_1in50": {"recall_at_1": 0.02},
                    }
                    for sp in ("manga_val", "manga_test", "comix_val", "comix_test")
                }
            }
        )
    )
    out = plot_ablation_loss_curves(
        warmup_metrics_path=warmup,
        arm_specs=[
            ("none", arm_a / "metrics.jsonl", None),
            ("infonce", arm_b / "metrics.jsonl", arm_b / "step_losses.jsonl"),
        ],
        baselines_path=baselines,
        out_path=tmp_path / "ablation_curves.png",
    )
    assert out.exists() and out.stat().st_size > 1000

    parser = generate_cli()
    args = parser.parse_args(
        [
            "eval",
            "ablation-curves",
            "--warmup-metrics",
            str(warmup),
            "--arms",
            f"none={arm_a}",
            f"infonce={arm_b}",
        ]
    )
    assert args.func is handle_eval_ablation_curves


def make_page_mode_metrics(r10: float, r50: float, l2_10: float) -> dict:
    return {
        "cosine": 0.30,
        "rel_l2": 0.95,
        "cloze_1in10": {"recall_at_1": r10, "recall_at_5": 0.92, "mrr": 0.65},
        "cloze_1in50": {"recall_at_1": r50, "recall_at_5": 0.60, "mrr": 0.40},
        "cloze_1in10_l2": {"recall_at_1": l2_10, "recall_at_5": 0.66, "mrr": 0.42},
        "cloze_1in50_l2": {"recall_at_1": 0.08, "recall_at_5": 0.25, "mrr": 0.18},
    }


def test_run_page_eval_plots_and_cli(tmp_path: Path) -> None:
    modes = ("blind_single", "silent_page", "causal_context", "bidirectional_infill")
    metrics_jsonl = tmp_path / "metrics.jsonl"
    epoch_rows = []
    for ep in (1, 2):
        bump = 0.04 * ep
        epoch_rows.append(
            {
                "epoch": ep,
                "train": {
                    "total": 3.4 - 0.2 * ep,
                    "mse": 1.22 - 0.01 * ep,
                    "infonce": 5.5 - 0.4 * ep,
                    "infonce_pos_cos": 0.28 + 0.02 * ep,
                    "infonce_hard_neg_cos": 0.41,
                },
                "val": {
                    "manga_val": {
                        m: make_page_mode_metrics(0.45 + bump + 0.02 * i, 0.20 + 0.02 * i, 0.22)
                        for i, m in enumerate(modes)
                    },
                    "comix_val": {
                        m: make_page_mode_metrics(0.24 + bump + 0.01 * i, 0.08 + 0.01 * i, 0.12)
                        for i, m in enumerate(modes)
                    },
                },
            }
        )
    metrics_jsonl.write_text("\n".join(json.dumps(r) for r in epoch_rows) + "\n")

    eval_page = tmp_path / "eval_page_metrics.json"
    eval_page.write_text(
        json.dumps(
            {
                "splits": {
                    sp: {
                        m: make_page_mode_metrics(0.50 + 0.02 * i, 0.25 + 0.02 * i, 0.23)
                        for i, m in enumerate(modes)
                    }
                    for sp in ("manga_val", "manga_test", "comix_val", "comix_test")
                }
            }
        )
    )
    v3_eval = tmp_path / "v3_eval.json"
    v3_eval.write_text(
        json.dumps(
            {
                "splits": {
                    sp: {
                        **make_split_metrics(0.95, 0.90, 0.38, 0.88),
                        "visual_pred": {
                            "cosine": 0.28,
                            "cloze_1in10": {"recall_at_1": 0.38, "recall_at_5": 0.88, "mrr": 0.55},
                            "cloze_1in50": {"recall_at_1": 0.14, "recall_at_5": 0.42, "mrr": 0.26},
                            "cloze_1in10_l2": {
                                "recall_at_1": 0.23,
                                "recall_at_5": 0.65,
                                "mrr": 0.40,
                            },
                        },
                    }
                    for sp in ("manga_val", "manga_test", "comix_val", "comix_test")
                }
            }
        )
    )
    baselines = tmp_path / "baselines.json"
    baselines.write_text(
        json.dumps(
            {
                "splits": {
                    sp: {
                        "centroid_1in10": {"recall_at_1": 0.10, "recall_at_5": 0.50},
                        "centroid_1in50": {"recall_at_1": 0.02},
                    }
                    for sp in ("manga_val", "manga_test", "comix_val", "comix_test")
                }
            }
        )
    )

    curves, bars = run_page_eval_plots(
        metrics_jsonl_path=metrics_jsonl,
        eval_page_metrics_path=eval_page,
        baselines_path=baselines,
        output_dir=tmp_path / "out",
        v3_eval_metrics_path=v3_eval,
        prefix="v4",
    )
    assert curves.exists() and curves.stat().st_size > 1000
    assert bars.exists() and bars.stat().st_size > 1000

    parser = generate_cli()
    args = parser.parse_args(
        [
            "eval",
            "plot-page",
            "--metrics-jsonl",
            str(metrics_jsonl),
            "--eval-metrics",
            str(eval_page),
            "--v3-eval-metrics",
            str(v3_eval),
        ]
    )
    assert args.func is handle_eval_plot_page


def test_plot_flow_training_curves_and_cli(tmp_path: Path) -> None:
    modes = ("blind_single", "silent_page", "causal_context", "bidirectional_infill")
    metrics_jsonl = tmp_path / "flow_metrics.jsonl"
    rows = []
    for ep in (1, 2):
        rows.append(
            {
                "epoch": ep,
                "train": {"flow": 1.65 - 0.15 * ep, "infonce": 5.2 - 0.3 * ep},
                "val": {
                    sp: {
                        m: {
                            "sample_cosine": 0.30 + 0.01 * ep,
                            "sample_norm_ratio": 1.08 - 0.02 * ep,
                            "homo_roundtrip_cos": 0.70 + 0.005 * ep,
                            "sample_cloze_1in10": {"recall_at_1": 0.25 + 0.02 * ep},
                            "sample_cloze_1in10_l2": {"recall_at_1": 0.21 + 0.01 * ep},
                        }
                        for m in modes
                    }
                    for sp in ("manga_val", "comix_val")
                },
            }
        )
    metrics_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    out = plot_flow_training_curves(
        metrics_jsonl_path=metrics_jsonl,
        out_path=tmp_path / "flow_curves.png",
        cfg_sweep=[
            {"cfg": 1.0, "r1_cos": 0.22, "r1_l2": 0.19, "norm_r": 0.995},
            {"cfg": 6.0, "r1_cos": 0.42, "r1_l2": 0.33, "norm_r": 1.373},
        ],
    )
    assert out.exists() and out.stat().st_size > 1000

    parser = generate_cli()
    args = parser.parse_args(["eval", "plot-flow", "--metrics-jsonl", str(metrics_jsonl)])
    assert args.func is handle_eval_plot_flow


def test_plot_llm_eval_results_and_cli(tmp_path: Path) -> None:
    modes = ("blind_single", "silent_page", "causal_context", "bidirectional_infill")
    metrics_jsonl = tmp_path / "llm_metrics.jsonl"
    rows = []
    for ep in (1, 2):
        rows.append(
            {
                "epoch": ep,
                "train": {"nll": 3.6 - 0.3 * ep, "ppl": 36.0 - 8.0 * ep, "grad_norm": 1.5},
                "val": {
                    "manga_val": {
                        m: {"nll": 3.4 - 0.1 * ep, "ppl": 30.0 - 2.0 * ep - 0.3 * idx}
                        for idx, m in enumerate(modes)
                    },
                    "comix_val": {
                        m: {"nll": 3.7 - 0.05 * ep, "ppl": 43.0 - 1.2 * ep - 0.4 * idx}
                        for idx, m in enumerate(modes)
                    },
                },
            }
        )
    metrics_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    eval_json = tmp_path / "eval_llm_metrics.json"
    eval_json.write_text(
        json.dumps(
            {
                "splits": {
                    sp: {
                        m: {
                            "nll": 3.3,
                            "ppl": (26.0 if sp.startswith("manga") else 39.5) - 0.4 * idx,
                            "gen_eval_count": 256,
                            "gen_sonar_cosine": 0.25 + 0.02 * idx,
                            "gen_cloze_1in10": {"recall_at_1": 0.20 + 0.03 * idx},
                            "gen_cloze_1in10_l2": {"recall_at_1": 0.16 + 0.02 * idx},
                            "homo_roundtrip_cos": 0.72 + 0.01 * idx,
                            "homo_roundtrip_delta": 0.04,
                        }
                        for idx, m in enumerate(modes)
                    }
                    for sp in ("manga_val", "manga_test", "comix_val", "comix_test")
                }
            }
        )
    )

    out = plot_llm_eval_results(
        metrics_jsonl_path=metrics_jsonl,
        out_path=tmp_path / "v6_llm_results.png",
        eval_llm_metrics_path=eval_json,
    )
    assert out.exists() and out.stat().st_size > 1000

    parser = generate_cli()
    args = parser.parse_args(
        [
            "eval",
            "plot-llm",
            "--metrics-jsonl",
            str(metrics_jsonl),
            "--eval-metrics",
            str(eval_json),
        ]
    )
    assert args.func is handle_eval_plot_llm
