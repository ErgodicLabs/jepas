import json
from pathlib import Path

from cd_jepa.cli import generate_cli, handle_eval_plot
from cd_jepa.plots import run_eval_plots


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
