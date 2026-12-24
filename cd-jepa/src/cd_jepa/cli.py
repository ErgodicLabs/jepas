import argparse
import json
from dataclasses import fields
from importlib.metadata import version
from pathlib import Path

from cd_jepa.build_eval import EVAL_SPLITS, SONAR_DECODER_ID, run_build_eval
from cd_jepa.encode_targets import SIGLIP2_MODEL_ID, SONAR_ENCODER_ID, run_encode_targets
from cd_jepa.evaluate import run_full_eval
from cd_jepa.infer import DEFAULT_BOX_SPEC, DEFAULT_TARGET_NORM, parse_box_spec, run_infer
from cd_jepa.llm_decoder import DEFAULT_LLM_MODEL_ID
from cd_jepa.model import DEFAULT_VISION_BACKBONE
from cd_jepa.ocr_comix import run_comix_ocr
from cd_jepa.page_context import run_build_page_context, run_cache_panel_patches
from cd_jepa.plots import (
    plot_ablation_comparison,
    plot_ablation_loss_curves,
    plot_flow_training_curves,
    plot_llm_eval_results,
    run_eval_plots,
    run_page_eval_plots,
)
from cd_jepa.prepare_data import (
    apply_cached_comix_ocr,
    print_summary,
    process_comix_tars,
    process_manga_shards,
    write_processed_tables,
)
from cd_jepa.train import TrainConfig, run_train
from cd_jepa.train_flow import (
    FlowTrainConfig,
    run_eval_flow,
    run_eval_flow_epoch,
    run_train_flow,
)
from cd_jepa.train_joint import JointTrainConfig, run_eval_joint, run_train_joint
from cd_jepa.train_llm import LlmTrainConfig, run_eval_llm, run_train_llm
from cd_jepa.train_page import PageTrainConfig, run_eval_page, run_train_page

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PACKAGE_ROOT / "data"
DEFAULT_RUNS_DIR = PACKAGE_ROOT / "runs"


def handle_data_prepare(args: argparse.Namespace) -> None:
    panels_dir = args.output_dir / "panels"
    panels_dir.mkdir(parents=True, exist_ok=True)
    manga_panels, manga_bubbles = process_manga_shards(
        manga_dir=args.raw_dir / "manga",
        panels_dir=panels_dir,
        train_shards=args.manga_train_shards,
        eval_shard=args.manga_eval_shard,
    )
    comix_panels, comix_bubbles = process_comix_tars(
        comix_dir=args.raw_dir / "comix",
        panels_dir=panels_dir,
    )
    all_panels = manga_panels + comix_panels
    all_bubbles = manga_bubbles + comix_bubbles
    if args.reuse_comix_ocr_from is not None:
        restored = apply_cached_comix_ocr(all_bubbles, args.reuse_comix_ocr_from)
        valid_comix_panels = {row["panel_uid"] for row in all_bubbles if row["source"] == "comix"}
        all_panels = [
            row
            for row in all_panels
            if row["source"] != "comix" or row["panel_uid"] in valid_comix_panels
        ]
        # Update num_bubbles for CoMix panels after filtering empty OCR rows.
        comix_counts: dict[str, int] = {}
        for row in all_bubbles:
            if row["source"] == "comix":
                p_uid = str(row["panel_uid"])
                comix_counts[p_uid] = comix_counts.get(p_uid, 0) + 1
        for row in all_panels:
            if row["source"] == "comix":
                row["num_bubbles"] = comix_counts[str(row["panel_uid"])]
        print(f"Restored {restored} cached CoMix OCR bubbles from {args.reuse_comix_ocr_from}")
    write_processed_tables(args.output_dir, all_panels, all_bubbles)
    print_summary(all_panels, all_bubbles)


def handle_data_ocr(args: argparse.Namespace) -> None:
    run_comix_ocr(
        processed_dir=args.processed_dir,
        model_id=args.model_id,
        batch_size=args.batch_size,
        pad_frac=args.pad_frac,
    )


def handle_data_encode(args: argparse.Namespace) -> None:
    run_encode_targets(
        processed_dir=args.processed_dir,
        sonar_model_id=args.sonar_model_id,
        siglip_model_id=args.siglip_model_id,
        sonar_batch_size=args.sonar_batch_size,
        siglip_batch_size=args.siglip_batch_size,
        pad_frac=args.pad_frac,
    )


def handle_data_build_page_context(args: argparse.Namespace) -> None:
    run_build_page_context(
        checkpoint_path=args.checkpoint,
        processed_dir=args.processed_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pad_frac=args.pad_frac,
        context_subdir=args.context_subdir,
    )


def handle_data_cache_patches(args: argparse.Namespace) -> None:
    run_cache_panel_patches(
        checkpoint_path=args.checkpoint,
        processed_dir=args.processed_dir,
        patch_pool=args.patch_pool,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pad_frac=args.pad_frac,
        context_subdir=args.context_subdir,
    )


def handle_eval_build(args: argparse.Namespace) -> None:
    run_build_eval(
        processed_dir=args.processed_dir,
        sonar_decoder_id=args.sonar_decoder_id,
        seed=args.seed,
        pad_frac=args.pad_frac,
    )


def handle_eval_run(args: argparse.Namespace) -> None:
    output_dir = args.output_dir or args.checkpoint.parent
    run_full_eval(
        checkpoint_path=args.checkpoint,
        processed_dir=args.processed_dir,
        output_dir=output_dir,
        splits=tuple(args.splits),
        sonar_decoder_id=args.sonar_decoder_id,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )


def handle_eval_plot(args: argparse.Namespace) -> None:
    run_eval_plots(
        metrics_jsonl_paths=args.metrics_jsonl,
        eval_metrics_path=args.eval_metrics,
        baselines_path=args.baselines,
        output_dir=args.output_dir,
        base_eval_path=args.base_eval,
        prefix=args.prefix,
    )


def handle_eval_compare(args: argparse.Namespace) -> None:
    run_specs: list[tuple[str, Path]] = []
    for item in args.runs:
        if "=" not in item:
            raise ValueError(f"Expected label=path for --runs, got {item!r}")
        label, path_str = item.rsplit("=", 1)
        run_specs.append((label, Path(path_str)))
    plot_ablation_comparison(
        run_specs=run_specs,
        baselines_path=args.baselines,
        out_path=args.output,
    )


def handle_eval_ablation_curves(args: argparse.Namespace) -> None:
    arm_specs: list[tuple[str, Path, Path | None]] = []
    for item in args.arms:
        if "=" not in item:
            raise ValueError(f"Expected label=run_dir for --arms, got {item!r}")
        label, dir_str = item.rsplit("=", 1)
        run_dir = Path(dir_str)
        step_path = run_dir / "step_losses.jsonl"
        arm_specs.append(
            (label, run_dir / "metrics.jsonl", step_path if step_path.exists() else None)
        )
    plot_ablation_loss_curves(
        warmup_metrics_path=args.warmup_metrics,
        arm_specs=arm_specs,
        baselines_path=args.baselines,
        out_path=args.output,
        base_eval_path=args.base_eval,
        batch_size=args.batch_size,
    )


def handle_eval_page(args: argparse.Namespace) -> None:
    output_dir = args.output_dir or args.checkpoint.parent
    run_eval_page(
        checkpoint_path=args.checkpoint,
        processed_dir=args.processed_dir,
        output_dir=output_dir,
        splits=tuple(args.splits),
        sonar_decoder_id=args.sonar_decoder_id,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        context_subdir=args.context_subdir,
        patch_cache=args.patch_cache,
        patch_pool=args.patch_pool,
    )


def handle_eval_plot_page(args: argparse.Namespace) -> None:
    run_page_eval_plots(
        metrics_jsonl_path=args.metrics_jsonl,
        eval_page_metrics_path=args.eval_metrics,
        baselines_path=args.baselines,
        output_dir=args.output_dir,
        v3_eval_metrics_path=args.v3_eval_metrics,
        prefix=args.prefix,
    )


def handle_eval_plot_flow(args: argparse.Namespace) -> None:
    cfg_sweep = json.loads(args.cfg_sweep_json.read_text()) if args.cfg_sweep_json else None
    plot_flow_training_curves(
        metrics_jsonl_path=args.metrics_jsonl,
        out_path=args.output,
        cfg_sweep=cfg_sweep,
        title_prefix=args.prefix,
    )


def handle_eval_plot_llm(args: argparse.Namespace) -> None:
    plot_llm_eval_results(
        metrics_jsonl_path=args.metrics_jsonl,
        out_path=args.output,
        eval_llm_metrics_path=args.eval_metrics,
        step_losses_path=args.step_losses,
        title_prefix=args.prefix,
    )


def handle_eval_flow(args: argparse.Namespace) -> None:
    output_dir = args.output_dir or args.checkpoint.parent
    run_eval_flow(
        checkpoint_path=args.checkpoint,
        processed_dir=args.processed_dir,
        output_dir=output_dir,
        splits=tuple(args.splits),
        sonar_decoder_id=args.sonar_decoder_id,
        patch_cache=args.patch_cache,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        num_steps=args.num_steps,
        guidance_scale=args.guidance_scale,
        seed=args.seed,
    )


def handle_eval_flow_epoch(args: argparse.Namespace) -> None:
    run_eval_flow_epoch(
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        processed_dir=args.processed_dir,
        train_metrics=json.loads(args.train_metrics_json),
        elapsed_sec=args.elapsed_sec,
        patch_cache=args.patch_cache,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        num_steps=args.num_steps,
        guidance_scale=args.guidance_scale,
        seed=args.seed,
        run_preview=args.run_preview,
        sonar_decoder_id=args.sonar_decoder_id,
    )


def handle_eval_joint(args: argparse.Namespace) -> None:
    run_eval_joint(
        checkpoint_path=args.checkpoint,
        processed_dir=args.processed_dir,
        output_dir=args.output_dir or args.checkpoint.parent,
        splits=tuple(args.splits),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        context_subdir=args.context_subdir,
        patch_cache=args.patch_cache,
        gen_eval_count=args.gen_eval_count,
    )


def handle_train_joint(args: argparse.Namespace) -> None:
    names = {f.name for f in fields(JointTrainConfig)} - {"output_dir"}
    cfg = JointTrainConfig(
        output_dir=args.runs_dir / args.run_name,
        **{k: v for k, v in vars(args).items() if k in names},
    )
    best_path = run_train_joint(cfg)
    print(f"Joint training complete. Best checkpoint: {best_path}")


def handle_eval_llm(args: argparse.Namespace) -> None:
    output_dir = args.output_dir or args.checkpoint.parent
    run_eval_llm(
        checkpoint_path=args.checkpoint,
        processed_dir=args.processed_dir,
        output_dir=output_dir,
        splits=tuple(args.splits),
        patch_cache=args.patch_cache,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        gen_eval_count=args.gen_eval_count,
        seed=args.seed,
    )


def handle_train_llm(args: argparse.Namespace) -> None:
    cfg = LlmTrainConfig(
        processed_dir=args.processed_dir,
        backbone_checkpoint=args.backbone_checkpoint,
        output_dir=args.runs_dir / args.run_name,
        patch_cache=args.patch_cache,
        patch_pool=args.patch_pool,
        llm_model_id=args.llm_model_id,
        resume_from=args.resume_from,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        num_workers=args.num_workers,
        lr_projector=args.lr_projector,
        lr_lora=args.lr_lora,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        max_target_tokens=args.max_target_tokens,
        bridge_dim=args.bridge_dim,
        num_visual_queries=args.num_visual_queries,
        resampler_layers=args.resampler_layers,
        resampler_heads=args.resampler_heads,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        dropout=args.dropout,
        grad_checkpoint=not args.no_grad_checkpoint,
        compile_model=args.compile,
        length_bucket=not args.no_length_bucket,
        preview_every=args.preview_every,
        seed=args.seed,
        log_every=args.log_every,
    )
    best_path = run_train_llm(cfg)
    print(f"VL-JEPA LLM training complete. Best checkpoint: {best_path}")


def handle_train_flow(args: argparse.Namespace) -> None:
    cfg = FlowTrainConfig(
        processed_dir=args.processed_dir,
        backbone_checkpoint=args.backbone_checkpoint,
        init_context_from=args.init_context_from,
        resume_from=args.resume_from,
        patch_cache=args.patch_cache,
        patch_pool=args.patch_pool,
        compile_model=args.compile,
        async_eval=args.async_eval,
        preview_every=args.preview_every,
        sonar_decoder_id=args.sonar_decoder_id,
        output_dir=args.runs_dir / args.run_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        lr_flow=args.lr_flow,
        lr_context=args.lr_context,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        w_flow=args.w_flow,
        w_infonce=args.w_infonce,
        queue_size=args.queue_size,
        temperature=args.temperature,
        predictor_layers=args.predictor_layers,
        predictor_heads=args.predictor_heads,
        predictor_dim=args.predictor_dim,
        flow_dim=args.flow_dim,
        flow_layers=args.flow_layers,
        dropout=args.dropout,
        cfg_dropout=args.cfg_dropout,
        eval_steps=args.eval_steps,
        eval_cfg=args.eval_cfg,
        seed=args.seed,
        log_every=args.log_every,
    )
    best_path = run_train_flow(cfg)
    print(f"Flow-matching training complete. Best checkpoint: {best_path}")


def handle_train_page(args: argparse.Namespace) -> None:
    cfg = PageTrainConfig(
        processed_dir=args.processed_dir,
        backbone_checkpoint=args.backbone_checkpoint,
        output_dir=args.runs_dir / args.run_name,
        context_subdir=args.context_subdir,
        patch_cache=args.patch_cache,
        patch_pool=args.patch_pool,
        compile_model=args.compile,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        w_mse=args.w_mse,
        w_infonce=args.w_infonce,
        queue_size=args.queue_size,
        temperature=args.temperature,
        predictor_layers=args.predictor_layers,
        predictor_heads=args.predictor_heads,
        predictor_dim=args.predictor_dim,
        dropout=args.dropout,
        seed=args.seed,
        log_every=args.log_every,
    )
    best_path = run_train_page(cfg)
    print(f"Page-context training complete. Best checkpoint: {best_path}")


def handle_train(args: argparse.Namespace) -> None:
    cfg = TrainConfig(
        processed_dir=args.processed_dir,
        output_dir=args.runs_dir / args.run_name,
        vision_model_id=args.vision_model_id,
        epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        lr_head=args.lr_head,
        lr_backbone=args.lr_backbone,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        w_homo=args.w_homo,
        w_sigreg=args.w_sigreg,
        w_vis=args.w_vis,
        w_pred=args.w_pred,
        pred_reg=args.pred_reg,
        w_pred_reg=args.w_pred_reg,
        duplicate_aware_infonce=not args.no_duplicate_aware_infonce,
        visual_dim=args.visual_dim,
        dual_pool=args.dual_pool,
        w_ortho_zero=args.w_ortho_zero,
        w_vis_inv=args.w_vis_inv,
        vis_inv_mode=args.vis_inv_mode,
        compile_model=args.compile,
        seed=args.seed,
        log_every=args.log_every,
        init_from=args.init_from,
    )
    best_path = run_train(cfg)
    print(f"Training complete. Best checkpoint: {best_path}")


def handle_infer(args: argparse.Namespace) -> None:
    num_imgs = len(args.images)
    if not args.boxes:
        boxes = [parse_box_spec(DEFAULT_BOX_SPEC) for _ in range(num_imgs)]
    elif len(args.boxes) == 1:
        boxes = [parse_box_spec(args.boxes[0]) for _ in range(num_imgs)]
    elif len(args.boxes) == num_imgs:
        boxes = [parse_box_spec(b) for b in args.boxes]
    else:
        raise ValueError(f"Expected 1 or {num_imgs} --boxes values, got {len(args.boxes)}")

    overlay_texts: list[str | None]
    if not args.overlay_texts:
        overlay_texts = [None for _ in range(num_imgs)]
    elif len(args.overlay_texts) == num_imgs:
        overlay_texts = [t if t.strip() else None for t in args.overlay_texts]
    else:
        raise ValueError(
            f"Expected {num_imgs} --overlay-texts values, got {len(args.overlay_texts)}"
        )

    run_infer(
        checkpoint_path=args.checkpoint,
        image_paths=args.images,
        boxes=boxes,
        overlay_texts=overlay_texts,
        output_grid=args.output_grid,
        output_json=args.output_json,
        device_name=args.device,
        sonar_decoder_id=args.sonar_decoder_id,
        target_norm=args.target_norm,
        pad_frac=args.pad_frac,
    )


def generate_data_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare comic panels, run OCR, and cache frozen embeddings."
    )
    parser.set_defaults(func=lambda _: parser.print_help())
    subparsers = parser.add_subparsers()

    prep = subparsers.add_parser(
        "prepare",
        help="Extract panels and bubbles from Manga and CoMix raw shards.",
    )
    prep.add_argument("--raw-dir", type=Path, default=DEFAULT_DATA_DIR / "raw")
    prep.add_argument("--output-dir", type=Path, default=DEFAULT_DATA_DIR / "processed")
    prep.add_argument(
        "--manga-train-shards",
        nargs="+",
        default=["train-00000.parquet", "train-00001.parquet", "train-00002.parquet"],
    )
    prep.add_argument("--manga-eval-shard", type=str, default="train-00003.parquet")
    prep.add_argument(
        "--reuse-comix-ocr-from",
        type=Path,
        default=None,
        help="Optional existing bubbles.parquet from which to copy cached CoMix OCR strings.",
    )
    prep.set_defaults(func=handle_data_prepare)

    ocr = subparsers.add_parser(
        "ocr",
        help="Run one-time OCR on held-out CoMix speech bubbles.",
    )
    ocr.add_argument("--processed-dir", type=Path, default=DEFAULT_DATA_DIR / "processed")
    ocr.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-VL-3B-Instruct")
    ocr.add_argument("--batch-size", type=int, default=16)
    ocr.add_argument("--pad-frac", type=float, default=0.08)
    ocr.set_defaults(func=handle_data_ocr)

    enc = subparsers.add_parser(
        "encode",
        help="Precompute frozen SONAR dialogue targets and SigLIP2 panel references.",
    )
    enc.add_argument("--processed-dir", type=Path, default=DEFAULT_DATA_DIR / "processed")
    enc.add_argument("--sonar-model-id", type=str, default=SONAR_ENCODER_ID)
    enc.add_argument("--siglip-model-id", type=str, default=SIGLIP2_MODEL_ID)
    enc.add_argument("--sonar-batch-size", type=int, default=128)
    enc.add_argument("--siglip-batch-size", type=int, default=64)
    enc.add_argument("--pad-frac", type=float, default=0.08)
    enc.set_defaults(func=handle_data_encode)

    page_ctx = subparsers.add_parser(
        "build-page-context",
        help="Cache masked/unmasked CD-JEPA panel embeddings and page ordering for v4.",
    )
    page_ctx.add_argument("--checkpoint", type=Path, required=True)
    page_ctx.add_argument("--processed-dir", type=Path, default=DEFAULT_DATA_DIR / "processed_v3")
    page_ctx.add_argument("--batch-size", type=int, default=64)
    page_ctx.add_argument("--num-workers", type=int, default=8)
    page_ctx.add_argument("--pad-frac", type=float, default=0.08)
    page_ctx.add_argument("--context-subdir", type=str, default="page_context")
    page_ctx.set_defaults(func=handle_data_build_page_context)

    cache_p = subparsers.add_parser(
        "cache-patches",
        help="Precompute frozen masked-panel patch tokens in bfloat16 for fast predictor training.",
    )
    cache_p.add_argument("--checkpoint", type=Path, required=True)
    cache_p.add_argument("--processed-dir", type=Path, default=DEFAULT_DATA_DIR / "processed_v3")
    cache_p.add_argument("--patch-pool", type=int, default=2)
    cache_p.add_argument("--batch-size", type=int, default=128)
    cache_p.add_argument("--num-workers", type=int, default=8)
    cache_p.add_argument("--pad-frac", type=float, default=0.08)
    cache_p.add_argument("--context-subdir", type=str, default="page_context")
    cache_p.set_defaults(func=handle_data_cache_patches)

    return parser


def generate_eval_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build frozen evaluation sets and run quantitative + SONAR-decoded evals."
    )
    parser.set_defaults(func=lambda _: parser.print_help())
    subparsers = parser.add_subparsers()

    build = subparsers.add_parser(
        "build",
        help="Build Cloze distractors, centroid baselines, SONAR round-trip, and spot-check grid.",
    )
    build.add_argument("--processed-dir", type=Path, default=DEFAULT_DATA_DIR / "processed")
    build.add_argument("--sonar-decoder-id", type=str, default=SONAR_DECODER_ID)
    build.add_argument("--seed", type=int, default=42)
    build.add_argument("--pad-frac", type=float, default=0.08)
    build.set_defaults(func=handle_eval_build)

    run = subparsers.add_parser(
        "run",
        help="Evaluate a trained CD-JEPA checkpoint on held-out Manga and CoMix splits.",
    )
    run.add_argument("--checkpoint", type=Path, required=True)
    run.add_argument("--processed-dir", type=Path, default=DEFAULT_DATA_DIR / "processed")
    run.add_argument("--output-dir", type=Path, default=None)
    run.add_argument("--splits", nargs="+", default=list(EVAL_SPLITS))
    run.add_argument("--sonar-decoder-id", type=str, default=SONAR_DECODER_ID)
    run.add_argument("--batch-size", type=int, default=64)
    run.add_argument("--num-workers", type=int, default=4)
    run.set_defaults(func=handle_eval_run)

    plot = subparsers.add_parser(
        "plot",
        help="Render training loss curves and multi-split evaluation bar charts.",
    )
    plot.add_argument("--metrics-jsonl", type=Path, nargs="+", required=True)
    plot.add_argument("--eval-metrics", type=Path, required=True)
    plot.add_argument(
        "--baselines",
        type=Path,
        default=DEFAULT_DATA_DIR / "processed" / "eval" / "baselines.json",
    )
    plot.add_argument("--base-eval", type=Path, default=None)
    plot.add_argument("--output-dir", type=Path, default=PACKAGE_ROOT / "assets")
    plot.add_argument("--prefix", type=str, default="v1")
    plot.set_defaults(func=handle_eval_plot)

    compare = subparsers.add_parser(
        "compare",
        help="Render a side-by-side comparison bar chart across multiple evaluated runs.",
    )
    compare.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="Run entries formatted as label=path/to/eval_metrics.json",
    )
    compare.add_argument(
        "--baselines",
        type=Path,
        default=DEFAULT_DATA_DIR / "processed" / "eval" / "baselines.json",
    )
    compare.add_argument(
        "--output",
        type=Path,
        default=PACKAGE_ROOT / "assets" / "ablation_comparison.png",
    )
    compare.set_defaults(func=handle_eval_compare)

    ablation_curves = subparsers.add_parser(
        "ablation-curves",
        help="Render multi-arm ablation training loss curves and validation progression.",
    )
    ablation_curves.add_argument("--warmup-metrics", type=Path, required=True)
    ablation_curves.add_argument(
        "--arms",
        nargs="+",
        required=True,
        help="Ablation arm entries formatted as label=path/to/run_dir",
    )
    ablation_curves.add_argument("--base-eval", type=Path, default=None)
    ablation_curves.add_argument(
        "--baselines",
        type=Path,
        default=DEFAULT_DATA_DIR / "processed" / "eval" / "baselines.json",
    )
    ablation_curves.add_argument(
        "--output",
        type=Path,
        default=PACKAGE_ROOT / "assets" / "v1_ablation_loss_curves.png",
    )
    ablation_curves.add_argument("--batch-size", type=int, default=32)
    ablation_curves.set_defaults(func=handle_eval_ablation_curves)

    eval_page = subparsers.add_parser(
        "page",
        help="Evaluate a v4 page-context predictor across all 4 masking modes.",
    )
    eval_page.add_argument("--checkpoint", type=Path, required=True)
    eval_page.add_argument("--processed-dir", type=Path, default=DEFAULT_DATA_DIR / "processed_v3")
    eval_page.add_argument("--output-dir", type=Path, default=None)
    eval_page.add_argument("--splits", nargs="+", default=list(EVAL_SPLITS))
    eval_page.add_argument("--sonar-decoder-id", type=str, default=SONAR_DECODER_ID)
    eval_page.add_argument("--batch-size", type=int, default=128)
    eval_page.add_argument("--num-workers", type=int, default=8)
    eval_page.add_argument("--context-subdir", type=str, default="page_context")
    eval_page.add_argument("--patch-cache", type=Path, default=None)
    eval_page.add_argument("--patch-pool", type=int, default=1)
    eval_page.set_defaults(func=handle_eval_page)

    plot_page = subparsers.add_parser(
        "plot-page",
        help="Render v4 page-context training curves and 4-mode evaluation bar charts.",
    )
    plot_page.add_argument("--metrics-jsonl", type=Path, required=True)
    plot_page.add_argument("--eval-metrics", type=Path, required=True)
    plot_page.add_argument("--v3-eval-metrics", type=Path, default=None)
    plot_page.add_argument(
        "--baselines",
        type=Path,
        default=DEFAULT_DATA_DIR / "processed_v3" / "eval" / "baselines.json",
    )
    plot_page.add_argument("--output-dir", type=Path, default=PACKAGE_ROOT / "assets")
    plot_page.add_argument("--prefix", type=str, default="v4")
    plot_page.set_defaults(func=handle_eval_plot_page)

    plot_flow = subparsers.add_parser(
        "plot-flow",
        help="Render v5 flow-matching training curves and optional CFG trade-off diagnostics.",
    )
    plot_flow.add_argument("--metrics-jsonl", type=Path, required=True)
    plot_flow.add_argument("--cfg-sweep-json", type=Path, default=None)
    plot_flow.add_argument(
        "--output",
        type=Path,
        default=PACKAGE_ROOT / "assets" / "v5_flow_training_curves.png",
    )
    plot_flow.add_argument("--prefix", type=str, default="v5")
    plot_flow.set_defaults(func=handle_eval_plot_flow)

    eval_flow = subparsers.add_parser(
        "flow",
        help="Evaluate a v5 flow-matching page-context model across all 4 masking modes.",
    )
    eval_flow.add_argument("--checkpoint", type=Path, required=True)
    eval_flow.add_argument("--processed-dir", type=Path, default=DEFAULT_DATA_DIR / "processed_v3")
    eval_flow.add_argument("--output-dir", type=Path, default=None)
    eval_flow.add_argument("--splits", nargs="+", default=list(EVAL_SPLITS))
    eval_flow.add_argument("--sonar-decoder-id", type=str, default=SONAR_DECODER_ID)
    eval_flow.add_argument("--patch-cache", type=Path, default=None)
    eval_flow.add_argument("--batch-size", type=int, default=128)
    eval_flow.add_argument("--num-workers", type=int, default=8)
    eval_flow.add_argument("--num-steps", type=int, default=25)
    eval_flow.add_argument("--guidance-scale", type=float, default=2.0)
    eval_flow.add_argument("--seed", type=int, default=42)
    eval_flow.set_defaults(func=handle_eval_flow)

    eval_flow_ep = subparsers.add_parser(
        "flow-epoch",
        help="Run single-epoch flow validation and optional preview (used by --async-eval).",
    )
    eval_flow_ep.add_argument("--checkpoint", type=Path, required=True)
    eval_flow_ep.add_argument("--output-dir", type=Path, required=True)
    eval_flow_ep.add_argument(
        "--processed-dir", type=Path, default=DEFAULT_DATA_DIR / "processed_v3"
    )
    eval_flow_ep.add_argument("--patch-cache", type=Path, default=None)
    eval_flow_ep.add_argument("--train-metrics-json", type=str, default="{}")
    eval_flow_ep.add_argument("--elapsed-sec", type=float, default=0.0)
    eval_flow_ep.add_argument("--batch-size", type=int, default=512)
    eval_flow_ep.add_argument("--num-workers", type=int, default=4)
    eval_flow_ep.add_argument("--num-steps", type=int, default=20)
    eval_flow_ep.add_argument("--guidance-scale", type=float, default=2.0)
    eval_flow_ep.add_argument("--seed", type=int, default=42)
    eval_flow_ep.add_argument("--run-preview", action="store_true")
    eval_flow_ep.add_argument("--sonar-decoder-id", type=str, default=SONAR_DECODER_ID)
    eval_flow_ep.set_defaults(func=handle_eval_flow_epoch)

    eval_llm = subparsers.add_parser(
        "llm",
        help="Evaluate a v6 JEPA-to-LLM decoder across all 4 splits and 4 masking modes.",
    )
    eval_llm.add_argument("--checkpoint", type=Path, required=True)
    eval_llm.add_argument("--processed-dir", type=Path, default=DEFAULT_DATA_DIR / "processed_v3")
    eval_llm.add_argument("--output-dir", type=Path, default=None)
    eval_llm.add_argument("--splits", nargs="+", default=list(EVAL_SPLITS))
    eval_llm.add_argument("--patch-cache", type=Path, default=None)
    eval_llm.add_argument("--batch-size", type=int, default=64)
    eval_llm.add_argument("--num-workers", type=int, default=4)
    eval_llm.add_argument("--gen-eval-count", type=int, default=256)
    eval_llm.add_argument("--seed", type=int, default=42)
    eval_llm.set_defaults(func=handle_eval_llm)

    eval_joint = subparsers.add_parser(
        "joint",
        help="Evaluate a v8 jointly trained encoder and decoder (PPL, retrieval, SONAR).",
    )
    eval_joint.add_argument("--checkpoint", type=Path, required=True)
    eval_joint.add_argument("--processed-dir", type=Path, default=DEFAULT_DATA_DIR / "processed")
    eval_joint.add_argument("--output-dir", type=Path, default=None)
    eval_joint.add_argument("--splits", nargs="+", default=list(EVAL_SPLITS))
    eval_joint.add_argument("--batch-size", type=int, default=32)
    eval_joint.add_argument("--num-workers", type=int, default=4)
    eval_joint.add_argument("--context-subdir", type=str, default=None)
    eval_joint.add_argument("--patch-cache", type=Path, default=None)
    eval_joint.add_argument("--gen-eval-count", type=int, default=0)
    eval_joint.set_defaults(func=handle_eval_joint)

    plot_llm = subparsers.add_parser(
        "plot-llm",
        help="Render v6 VL-JEPA LLM decoder training curves, 4-split PPL, and SONAR check plots.",
    )
    plot_llm.add_argument("--metrics-jsonl", type=Path, required=True)
    plot_llm.add_argument("--eval-metrics", type=Path, default=None)
    plot_llm.add_argument("--step-losses", type=Path, default=None)
    plot_llm.add_argument(
        "--output",
        type=Path,
        default=PACKAGE_ROOT / "assets" / "v6_llm_results.png",
    )
    plot_llm.add_argument("--prefix", type=str, default="v6")
    plot_llm.set_defaults(func=handle_eval_plot_llm)

    return parser


def generate_train_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train CD-JEPA with homomorphic, SIGReg, visual anchor, and prediction losses."
    )
    parser.add_argument("--run-name", type=str, default="v1_baseline")
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_DATA_DIR / "processed")
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--vision-model-id", type=str, default=DEFAULT_VISION_BACKBONE)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr-head", type=float, default=3e-4)
    parser.add_argument("--lr-backbone", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--w-homo", type=float, default=1.0)
    parser.add_argument("--w-sigreg", type=float, default=0.5)
    parser.add_argument("--w-vis", type=float, default=2.0)
    parser.add_argument("--w-pred", type=float, default=1.0)
    parser.add_argument(
        "--pred-reg",
        type=str,
        choices=["none", "sigreg", "infonce"],
        default="none",
    )
    parser.add_argument("--w-pred-reg", type=float, default=0.2)
    parser.add_argument(
        "--no-duplicate-aware-infonce",
        action="store_true",
        help="Disable masking off-diagonal duplicate normalized dialogue texts in InfoNCE.",
    )
    parser.add_argument(
        "--visual-dim",
        type=int,
        default=0,
        help="Orthogonal visual subspace width d_V for direct-sum R^{d_V} (+) R^{1024} (0=shared).",
    )
    parser.add_argument(
        "--dual-pool",
        action="store_true",
        help="Use dedicated learned attention poolers over patch tokens for V and T heads.",
    )
    parser.add_argument(
        "--w-ortho-zero",
        type=float,
        default=1.0,
        help="Weight forcing masked panels to zero in SONAR subspace when --visual-dim > 0.",
    )
    parser.add_argument(
        "--w-vis-inv",
        type=float,
        default=1.0,
        help="Weight enforcing text-invariance in the visual subspace when --visual-dim > 0.",
    )
    parser.add_argument(
        "--vis-inv-mode",
        type=str,
        choices=["cosine", "mse"],
        default="cosine",
        help="Visual-subspace invariance loss form when --visual-dim > 0 (default: cosine).",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Enable torch.compile on encode_panel and predict_dialogue during CUDA training.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--init-from", type=Path, default=None)
    parser.set_defaults(func=handle_train)
    return parser


def generate_train_page_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train v4 page-level masked CD-JEPA predictor with arbitrary panel masking."
    )
    parser.add_argument("--run-name", type=str, default="v4_page_context")
    parser.add_argument("--backbone-checkpoint", type=Path, required=True)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_DATA_DIR / "processed_v3")
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--context-subdir", type=str, default="page_context")
    parser.add_argument("--patch-cache", type=Path, default=None)
    parser.add_argument("--patch-pool", type=int, default=1)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--w-mse", type=float, default=0.5)
    parser.add_argument("--w-infonce", type=float, default=0.5)
    parser.add_argument("--queue-size", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--predictor-layers", type=int, default=6)
    parser.add_argument("--predictor-heads", type=int, default=8)
    parser.add_argument("--predictor-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=50)
    parser.set_defaults(func=handle_train_page)
    return parser


def generate_train_flow_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train v5 conditional flow-matching head in SONAR space over page context."
    )
    parser.add_argument("--run-name", type=str, default="v5_flow_page")
    parser.add_argument("--backbone-checkpoint", type=Path, required=True)
    parser.add_argument("--init-context-from", type=Path, default=None)
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--patch-cache", type=Path, default=None)
    parser.add_argument("--patch-pool", type=int, default=1)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--async-eval", action="store_true")
    parser.add_argument("--preview-every", type=int, default=0)
    parser.add_argument("--sonar-decoder-id", type=str, default=SONAR_DECODER_ID)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_DATA_DIR / "processed_v3")
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--lr-flow", type=float, default=3e-4)
    parser.add_argument("--lr-context", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--w-flow", type=float, default=1.0)
    parser.add_argument("--w-infonce", type=float, default=0.15)
    parser.add_argument("--queue-size", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--predictor-layers", type=int, default=6)
    parser.add_argument("--predictor-heads", type=int, default=8)
    parser.add_argument("--predictor-dim", type=int, default=512)
    parser.add_argument("--flow-dim", type=int, default=768)
    parser.add_argument("--flow-layers", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--cfg-dropout", type=float, default=0.1)
    parser.add_argument("--eval-steps", type=int, default=20)
    parser.add_argument("--eval-cfg", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=50)
    parser.set_defaults(func=handle_train_flow)
    return parser


def generate_train_llm_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train v6 VL-JEPA projector + LoRA LLM decoder over frozen homomorphic CD-JEPA."
    )
    parser.add_argument("--run-name", type=str, default="v6_jepa_qwen3_4b")
    parser.add_argument("--backbone-checkpoint", type=Path, required=True)
    parser.add_argument("--patch-cache", type=Path, default=None)
    parser.add_argument("--patch-pool", type=int, default=2)
    parser.add_argument("--llm-model-id", type=str, default=DEFAULT_LLM_MODEL_ID)
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_DATA_DIR / "processed_v3")
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr-projector", type=float, default=3e-4)
    parser.add_argument("--lr-lora", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--max-target-tokens", type=int, default=64)
    parser.add_argument("--bridge-dim", type=int, default=512)
    parser.add_argument("--num-visual-queries", type=int, default=16)
    parser.add_argument("--resampler-layers", type=int, default=2)
    parser.add_argument("--resampler-heads", type=int, default=8)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--no-grad-checkpoint", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--no-length-bucket", action="store_true")
    parser.add_argument("--preview-every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=50)
    parser.set_defaults(func=handle_train_llm)
    return parser


def generate_train_joint_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the v8 CD-JEPA encoder and the LoRA LLM decoder together."
    )
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--backbone-checkpoint", type=Path, required=True)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_DATA_DIR / "processed")
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    for f in fields(JointTrainConfig):
        flag = "--" + f.name.replace("_", "-")
        if f.name in ("processed_dir", "backbone_checkpoint", "output_dir"):
            continue
        if f.name in ("predictor_checkpoint", "patch_cache"):
            parser.add_argument(flag, type=Path, default=None)
        elif f.name == "context_subdir":
            parser.add_argument(flag, type=str, default=None)
        elif isinstance(f.default, bool):
            parser.add_argument(flag, action="store_true")
        else:
            parser.add_argument(flag, type=type(f.default), default=f.default)
    parser.set_defaults(func=handle_train_joint)
    return parser


def generate_infer_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run zero-shot CD-JEPA visual prediction and homomorphic probes on any image."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--images", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--boxes",
        type=str,
        nargs="*",
        default=[],
        help="Normalized x1,y1,x2,y2 query box(es); pass 1 to reuse or 1 per image.",
    )
    parser.add_argument(
        "--overlay-texts",
        type=str,
        nargs="*",
        default=[],
        help="Optional dialogue string per image to run a homomorphic subtraction probe.",
    )
    parser.add_argument(
        "--output-grid",
        type=Path,
        default=PACKAGE_ROOT / "assets" / "infer_grid.png",
    )
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--device", type=str, choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--sonar-decoder-id", type=str, default=SONAR_DECODER_ID)
    parser.add_argument("--target-norm", type=float, default=DEFAULT_TARGET_NORM)
    parser.add_argument("--pad-frac", type=float, default=0.08)
    parser.set_defaults(func=handle_infer)
    return parser


def generate_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cdjepa",
        description="cdjepa: Comic Dialogue JEPA data, training, and evaluation CLI.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=version("cd-jepa"),
    )
    parser.set_defaults(func=lambda _: parser.print_help())
    subparsers = parser.add_subparsers()

    data_parser = generate_data_cli()
    subparsers.add_parser(
        "data",
        parents=[data_parser],
        add_help=False,
        help=data_parser.description,
    )

    train_parser = generate_train_parser()
    subparsers.add_parser(
        "train",
        parents=[train_parser],
        add_help=False,
        help=train_parser.description,
    )

    train_page_parser = generate_train_page_parser()
    subparsers.add_parser(
        "train-page",
        parents=[train_page_parser],
        add_help=False,
        help=train_page_parser.description,
    )

    train_flow_parser = generate_train_flow_parser()
    subparsers.add_parser(
        "train-flow",
        parents=[train_flow_parser],
        add_help=False,
        help=train_flow_parser.description,
    )

    train_llm_parser = generate_train_llm_parser()
    subparsers.add_parser(
        "train-llm",
        parents=[train_llm_parser],
        add_help=False,
        help=train_llm_parser.description,
    )

    train_joint_parser = generate_train_joint_parser()
    subparsers.add_parser(
        "train-joint",
        parents=[train_joint_parser],
        add_help=False,
        help=train_joint_parser.description,
    )

    eval_parser = generate_eval_cli()
    subparsers.add_parser(
        "eval",
        parents=[eval_parser],
        add_help=False,
        help=eval_parser.description,
    )

    infer_parser = generate_infer_parser()
    subparsers.add_parser(
        "infer",
        parents=[infer_parser],
        add_help=False,
        help=infer_parser.description,
    )

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = generate_cli()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
