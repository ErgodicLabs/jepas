import argparse
from importlib.metadata import version
from pathlib import Path

from cd_jepa.build_eval import SONAR_DECODER_ID, run_build_eval
from cd_jepa.encode_targets import SIGLIP2_MODEL_ID, SONAR_ENCODER_ID, run_encode_targets
from cd_jepa.ocr_comix import run_comix_ocr
from cd_jepa.prepare_data import (
    print_summary,
    process_comix_tars,
    process_manga_shards,
    write_processed_tables,
)

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data"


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


def handle_eval_build(args: argparse.Namespace) -> None:
    run_build_eval(
        processed_dir=args.processed_dir,
        sonar_decoder_id=args.sonar_decoder_id,
        seed=args.seed,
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

    return parser


def generate_eval_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build frozen evaluation sets, baselines, and qualitative checks."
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

    eval_parser = generate_eval_cli()
    subparsers.add_parser(
        "eval",
        parents=[eval_parser],
        add_help=False,
        help=eval_parser.description,
    )

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = generate_cli()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
