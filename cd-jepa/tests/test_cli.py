from pathlib import Path

from cd_jepa.cli import (
    generate_cli,
    handle_data_encode,
    handle_data_ocr,
    handle_data_prepare,
    handle_eval_build,
)


def test_cli_parses_data_prepare() -> None:
    parser = generate_cli()
    args = parser.parse_args(["data", "prepare", "--raw-dir", "tmp_raw"])
    assert args.func is handle_data_prepare
    assert args.raw_dir == Path("tmp_raw")


def test_cli_parses_data_ocr() -> None:
    parser = generate_cli()
    args = parser.parse_args(["data", "ocr", "--batch-size", "8"])
    assert args.func is handle_data_ocr
    assert args.batch_size == 8


def test_cli_parses_data_encode() -> None:
    parser = generate_cli()
    args = parser.parse_args(["data", "encode", "--sonar-batch-size", "64"])
    assert args.func is handle_data_encode
    assert args.sonar_batch_size == 64


def test_cli_parses_eval_build() -> None:
    parser = generate_cli()
    args = parser.parse_args(["eval", "build", "--seed", "7"])
    assert args.func is handle_eval_build
    assert args.seed == 7
