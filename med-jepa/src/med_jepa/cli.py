import argparse
from pathlib import Path

from med_jepa.probe import DEFAULT_ENCODERS, ProbeConfig, run_probe


def main() -> None:
    parser = argparse.ArgumentParser(prog="medjepa")
    commands = parser.add_subparsers(dest="command", required=True)
    probe = commands.add_parser(
        "probe-overlap", help="S0: zero-shot cell homomorphism in frozen encoder spaces"
    )
    probe.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="folder holding the ISBI 2014 Train45Test90 .mat files",
    )
    probe.add_argument("--output-dir", type=Path, default=Path("runs/s0_overlap_probe"))
    probe.add_argument("--encoders", default=",".join(DEFAULT_ENCODERS))
    probe.add_argument("--train-per-bin", type=int, default=400)
    probe.add_argument("--test-per-bin", type=int, default=200)
    probe.add_argument("--seeds", default="0,1,2")
    probe.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.command == "probe-overlap":
        run_probe(
            ProbeConfig(
                data_dir=args.data_dir,
                output_dir=args.output_dir,
                encoders=args.encoders.split(","),
                train_per_bin=args.train_per_bin,
                test_per_bin=args.test_per_bin,
                seeds=[int(x) for x in args.seeds.split(",")],
                device=args.device,
            )
        )
