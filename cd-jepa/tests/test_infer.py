from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cd_jepa.cli import generate_cli, handle_infer
from cd_jepa.infer import overlay_text_bubble, parse_box_spec, render_infer_grid


def test_parse_box_spec_and_validation() -> None:
    assert parse_box_spec("0.1,0.2,0.8,0.9") == pytest.approx((0.1, 0.2, 0.8, 0.9))
    with pytest.raises(ValueError):
        parse_box_spec("0.1,0.2,0.3")
    with pytest.raises(ValueError):
        parse_box_spec("0.8,0.2,0.1,0.9")


def test_overlay_text_bubble_and_render_grid(tmp_path: Path) -> None:
    base = Image.fromarray(np.full((256, 256, 3), 40, dtype=np.uint8))
    bubbled = overlay_text_bubble(base, (0.5, 0.1, 0.95, 0.35), "Watch out!")
    arr = np.array(bubbled)
    # Bubble interior should contain bright white background pixels and dark text pixels.
    region = arr[30:85, 135:235]
    assert int(region.max()) == 255
    assert int(region.min()) < 50

    out_png = tmp_path / "grid.png"
    render_infer_grid(
        records=[
            {
                "label": "demo_scene",
                "box_norm": [0.5, 0.1, 0.95, 0.35],
                "pred_raw_decoded": "Hold on!",
                "pred_masked_decoded": "Watch out!",
                "overlay_text": "Watch out!",
                "homo_decoded": "Watch out!",
                "homo_cos": 0.72,
            }
        ],
        raw_images=[base],
        text_images=[bubbled],
        out_path=out_png,
    )
    assert out_png.exists() and out_png.stat().st_size > 1000


def test_cli_parses_infer() -> None:
    parser = generate_cli()
    args = parser.parse_args(
        [
            "infer",
            "--checkpoint",
            "runs/v2/best.pt",
            "--images",
            "a.png",
            "b.png",
            "--boxes",
            "0.5,0.05,0.95,0.35",
            "--overlay-texts",
            "Hello there!",
            "Run!",
            "--device",
            "cpu",
        ]
    )
    assert args.func is handle_infer
    assert args.device == "cpu"
    assert len(args.images) == 2
