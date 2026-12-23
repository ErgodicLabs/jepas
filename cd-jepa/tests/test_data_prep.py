from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from PIL import Image

from cd_jepa.build_eval import evaluate_cloze_retrieval, sample_cloze_distractors
from cd_jepa.cli import generate_cli
from cd_jepa.masking import (
    assign_text_to_panel,
    crop_padded_box,
    mask_panel_boxes,
    normalize_box_to_panel,
    pad_normalized_box,
)
from cd_jepa.prepare_data import (
    append_unique_norm_box,
    apply_cached_comix_ocr,
    resolve_manga_train_shards,
)


def test_normalize_box_to_panel() -> None:
    panel = [100.0, 200.0, 300.0, 600.0]
    box = [150.0, 300.0, 250.0, 500.0]
    norm = normalize_box_to_panel(box, panel)
    assert norm == pytest.approx((0.25, 0.25, 0.75, 0.75))

    outside = [0.0, 0.0, 50.0, 50.0]
    assert normalize_box_to_panel(outside, panel) is None


def test_pad_normalized_box_clamps_to_unit_square() -> None:
    padded = pad_normalized_box([0.02, 0.5, 0.98, 0.99], pad_frac=0.1)
    assert padded[0] == 0.0
    assert padded[2] == 1.0
    assert padded[3] == 1.0
    assert padded[1] == pytest.approx(0.451)


def test_assign_text_to_panel_rejects_header_outside_panels() -> None:
    panels = [[50.0, 100.0, 450.0, 500.0], [500.0, 100.0, 900.0, 500.0]]
    header = [300.0, 10.0, 600.0, 40.0]
    inside_second = [520.0, 120.0, 680.0, 220.0]

    assert assign_text_to_panel(header, panels, min_containment=0.5) is None
    assert assign_text_to_panel(inside_second, panels, min_containment=0.5) == 1


def test_mask_panel_boxes_whites_out_only_target_region() -> None:
    img = Image.fromarray(np.zeros((100, 100, 3), dtype=np.uint8))
    masked = mask_panel_boxes(img, [[0.4, 0.4, 0.6, 0.6]], pad_frac=0.0)
    arr = np.array(masked)
    assert arr[50, 50].tolist() == [255, 255, 255]
    assert arr[10, 10].tolist() == [0, 0, 0]

    crop = crop_padded_box(img, [0.4, 0.4, 0.6, 0.6], pad_frac=0.0)
    assert crop.size == (20, 20)


def test_sample_cloze_distractors_excludes_same_page_and_duplicate_text() -> None:
    rows = [
        (0, "p0", "Watch out!"),
        (1, "p0", "Different line same page"),
        (2, "p1", "  watch out!  "),
        (3, "p2", "Hold on!"),
        (4, "p3", "Let's go."),
        (5, "p4", "Over there!"),
    ]
    dists = sample_cloze_distractors(rows, num_distractors=3, seed=42)
    assert set(dists[0]) == {3, 4, 5}
    assert 1 not in dists[0]
    assert 2 not in dists[0]

    dists_repeat = sample_cloze_distractors(rows, num_distractors=3, seed=42)
    assert dists == dists_repeat


def test_evaluate_cloze_retrieval_perfect_and_worst() -> None:
    bank = torch.eye(4)
    perfect = evaluate_cloze_retrieval(
        pred_vectors=bank[:2],
        target_bank=bank,
        target_indices=[0, 1],
        distractor_lists=[[1, 2, 3], [0, 2, 3]],
    )
    assert perfect["recall_at_1"] == 1.0
    assert perfect["mrr"] == 1.0

    wrong = evaluate_cloze_retrieval(
        pred_vectors=-bank[:2],
        target_bank=bank,
        target_indices=[0, 1],
        distractor_lists=[[1, 2, 3], [0, 2, 3]],
    )
    assert wrong["recall_at_1"] == 0.0
    assert wrong["mrr"] == pytest.approx(0.25)

    # L2 retrieval distinguishes scale even when two vectors point in the exact same direction.
    scaled_bank = torch.tensor([[1.0, 0.0], [10.0, 0.0], [0.0, 1.0]])
    query = torch.tensor([[1.1, 0.0]])
    l2_res = evaluate_cloze_retrieval(
        pred_vectors=query,
        target_bank=scaled_bank,
        target_indices=[0],
        distractor_lists=[[1, 2]],
        metric="l2",
    )
    assert l2_res["recall_at_1"] == 1.0

    far_query = torch.tensor([[9.8, 0.0]])
    l2_far = evaluate_cloze_retrieval(
        pred_vectors=far_query,
        target_bank=scaled_bank,
        target_indices=[0],
        distractor_lists=[[1, 2]],
        metric="l2",
    )
    assert l2_far["recall_at_1"] == 0.0


def test_resolve_manga_shards_unique_boxes_and_cached_ocr(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    for idx in range(4):
        (data_dir / f"train-0000{idx}.parquet").write_bytes(b"")

    resolved = resolve_manga_train_shards(tmp_path, ["auto"], eval_shard="train-00003.parquet")
    assert resolved == ["train-00000.parquet", "train-00001.parquet", "train-00002.parquet"]

    boxes: list[list[float]] = []
    append_unique_norm_box(boxes, (0.1, 0.2, 0.3, 0.4))
    append_unique_norm_box(boxes, (0.10001, 0.2, 0.3, 0.4))
    append_unique_norm_box(boxes, (0.5, 0.5, 0.8, 0.8))
    assert len(boxes) == 2

    cached_path = tmp_path / "old_bubbles.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"bubble_uid": "comix_a_b00", "source": "comix", "ocr_text": "Watch out!"},
                {"bubble_uid": "comix_b_b00", "source": "comix", "ocr_text": ""},
            ]
        ),
        cached_path,
    )
    rows = [
        {"bubble_uid": "manga_1_b00", "source": "manga", "ocr_text": "Hello"},
        {"bubble_uid": "comix_a_b00", "source": "comix", "ocr_text": ""},
        {"bubble_uid": "comix_b_b00", "source": "comix", "ocr_text": ""},
    ]
    restored = apply_cached_comix_ocr(rows, cached_path)
    assert restored == 1
    assert [r["bubble_uid"] for r in rows] == ["manga_1_b00", "comix_a_b00"]
    assert rows[1]["ocr_text"] == "Watch out!"

    parser = generate_cli()
    args = parser.parse_args(
        [
            "data",
            "prepare",
            "--manga-train-shards",
            "auto",
            "--reuse-comix-ocr-from",
            str(cached_path),
        ]
    )
    assert args.manga_train_shards == ["auto"]
    assert args.reuse_comix_ocr_from == cached_path
