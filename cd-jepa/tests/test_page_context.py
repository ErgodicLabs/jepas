import random
from pathlib import Path

import torch

from cd_jepa.cli import (
    generate_cli,
    handle_data_build_page_context,
    handle_eval_page,
    handle_train_page,
)
from cd_jepa.page_context import (
    PANEL_STATE_MASKED,
    PANEL_STATE_UNMASKED,
    build_page_index_rows,
    select_context_panel_specs,
    select_sibling_bubble_specs,
)
from cd_jepa.page_model import (
    DuplicateAwareInfoNCEQueue,
    PageContextPredictor,
    PagePredictorConfig,
)


def test_build_page_index_and_context_modes() -> None:
    panel_rows = [
        {"panel_uid": "manga_page1_p02", "split": "manga_train", "page_id": "page1"},
        {"panel_uid": "manga_page1_p00", "split": "manga_train", "page_id": "page1"},
        {"panel_uid": "manga_page1_p01", "split": "manga_train", "page_id": "page1"},
        {"panel_uid": "manga_page2_p00", "split": "manga_train", "page_id": "page2"},
    ]
    idx_rows = build_page_index_rows(panel_rows)
    # Page 1 panels ordered by _pXX suffix: indices [1, 2, 0]
    assert idx_rows[2]["page_panel_indices"] == [1, 2, 0]
    assert idx_rows[2]["panel_pos_in_page"] == 1

    rng = random.Random(0)
    ordered = [1, 2, 0]
    assert select_context_panel_specs(ordered, 1, "blind_single", rng) == []
    assert select_context_panel_specs(ordered, 1, "silent_page", rng) == [
        (1, -1, PANEL_STATE_MASKED),
        (0, 1, PANEL_STATE_MASKED),
    ]
    assert select_context_panel_specs(ordered, 1, "causal_context", rng) == [
        (1, -1, PANEL_STATE_UNMASKED),
    ]
    assert select_context_panel_specs(ordered, 1, "bidirectional_infill", rng) == [
        (1, -1, PANEL_STATE_UNMASKED),
        (0, 1, PANEL_STATE_UNMASKED),
    ]

    sibs = [10, 11, 12]
    assert select_sibling_bubble_specs(sibs, 11, "blind_single", rng) == []
    assert select_sibling_bubble_specs(sibs, 11, "silent_page", rng) == []
    assert select_sibling_bubble_specs(sibs, 11, "causal_context", rng) == [(10, -1)]
    assert select_sibling_bubble_specs(sibs, 11, "bidirectional_infill", rng) == [
        (10, -1),
        (12, 1),
    ]


def test_page_context_predictor_handles_blind_and_mixed_masks() -> None:
    cfg = PagePredictorConfig(
        vision_dim=32,
        sonar_dim=64,
        predictor_dim=32,
        predictor_layers=2,
        predictor_heads=4,
    )
    model = PageContextPredictor(cfg)
    patches = torch.randn(3, 16, 32)
    boxes = torch.tensor([[0.1, 0.1, 0.4, 0.4], [0.2, 0.2, 0.6, 0.6], [0.3, 0.1, 0.9, 0.5]])
    ctx_embs = torch.randn(3, 4, 64)
    ctx_pos = torch.tensor([[7, 9, 8, 8], [8, 8, 8, 8], [6, 7, 9, 10]], dtype=torch.long)
    ctx_state = torch.tensor([[1, 2, 0, 0], [0, 0, 0, 0], [2, 2, 1, 2]], dtype=torch.long)
    # Row 1 is completely blind (all ctx & sib invalid) — must produce finite output.
    ctx_valid = torch.tensor(
        [[True, True, False, False], [False, False, False, False], [True, True, True, True]]
    )
    sib_embs = torch.randn(3, 2, 64)
    sib_boxes = torch.rand(3, 2, 4)
    sib_ord = torch.tensor([[5, 6], [6, 6], [5, 7]], dtype=torch.long)
    sib_valid = torch.tensor([[True, False], [False, False], [True, True]])

    out = model(
        patch_tokens=patches,
        box_norm=boxes,
        ctx_panel_embs=ctx_embs,
        ctx_panel_rel_pos=ctx_pos,
        ctx_panel_state=ctx_state,
        ctx_panel_valid=ctx_valid,
        sib_sonar_embs=sib_embs,
        sib_boxes=sib_boxes,
        sib_rel_order=sib_ord,
        sib_valid=sib_valid,
    )
    assert out.shape == (3, 64)
    assert torch.isfinite(out).all()


def test_duplicate_aware_infonce_queue_wraps_and_masks_duplicates() -> None:
    torch.manual_seed(0)
    queue = DuplicateAwareInfoNCEQueue(sonar_dim=16, queue_size=6, temperature=0.07)

    t1 = torch.randn(4, 16)
    g1 = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    loss1, diag1 = queue.compute_loss(t1, t1, text_group_ids=g1, update_queue=True)
    assert diag1["queue_fill"] == 0.0
    assert int(queue.queue_filled.item()) == 4
    assert torch.isfinite(loss1)

    # Next batch collides with group ID 1 already in the queue and wraps queue_ptr.
    t2 = torch.stack([t1[0], torch.randn(16), torch.randn(16), torch.randn(16)], dim=0)
    g2 = torch.tensor([1, 5, 6, 7], dtype=torch.long)
    loss2, diag2 = queue.compute_loss(t2, t2, text_group_ids=g2, update_queue=True)
    assert diag2["queue_fill"] == 4.0
    assert diag2["infonce_masked_negs"] >= 1.0
    assert int(queue.queue_filled.item()) == 6
    assert torch.isfinite(loss2)


def test_cli_parses_v4_page_commands() -> None:
    parser = generate_cli()
    a1 = parser.parse_args(["data", "build-page-context", "--checkpoint", "runs/v3/best.pt"])
    assert a1.func is handle_data_build_page_context
    assert a1.checkpoint == Path("runs/v3/best.pt")

    a2 = parser.parse_args(
        ["train-page", "--backbone-checkpoint", "runs/v3/best.pt", "--epochs", "6"]
    )
    assert a2.func is handle_train_page
    assert a2.epochs == 6

    a3 = parser.parse_args(["eval", "page", "--checkpoint", "runs/v4/best.pt"])
    assert a3.func is handle_eval_page
    assert a3.checkpoint == Path("runs/v4/best.pt")


def test_page_context_predictor_supports_direct_sum_panel_emb_dim() -> None:
    cfg = PagePredictorConfig(
        vision_dim=32,
        sonar_dim=64,
        panel_emb_dim=112,
        predictor_dim=32,
        predictor_layers=2,
        predictor_heads=4,
    )
    model = PageContextPredictor(cfg)
    out = model(
        patch_tokens=torch.randn(2, 16, 32),
        box_norm=torch.tensor([[0.1, 0.1, 0.5, 0.5], [0.2, 0.2, 0.7, 0.7]]),
        ctx_panel_embs=torch.randn(2, 8, 112),
        ctx_panel_rel_pos=torch.full((2, 8), 8, dtype=torch.long),
        ctx_panel_state=torch.ones((2, 8), dtype=torch.long),
        ctx_panel_valid=torch.ones((2, 8), dtype=torch.bool),
        sib_sonar_embs=torch.randn(2, 6, 64),
        sib_boxes=torch.zeros(2, 6, 4),
        sib_rel_order=torch.full((2, 6), 6, dtype=torch.long),
        sib_valid=torch.zeros((2, 6), dtype=torch.bool),
    )
    assert out.shape == (2, 64)
    assert torch.isfinite(out).all()
