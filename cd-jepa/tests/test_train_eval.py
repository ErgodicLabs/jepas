from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from cd_jepa.cli import generate_cli, handle_eval_run, handle_train
from cd_jepa.losses import (
    effective_rank,
    homomorphic_loss,
    inbatch_infonce_loss,
    relational_visual_anchor_loss,
    sigreg_loss,
)
from cd_jepa.model import CDJepaConfig, CDJepaModel


class DummyVisionBackbone(nn.Module):
    def __init__(self, hidden_dim: int = 32, num_patches: int = 16) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_patches = num_patches
        self.conv = nn.Conv2d(3, hidden_dim, kernel_size=4, stride=4)

    def forward(self, pixel_values: torch.Tensor) -> SimpleNamespace:
        feats = self.conv(pixel_values)  # (B, D, H', W')
        patches = feats.flatten(2).transpose(1, 2)[:, : self.num_patches, :]
        pooled = patches.mean(dim=1)
        return SimpleNamespace(last_hidden_state=patches, pooler_output=pooled)


def test_sigreg_penalizes_collapsed_embeddings() -> None:
    torch.manual_seed(0)
    gaussian = torch.randn(64, 32)
    collapsed = torch.ones(64, 32) * 0.5

    loss_gauss = sigreg_loss(gaussian, num_slices=128)
    loss_collapsed = sigreg_loss(collapsed, num_slices=128)
    assert loss_collapsed.item() > loss_gauss.item() * 5.0


def test_homomorphic_and_anchor_and_infonce_losses() -> None:
    e_m = torch.randn(8, 16)
    e_t = torch.randn(8, 16)
    e_u = e_m + e_t
    assert homomorphic_loss(e_m, e_t, e_u).item() == pytest.approx(0.0, abs=1e-6)

    anchor_self = relational_visual_anchor_loss(e_m, e_m)
    assert anchor_self.item() == pytest.approx(0.0, abs=1e-6)

    info_aligned = inbatch_infonce_loss(e_t, e_t)
    info_shuffled = inbatch_infonce_loss(e_t, torch.roll(e_t, shifts=1, dims=0))
    assert info_aligned.item() < info_shuffled.item()


def test_effective_rank_distinguishes_collapse_from_full_rank() -> None:
    torch.manual_seed(1)
    full = torch.randn(64, 16)
    rank_one = torch.randn(64, 1) @ torch.ones(1, 16)
    assert effective_rank(full) > 10.0
    assert effective_rank(rank_one) == pytest.approx(1.0, abs=1e-2)


def test_cdjepa_model_forward_and_sonar_scaling() -> None:
    cfg = CDJepaConfig(
        sonar_dim=64,
        predictor_dim=32,
        predictor_layers=2,
        predictor_heads=4,
        sonar_scale=0.006,
    )
    model = CDJepaModel(config=cfg, vision_backbone=DummyVisionBackbone(32, 16), vision_dim=32)
    imgs = torch.randn(4, 3, 16, 16)
    boxes = torch.tensor(
        [
            [0.1, 0.1, 0.5, 0.5],
            [0.2, 0.3, 0.8, 0.9],
            [0.0, 0.0, 0.4, 0.4],
            [0.5, 0.5, 1.0, 1.0],
        ]
    )

    e_panel, patches = model.encode_panel(imgs)
    pred = model.predict_dialogue(patches, boxes)
    assert e_panel.shape == (4, 64)
    assert patches.shape == (4, 16, 32)
    assert pred.shape == (4, 64)

    roundtrip = model.from_sonar_space(model.to_sonar_space(pred))
    assert torch.allclose(roundtrip, pred, atol=1e-5)

    model.set_backbone_trainable(False)
    assert all(not p.requires_grad for p in model.vision_model.parameters())
    model.set_backbone_trainable(True)
    assert all(p.requires_grad for p in model.vision_model.parameters())


def test_cli_parses_train_and_eval_run() -> None:
    parser = generate_cli()
    train_args = parser.parse_args(
        ["train", "--run-name", "exp1", "--epochs", "4", "--pred-reg", "infonce"]
    )
    assert train_args.func is handle_train
    assert train_args.run_name == "exp1"
    assert train_args.epochs == 4
    assert train_args.pred_reg == "infonce"

    eval_args = parser.parse_args(["eval", "run", "--checkpoint", "runs/exp1/best.pt"])
    assert eval_args.func is handle_eval_run
    assert eval_args.checkpoint == Path("runs/exp1/best.pt")
