from pathlib import Path

import pytest
import torch

from cd_jepa.cli import (
    generate_cli,
    handle_data_cache_patches,
    handle_eval_flow,
    handle_eval_flow_epoch,
    handle_train_flow,
)
from cd_jepa.flow_model import (
    FlowPageContextModel,
    FlowPredictorConfig,
    compute_sonar_stats,
    sample_logit_normal_timesteps,
)
from cd_jepa.flow_stability import LossSpikes, cloze_hits
from cd_jepa.page_context import MAX_PANEL_REL_OFFSET, MAX_SIB_REL_OFFSET, pool_patch_tokens
from cd_jepa.train_flow import unwrap_state_dict


def test_loss_spikes_require_warmup_and_ignore_falling_loss() -> None:
    detector = LossSpikes(window=4)
    for _ in range(4):
        assert detector.observe(4.0) == (None, False)
    excess, spike = detector.observe(4.25)
    assert excess == pytest.approx(0.25)
    assert spike
    assert detector.observe(3.5) == (-0.5, False)


def test_probe_cloze_counts_only_strictly_higher_distractors() -> None:
    predictions = torch.tensor([[2.0, 0.0], [0.0, 2.0], [1.0, 0.0]])
    candidates = torch.tensor(
        [[[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [1.0, 0.0]]]
    )
    assert cloze_hits(predictions, candidates).tolist() == [True, False, True]


def test_compute_sonar_stats_and_roundtrip() -> None:
    torch.manual_seed(0)
    raw = torch.randn(32, 64) * 0.006 + 0.02
    mean, std = compute_sonar_stats(raw)
    assert mean.shape == (64,)
    assert std.shape == (64,)
    assert (std >= 1e-4).all()

    cfg = FlowPredictorConfig(
        vision_dim=32,
        sonar_dim=64,
        predictor_dim=32,
        predictor_layers=1,
        predictor_heads=4,
        flow_dim=48,
        flow_layers=2,
        time_embed_dim=16,
    )
    model = FlowPageContextModel(cfg, sonar_mean=mean, sonar_std=std)
    normed = model.normalize_sonar(raw)
    assert normed.mean(dim=0).abs().max().item() < 1e-4
    recovered = model.denormalize_sonar(normed)
    assert torch.allclose(recovered, raw, atol=1e-5)


def test_flow_page_context_forward_loss_and_sampling() -> None:
    torch.manual_seed(7)
    cfg = FlowPredictorConfig(
        vision_dim=32,
        sonar_dim=64,
        predictor_dim=32,
        predictor_layers=2,
        predictor_heads=4,
        flow_dim=48,
        flow_layers=2,
        cfg_dropout=0.25,
        time_embed_dim=16,
    )
    mean = torch.full((64,), 0.01)
    std = torch.full((64,), 0.006)
    model = FlowPageContextModel(cfg, sonar_mean=mean, sonar_std=std)

    bsz = 4
    patches = torch.randn(bsz, 9, 32)
    box = torch.tensor([[0.1, 0.1, 0.4, 0.4]] * bsz)
    ctx_embs = torch.randn(bsz, 3, 64) * 0.006
    ctx_rel = torch.full((bsz, 3), MAX_PANEL_REL_OFFSET, dtype=torch.long)
    ctx_state = torch.tensor([[1, 2, 0]] * bsz, dtype=torch.long)
    ctx_valid = torch.tensor([[True, True, False]] * bsz)
    sib_embs = torch.randn(bsz, 2, 64) * 0.006
    sib_boxes = torch.zeros(bsz, 2, 4)
    sib_rel = torch.full((bsz, 2), MAX_SIB_REL_OFFSET, dtype=torch.long)
    sib_valid = torch.tensor([[True, False]] * bsz)
    target = torch.randn(bsz, 64) * 0.006 + 0.01

    cond, ret_std = model.encode_context(
        patch_tokens=patches,
        box_norm=box,
        ctx_panel_embs=ctx_embs,
        ctx_panel_rel_pos=ctx_rel,
        ctx_panel_state=ctx_state,
        ctx_panel_valid=ctx_valid,
        sib_sonar_embs=sib_embs,
        sib_boxes=sib_boxes,
        sib_rel_order=sib_rel,
        sib_valid=sib_valid,
    )
    assert cond.shape == (bsz, 32)
    assert ret_std.shape == (bsz, 64)

    loss = model.compute_flow_loss(cond, target, apply_cfg_dropout=True)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()

    # Verify zero-init flow head receives gradients and sampling works with CFG.
    assert model.flow_net.out_proj.weight.grad is not None
    gen1 = torch.Generator().manual_seed(11)
    gen2 = torch.Generator().manual_seed(22)
    s1 = model.sample_sonar(cond.detach(), num_steps=4, guidance_scale=2.0, generator=gen1)
    s2 = model.sample_sonar(cond.detach(), num_steps=4, guidance_scale=2.0, generator=gen2)
    assert s1.shape == (bsz, 64)
    assert torch.isfinite(s1).all()
    assert not torch.allclose(s1, s2)


def test_sample_logit_normal_timesteps_bounds() -> None:
    t = sample_logit_normal_timesteps(512, device=torch.device("cpu"))
    assert t.shape == (512,)
    assert float(t.min().item()) >= 1e-4
    assert float(t.max().item()) <= 1.0 - 1e-4


def test_cli_parses_train_flow_and_eval_flow() -> None:
    parser = generate_cli()
    t_args = parser.parse_args(
        [
            "train-flow",
            "--backbone-checkpoint",
            "v3.pt",
            "--init-context-from",
            "v4.pt",
            "--epochs",
            "10",
            "--flow-layers",
            "8",
            "--no-mask-duplicates",
            "--stability-probe-size",
            "256",
        ]
    )
    assert t_args.func is handle_train_flow
    assert t_args.backbone_checkpoint == Path("v3.pt")
    assert t_args.init_context_from == Path("v4.pt")
    assert t_args.flow_layers == 8
    assert t_args.no_mask_duplicates
    assert t_args.stability_probe_size == 256

    e_args = parser.parse_args(
        [
            "eval",
            "flow",
            "--checkpoint",
            "v5.pt",
            "--num-steps",
            "25",
            "--guidance-scale",
            "2.0",
        ]
    )
    assert e_args.func is handle_eval_flow
    assert e_args.checkpoint == Path("v5.pt")
    assert e_args.num_steps == 25
    assert e_args.guidance_scale == pytest.approx(2.0)

    c_args = parser.parse_args(
        ["data", "cache-patches", "--checkpoint", "v3.pt", "--patch-pool", "2"]
    )
    assert c_args.func is handle_data_cache_patches
    assert c_args.patch_pool == 2

    t_fast = parser.parse_args(
        [
            "train-flow",
            "--backbone-checkpoint",
            "v3.pt",
            "--resume-from",
            "v5_last.pt",
            "--patch-cache",
            "patches.safetensors",
            "--patch-pool",
            "2",
            "--compile",
            "--async-eval",
            "--preview-every",
            "2",
        ]
    )
    assert t_fast.resume_from == Path("v5_last.pt")
    assert t_fast.patch_cache == Path("patches.safetensors")
    assert t_fast.patch_pool == 2
    assert t_fast.compile is True
    assert t_fast.async_eval is True
    assert t_fast.preview_every == 2

    ep_args = parser.parse_args(
        [
            "eval",
            "flow-epoch",
            "--checkpoint",
            "ep01.pt",
            "--output-dir",
            "out_dir",
            "--run-preview",
        ]
    )
    assert ep_args.func is handle_eval_flow_epoch
    assert ep_args.run_preview is True


def test_pool_patch_tokens_and_unwrap_state_dict() -> None:
    patches = torch.arange(2 * 16 * 4, dtype=torch.float32).reshape(2, 16, 4)
    same = pool_patch_tokens(patches, patch_pool=1)
    assert torch.equal(same, patches)
    pooled = pool_patch_tokens(patches, patch_pool=2)
    assert pooled.shape == (2, 4, 4)

    lin = torch.nn.Linear(4, 2)
    unwrapped = unwrap_state_dict(lin)
    assert set(unwrapped.keys()) == {"weight", "bias"}
