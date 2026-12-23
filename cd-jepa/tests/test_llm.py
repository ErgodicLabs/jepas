from pathlib import Path

import torch
import torch.nn as nn

from cd_jepa.cli import generate_cli, handle_eval_llm, handle_train_llm
from cd_jepa.llm_decoder import (
    JepaLlmConfig,
    JepaPrefixProjector,
    LoRALinear,
    clean_module_key,
    extract_trainable_state_dict,
    inject_lora_adapters,
    load_trainable_state_dict,
)
from cd_jepa.page_context import MAX_PANEL_REL_OFFSET, MAX_SIB_REL_OFFSET
from cd_jepa.train_llm import LengthBucketBatchSampler


def test_lora_injection_and_state_dict_roundtrip() -> None:
    torch.manual_seed(0)

    class ToyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(16, 16)
            self.v_proj = nn.Linear(16, 16)
            self.mlp = nn.Linear(16, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.mlp(self.q_proj(x) + self.v_proj(x))

    llm = ToyBlock()
    base_state = {k: v.clone() for k, v in llm.state_dict().items()}
    for p in llm.parameters():
        p.requires_grad_(False)
    replaced = inject_lora_adapters(llm, target_names=("q_proj", "v_proj"), rank=4, alpha=8.0)
    assert replaced == 2
    assert isinstance(llm.q_proj, LoRALinear)
    assert isinstance(llm.v_proj, LoRALinear)
    assert isinstance(llm.mlp, nn.Linear)
    with torch.no_grad():
        llm.q_proj.lora_b.fill_(0.25)

    cfg = JepaLlmConfig(
        vision_dim=32,
        sonar_dim=64,
        bridge_dim=32,
        llm_dim=16,
        num_visual_queries=4,
        resampler_layers=1,
        resampler_heads=4,
    )
    proj = JepaPrefixProjector(cfg)

    x = torch.randn(2, 16)
    out = llm(x)
    out.sum().backward()
    assert llm.q_proj.lora_b.grad is not None
    assert llm.mlp.weight.grad is None

    saved = extract_trainable_state_dict(proj, llm)
    assert len(saved["lora"]) == 4  # lora_a and lora_b for q_proj and v_proj

    llm2 = ToyBlock()
    llm2.load_state_dict(base_state)
    for p in llm2.parameters():
        p.requires_grad_(False)
    inject_lora_adapters(llm2, target_names=("q_proj", "v_proj"), rank=4, alpha=8.0)
    proj2 = JepaPrefixProjector(cfg)
    load_trainable_state_dict(proj2, llm2, saved)
    llm.eval()
    llm2.eval()
    assert torch.allclose(llm(x), llm2(x), atol=1e-6)


def test_jepa_prefix_projector_shapes_and_mask() -> None:
    cfg = JepaLlmConfig(
        vision_dim=32,
        sonar_dim=64,
        bridge_dim=32,
        llm_dim=48,
        num_visual_queries=6,
        resampler_layers=2,
        resampler_heads=4,
    )
    proj = JepaPrefixProjector(cfg)
    bsz = 3
    patches = torch.randn(bsz, 16, 32)
    box = torch.tensor([[0.1, 0.2, 0.5, 0.6]] * bsz)
    ctx_embs = torch.randn(bsz, 4, 64)
    ctx_rel = torch.full((bsz, 4), MAX_PANEL_REL_OFFSET, dtype=torch.long)
    ctx_state = torch.tensor([[1, 2, 0, 0]] * bsz, dtype=torch.long)
    ctx_valid = torch.tensor([[True, True, False, False]] * bsz)
    sib_embs = torch.randn(bsz, 2, 64)
    sib_boxes = torch.zeros(bsz, 2, 4)
    sib_rel = torch.full((bsz, 2), MAX_SIB_REL_OFFSET, dtype=torch.long)
    sib_valid = torch.tensor([[True, False]] * bsz)

    prefix, mask = proj(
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
    # 6 visual + 1 box + 4 ctx + 2 sib + 1 sep = 14 prefix tokens
    assert prefix.shape == (bsz, 14, 48)
    assert mask.shape == (bsz, 14)
    assert mask[:, :7].all()
    assert mask[:, -1].all()
    assert not mask[:, 9].any()
    assert not mask[:, 12].any()


def test_cli_parses_train_llm_and_eval_llm() -> None:
    parser = generate_cli()
    t_args = parser.parse_args(
        [
            "train-llm",
            "--backbone-checkpoint",
            "v3.pt",
            "--patch-cache",
            "p2.safetensors",
            "--epochs",
            "4",
            "--lora-rank",
            "16",
        ]
    )
    assert t_args.func is handle_train_llm
    assert t_args.backbone_checkpoint == Path("v3.pt")
    assert t_args.patch_cache == Path("p2.safetensors")
    assert t_args.lora_rank == 16

    e_args = parser.parse_args(
        [
            "eval",
            "llm",
            "--checkpoint",
            "v6.pt",
            "--gen-eval-count",
            "128",
        ]
    )
    assert e_args.func is handle_eval_llm
    assert e_args.checkpoint == Path("v6.pt")
    assert e_args.gen_eval_count == 128

    t_fast = parser.parse_args(
        [
            "train-llm",
            "--backbone-checkpoint",
            "v3.pt",
            "--no-grad-checkpoint",
            "--compile",
        ]
    )
    assert t_fast.no_grad_checkpoint is True
    assert t_fast.compile is True
    assert t_fast.no_length_bucket is False


def test_length_bucket_sampler_and_clean_key() -> None:
    lengths = [5, 60, 8, 58, 7, 62, 6, 59]
    sampler = LengthBucketBatchSampler(lengths=lengths, batch_size=4, mega_mult=2, seed=7)
    batches = list(sampler)
    assert len(batches) == 2
    spans = [max(lengths[i] for i in b) - min(lengths[i] for i in b) for b in batches]
    assert max(spans) <= 4
    assert clean_module_key("_orig_mod.model.layers.0.q_proj.lora_a") == (
        "model.layers.0.q_proj.lora_a"
    )
