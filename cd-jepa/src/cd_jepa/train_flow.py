import json
import os
import shutil
import subprocess
import sys
import textwrap
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image, ImageDraw
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from tqdm import tqdm

from cd_jepa import tracking
from cd_jepa.build_eval import (
    EVAL_SPLITS,
    SONAR_DECODER_ID,
    decode_sonar_vectors,
    evaluate_cloze_retrieval,
)
from cd_jepa.evaluate import load_checkpoint_model
from cd_jepa.flow_model import FlowPageContextModel, FlowPredictorConfig, compute_sonar_stats
from cd_jepa.flow_stability import PROBE_FOLLOWUP, FlowRetrievalProbe, LossSpikes
from cd_jepa.infer import load_bubble_font
from cd_jepa.masking import mask_panel_boxes
from cd_jepa.page_context import (
    EVAL_CONTEXT_MODES,
    PageContextDialogueDataset,
    pool_patch_tokens,
)
from cd_jepa.page_model import DuplicateAwareInfoNCEQueue
from cd_jepa.train import seed_everything


def unwrap_state_dict(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Strip torch.compile _orig_mod prefixes so checkpoints load cleanly without compile."""
    return {
        k.replace("._orig_mod.", ".").replace("_orig_mod.", ""): v
        for k, v in module.state_dict().items()
    }


def load_patch_cache_tensor(patch_cache_path: Path, device: torch.device) -> torch.Tensor:
    """Load precomputed bfloat16 panel patch tokens directly onto target device."""
    patches = load_file(str(patch_cache_path))["patches"]
    target_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    return patches.to(device=device, dtype=target_dtype, non_blocking=True)


@dataclass
class FlowTrainConfig:
    processed_dir: Path
    backbone_checkpoint: Path
    output_dir: Path
    init_context_from: Path | None = None
    resume_from: Path | None = None
    patch_cache: Path | None = None
    patch_pool: int = 1
    compile_model: bool = False
    async_eval: bool = False
    preview_every: int = 0
    sonar_decoder_id: str = SONAR_DECODER_ID
    epochs: int = 10
    batch_size: int = 128
    num_workers: int = 8
    lr_flow: float = 3e-4
    lr_context: float = 1e-4
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    w_flow: float = 1.0
    w_infonce: float = 0.15
    queue_size: int = 4096
    temperature: float = 0.07
    predictor_layers: int = 6
    predictor_heads: int = 8
    predictor_dim: int = 512
    flow_dim: int = 768
    flow_layers: int = 8
    dropout: float = 0.1
    cfg_dropout: float = 0.1
    eval_steps: int = 20
    eval_cfg: float = 2.0
    seed: int = 42
    log_every: int = 50
    mask_duplicates: bool = True
    stability_probe_size: int = 0


def build_panel_other_sonar_lookup(
    processed_dir: Path,
    sonar_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, list[int], torch.Tensor]:
    """Load cached panel embeddings in native SONAR units and sum of SONAR embeddings per panel."""
    page_dir = processed_dir / "page_context"
    panel_masked = (
        load_file(str(page_dir / "panel_emb_masked.safetensors"))["embeddings"].float()
        * sonar_scale
    )
    panel_unmasked = (
        load_file(str(page_dir / "panel_emb_unmasked.safetensors"))["embeddings"].float()
        * sonar_scale
    )

    panel_rows = pq.read_table(processed_dir / "panels.parquet").to_pylist()
    bubble_rows = pq.read_table(processed_dir / "bubbles.parquet").to_pylist()
    sonar_bank = load_file(str(processed_dir / "sonar_embeddings.safetensors"))[
        "embeddings"
    ].float()

    uid_to_pidx = {str(r["panel_uid"]): idx for idx, r in enumerate(panel_rows)}
    bubble_to_pidx: list[int] = []
    panel_sonar_sum = torch.zeros_like(panel_masked)
    for b_idx, row in enumerate(bubble_rows):
        p_idx = uid_to_pidx[str(row["panel_uid"])]
        bubble_to_pidx.append(p_idx)
        panel_sonar_sum[p_idx] += sonar_bank[b_idx]

    return panel_masked, panel_unmasked, bubble_to_pidx, panel_sonar_sum


@torch.no_grad()
def evaluate_flow_mode(
    vision_model: torch.nn.Module | None,
    model: FlowPageContextModel,
    processed_dir: Path,
    split: str,
    mode: str,
    device: torch.device,
    panel_lookup: tuple[torch.Tensor, torch.Tensor, list[int], torch.Tensor],
    panel_patches: torch.Tensor | None = None,
    batch_size: int = 128,
    num_workers: int = 8,
    num_steps: int = 20,
    guidance_scale: float = 2.0,
    seed: int = 42,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor, list[int]]:
    model.eval()
    use_cache = panel_patches is not None
    ds = PageContextDialogueDataset(
        processed_dir=processed_dir,
        split=split,
        mode=mode,
        sonar_scale=model.config.sonar_scale,
        skip_image=use_cache,
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0 if use_cache else num_workers,
        pin_memory=(device.type == "cuda"),
    )
    cloze_rows = pq.read_table(processed_dir / "eval" / f"cloze_{split}.parquet").to_pylist()
    cloze_by_bubble = {int(r["bubble_idx"]): r for r in cloze_rows}

    use_amp = device.type == "cuda"
    gen1 = torch.Generator(device=device)
    gen1.manual_seed(seed + 101)
    gen2 = torch.Generator(device=device)
    gen2.manual_seed(seed + 202)

    all_s1: list[torch.Tensor] = []
    all_s2: list[torch.Tensor] = []
    all_ret: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []
    all_b_ids: list[int] = []
    flow_losses: list[float] = []

    for batch in tqdm(loader, desc=f"EvalFlow {split} [{mode}]", leave=False):
        box_norm = batch["box_norm"].to(device, non_blocking=True)
        target_sonar = batch["target_sonar"].to(device, non_blocking=True)
        ctx_panel_embs = batch["ctx_panel_embs"].to(device, non_blocking=True)
        ctx_panel_rel_pos = batch["ctx_panel_rel_pos"].to(device, non_blocking=True)
        ctx_panel_state = batch["ctx_panel_state"].to(device, non_blocking=True)
        ctx_panel_valid = batch["ctx_panel_valid"].to(device, non_blocking=True)
        sib_sonar_embs = batch["sib_sonar_embs"].to(device, non_blocking=True)
        sib_boxes = batch["sib_boxes"].to(device, non_blocking=True)
        sib_rel_order = batch["sib_rel_order"].to(device, non_blocking=True)
        sib_valid = batch["sib_valid"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            if panel_patches is not None:
                p_idxs = batch["panel_idx"].to(device, non_blocking=True)
                patches = panel_patches[p_idxs]
            else:
                if vision_model is None:
                    raise ValueError("vision_model is required when panel_patches is None")
                img_a = batch["img_all_masked"].to(device, non_blocking=True)
                raw_patches = vision_model(pixel_values=img_a).last_hidden_state
                patches = pool_patch_tokens(raw_patches, patch_pool=model.config.patch_pool)
            cond, ret_std = model.encode_context(
                patch_tokens=patches,
                box_norm=box_norm,
                ctx_panel_embs=ctx_panel_embs,
                ctx_panel_rel_pos=ctx_panel_rel_pos,
                ctx_panel_state=ctx_panel_state,
                ctx_panel_valid=ctx_panel_valid,
                sib_sonar_embs=sib_sonar_embs,
                sib_boxes=sib_boxes,
                sib_rel_order=sib_rel_order,
                sib_valid=sib_valid,
            )
            f_loss = model.compute_flow_loss(cond, target_sonar, apply_cfg_dropout=False)
            s1 = model.sample_sonar(
                cond, num_steps=num_steps, guidance_scale=guidance_scale, generator=gen1
            )
            s2 = model.sample_sonar(
                cond, num_steps=num_steps, guidance_scale=guidance_scale, generator=gen2
            )

        flow_losses.append(float(f_loss.item()))
        all_s1.append(s1.float().cpu())
        all_s2.append(s2.float().cpu())
        all_ret.append(model.context_predictor.to_sonar_space(ret_std.float()).cpu())
        all_targets.append(target_sonar.float().cpu())
        all_b_ids.extend(int(x) for x in batch["bubble_idx"].tolist())

    s1_t = torch.cat(all_s1, dim=0)
    s2_t = torch.cat(all_s2, dim=0)
    ret_t = torch.cat(all_ret, dim=0)
    tgt_t = torch.cat(all_targets, dim=0)

    eps = 1e-8
    sample_cos = float(
        (
            (s1_t * tgt_t).sum(dim=-1)
            / (s1_t.norm(dim=-1).clamp(min=eps) * tgt_t.norm(dim=-1).clamp(min=eps))
        )
        .mean()
        .item()
    )
    sample_rel_l2 = float(
        ((s1_t - tgt_t).norm(dim=-1) / tgt_t.norm(dim=-1).clamp(min=eps)).mean().item()
    )
    sample_norm_ratio = float(
        (s1_t.norm(dim=-1).mean() / tgt_t.norm(dim=-1).mean().clamp(min=eps)).item()
    )
    pair_cos = float(
        (
            (s1_t * s2_t).sum(dim=-1)
            / (s1_t.norm(dim=-1).clamp(min=eps) * s2_t.norm(dim=-1).clamp(min=eps))
        )
        .mean()
        .item()
    )

    # Homomorphic round-trip check: E_V(I_masked) + other_siblings + sample_1 vs E_V(I_unmasked).
    panel_masked, panel_unmasked, bubble_to_pidx, panel_sonar_sum = panel_lookup
    p_idxs = torch.tensor([bubble_to_pidx[b_id] for b_id in all_b_ids], dtype=torch.long)
    e_masked = panel_masked[p_idxs]
    e_unmasked = panel_unmasked[p_idxs]
    e_other_sibs = panel_sonar_sum[p_idxs] - tgt_t
    e_base = e_masked + e_other_sibs
    e_pred_unmasked = e_base + s1_t

    homo_rt_cos = float(
        (
            (e_pred_unmasked * e_unmasked).sum(dim=-1)
            / (e_pred_unmasked.norm(dim=-1).clamp(min=eps) * e_unmasked.norm(dim=-1).clamp(min=eps))
        )
        .mean()
        .item()
    )
    homo_base_cos = float(
        (
            (e_base * e_unmasked).sum(dim=-1)
            / (e_base.norm(dim=-1).clamp(min=eps) * e_unmasked.norm(dim=-1).clamp(min=eps))
        )
        .mean()
        .item()
    )

    sonar_bank = load_file(str(processed_dir / "sonar_embeddings.safetensors"))["embeddings"]
    dist_10 = [cloze_by_bubble[b_id]["distractors_10"] for b_id in all_b_ids]
    dist_50 = [cloze_by_bubble[b_id]["distractors_50"] for b_id in all_b_ids]

    metrics: dict[str, Any] = {
        "split": split,
        "mode": mode,
        "num_bubbles": len(all_b_ids),
        "flow_loss": float(np.mean(flow_losses)),
        "sample_cosine": sample_cos,
        "sample_rel_l2": sample_rel_l2,
        "sample_norm_ratio": sample_norm_ratio,
        "sample_diversity": 1.0 - pair_cos,
        "homo_roundtrip_cos": homo_rt_cos,
        "homo_roundtrip_baseline_cos": homo_base_cos,
        "homo_roundtrip_delta": homo_rt_cos - homo_base_cos,
        "sample_cloze_1in10": evaluate_cloze_retrieval(
            s1_t, sonar_bank, all_b_ids, dist_10, metric="cosine"
        ),
        "sample_cloze_1in50": evaluate_cloze_retrieval(
            s1_t, sonar_bank, all_b_ids, dist_50, metric="cosine"
        ),
        "sample_cloze_1in10_l2": evaluate_cloze_retrieval(
            s1_t, sonar_bank, all_b_ids, dist_10, metric="l2"
        ),
        "sample_cloze_1in50_l2": evaluate_cloze_retrieval(
            s1_t, sonar_bank, all_b_ids, dist_50, metric="l2"
        ),
        "retrieval_cloze_1in10": evaluate_cloze_retrieval(
            ret_t, sonar_bank, all_b_ids, dist_10, metric="cosine"
        ),
        "retrieval_cloze_1in50": evaluate_cloze_retrieval(
            ret_t, sonar_bank, all_b_ids, dist_50, metric="cosine"
        ),
    }
    return metrics, s1_t, s2_t, all_b_ids


@torch.no_grad()
def generate_epoch_flow_preview(
    model: FlowPageContextModel,
    vision_model: torch.nn.Module | None,
    panel_patches: torch.Tensor | None,
    processed_dir: Path,
    out_png: Path,
    epoch: int,
    device: torch.device,
    sonar_decoder_id: str = SONAR_DECODER_ID,
    num_steps: int = 25,
    guidance_scale: float = 2.0,
) -> None:
    """Decode the 8 held-out test spot-check panels in native SONAR space for an epoch preview."""
    model.eval()
    qual_spec = json.loads((processed_dir / "eval" / "qualitative_test.json").read_text())
    qual_items = [(sp, int(b)) for sp in ("manga_test", "comix_test") for b in qual_spec[sp][:4]]
    use_cache = panel_patches is not None

    decode_slots: list[tuple[str, str]] = [
        ("blind_single", "s1"),
        ("blind_single", "s2"),
        ("silent_page", "s1"),
        ("causal_context", "s1"),
        ("bidirectional_infill", "s1"),
        ("bidirectional_infill", "s2"),
    ]
    vecs_by_key: dict[tuple[str, int, str, str], torch.Tensor] = {}
    use_amp = device.type == "cuda"

    for mode in EVAL_CONTEXT_MODES:
        gen1 = torch.Generator(device=device).manual_seed(143)
        gen2 = torch.Generator(device=device).manual_seed(244)
        for sp in ("manga_test", "comix_test"):
            ds = PageContextDialogueDataset(
                processed_dir=processed_dir,
                split=sp,
                mode=mode,
                sonar_scale=model.config.sonar_scale,
                skip_image=use_cache,
            )
            bidx_to_ds = {int(b): i for i, b in enumerate(ds.split_bubble_indices)}
            sp_bids = [b for s, b in qual_items if s == sp]
            items = [ds[bidx_to_ds[b]] for b in sp_bids]
            batch: dict[str, torch.Tensor] = {}
            for k, val in items[0].items():
                if isinstance(val, torch.Tensor):
                    batch[k] = torch.stack([it[k] for it in items]).to(device)
                elif isinstance(val, int):
                    batch[k] = torch.tensor(
                        [it[k] for it in items], dtype=torch.long, device=device
                    )
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                if panel_patches is not None:
                    patches = panel_patches[batch["panel_idx"]]
                else:
                    if vision_model is None:
                        raise ValueError("vision_model is required when panel_patches is None")
                    raw_p = vision_model(pixel_values=batch["img_all_masked"]).last_hidden_state
                    patches = pool_patch_tokens(raw_p, patch_pool=model.config.patch_pool)
                cond, _ = model.encode_context(
                    patch_tokens=patches,
                    box_norm=batch["box_norm"],
                    ctx_panel_embs=batch["ctx_panel_embs"],
                    ctx_panel_rel_pos=batch["ctx_panel_rel_pos"],
                    ctx_panel_state=batch["ctx_panel_state"],
                    ctx_panel_valid=batch["ctx_panel_valid"],
                    sib_sonar_embs=batch["sib_sonar_embs"],
                    sib_boxes=batch["sib_boxes"],
                    sib_rel_order=batch["sib_rel_order"],
                    sib_valid=batch["sib_valid"],
                )
                s1 = (
                    model.sample_sonar(
                        cond, num_steps=num_steps, guidance_scale=guidance_scale, generator=gen1
                    )
                    .float()
                    .cpu()
                )
                s2 = (
                    model.sample_sonar(
                        cond, num_steps=num_steps, guidance_scale=guidance_scale, generator=gen2
                    )
                    .float()
                    .cpu()
                )
            for i, b_id in enumerate(sp_bids):
                vecs_by_key[(sp, b_id, mode, "s1")] = s1[i]
                vecs_by_key[(sp, b_id, mode, "s2")] = s2[i]

    stacked = torch.stack(
        [vecs_by_key[(sp, b, m, tag)] for m, tag in decode_slots for sp, b in qual_items], dim=0
    )
    decoded_all = decode_sonar_vectors(stacked, sonar_decoder_id, device)

    panel_rows = pq.read_table(processed_dir / "panels.parquet").to_pylist()
    bubble_rows = pq.read_table(processed_dir / "bubbles.parquet").to_pylist()
    panel_by_uid = {str(r["panel_uid"]): r for r in panel_rows}

    n_q = len(qual_items)
    records: list[dict[str, Any]] = []
    for idx, (sp, b_id) in enumerate(qual_items):
        row = bubble_rows[b_id]
        uid_label = str(row["bubble_uid"])
        rec: dict[str, Any] = {
            "split": sp,
            "bubble_idx": b_id,
            "bubble_uid": f"{uid_label} (Ep {epoch})",
            "panel_uid": row["panel_uid"],
            "bbox_norm": row["bbox_norm"],
            "ocr_text": row["ocr_text"],
        }
        for slot_idx, (m, tag) in enumerate(decode_slots):
            rec[f"{m}_{tag}"] = decoded_all[slot_idx * n_q + idx]
        records.append(rec)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_png.with_suffix(".json").write_text(json.dumps(records, indent=2) + "\n")
    render_flow_qualitative_grid(processed_dir, records, panel_by_uid, out_png)
    print(f"Saved epoch {epoch} flow qualitative preview -> {out_png}")


def run_train_flow(cfg: FlowTrainConfig) -> Path:
    if cfg.stability_probe_size < 0:
        raise ValueError("stability_probe_size must be nonnegative")
    if cfg.stability_probe_size and cfg.patch_cache is None:
        raise ValueError("The stability probe requires a patch cache")
    seed_everything(cfg.seed)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    if use_amp:
        torch.set_float32_matmul_precision("high")

    panel_patches: torch.Tensor | None = None
    vision_model: torch.nn.Module | None = None
    if cfg.patch_cache is not None:
        backbone_meta = torch.load(cfg.backbone_checkpoint, map_location="cpu", weights_only=False)
        backbone_cfg = backbone_meta["model_config"]
        sonar_scale = float(backbone_cfg["sonar_scale"])
        sonar_dim = int(backbone_cfg["sonar_dim"])
        panel_patches = load_patch_cache_tensor(cfg.patch_cache, device=device)
        vision_dim = int(panel_patches.shape[-1])
        print(
            f"Loaded GPU-resident patch cache from {cfg.patch_cache} "
            f"(shape={tuple(panel_patches.shape)}, dtype={panel_patches.dtype})"
        )
    else:
        backbone_model = load_checkpoint_model(cfg.backbone_checkpoint, device)
        vision_model = backbone_model.vision_model
        vision_model.eval()
        for p in vision_model.parameters():
            p.requires_grad_(False)
        sonar_scale = float(backbone_model.sonar_scale.item())
        sonar_dim = int(backbone_model.config.sonar_dim)
        vision_dim = int(backbone_model.vision_dim)

    # Compute exact per-dimension SONAR normalization statistics from manga_train only.
    bubble_rows = pq.read_table(cfg.processed_dir / "bubbles.parquet").to_pylist()
    sonar_bank = load_file(str(cfg.processed_dir / "sonar_embeddings.safetensors"))["embeddings"]
    train_indices = [idx for idx, row in enumerate(bubble_rows) if row["split"] == "manga_train"]
    sonar_mean, sonar_std = compute_sonar_stats(sonar_bank[train_indices])

    flow_cfg = FlowPredictorConfig(
        vision_dim=vision_dim,
        sonar_dim=sonar_dim,
        predictor_dim=cfg.predictor_dim,
        predictor_layers=cfg.predictor_layers,
        predictor_heads=cfg.predictor_heads,
        dropout=cfg.dropout,
        sonar_scale=sonar_scale,
        flow_dim=cfg.flow_dim,
        flow_layers=cfg.flow_layers,
        flow_dropout=cfg.dropout,
        cfg_dropout=cfg.cfg_dropout,
        patch_pool=cfg.patch_pool,
    )
    model = FlowPageContextModel(flow_cfg, sonar_mean=sonar_mean, sonar_std=sonar_std).to(device)

    start_epoch = 0
    best_score = -1.0
    if cfg.resume_from is not None:
        res_payload = torch.load(cfg.resume_from, map_location="cpu", weights_only=False)
        model.load_state_dict(res_payload["model_state_dict"])
        start_epoch = int(res_payload.get("epoch", 0))
        best_score = float(res_payload.get("selection_score", -1.0))
        print(
            f"Resumed full FlowPageContextModel from {cfg.resume_from} "
            f"(start_epoch={start_epoch}, prev_best={best_score:.4f})"
        )
    elif cfg.init_context_from is not None:
        init_payload = torch.load(cfg.init_context_from, map_location="cpu", weights_only=False)
        model.context_predictor.load_state_dict(init_payload["predictor_state_dict"])
        print(f"Warm-started context_predictor from {cfg.init_context_from}")

    if cfg.compile_model and device.type == "cuda":
        model.context_predictor = torch.compile(model.context_predictor)  # type: ignore[assignment]
        model.flow_net = torch.compile(model.flow_net)  # type: ignore[assignment]
        print("Enabled torch.compile on context_predictor and flow_net")

    queue = DuplicateAwareInfoNCEQueue(
        sonar_dim=flow_cfg.sonar_dim,
        queue_size=cfg.queue_size,
        temperature=cfg.temperature,
    ).to(device)

    use_cache = panel_patches is not None
    train_ds = PageContextDialogueDataset(
        processed_dir=cfg.processed_dir,
        split="manga_train",
        mode="train_mixed",
        sonar_scale=sonar_scale,
        seed=cfg.seed,
        skip_image=use_cache,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=min(cfg.num_workers, 4) if use_cache else cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(cfg.num_workers > 0 and not cfg.stability_probe_size),
        drop_last=True,
        generator=(torch.Generator().manual_seed(cfg.seed) if cfg.stability_probe_size else None),
    )

    param_groups = [
        {"params": list(model.context_predictor.parameters()), "lr": cfg.lr_context},
        {
            "params": list(model.flow_net.parameters()) + [model.null_cond],
            "lr": cfg.lr_flow,
        },
    ]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.weight_decay)
    total_steps = max(cfg.epochs * len(train_loader), 1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=1e-6
    )

    panel_lookup = build_panel_other_sonar_lookup(cfg.processed_dir, sonar_scale=sonar_scale)
    probe = (
        FlowRetrievalProbe(
            cfg.processed_dir, model, panel_patches, sonar_bank, cfg.stability_probe_size
        )
        if cfg.stability_probe_size and panel_patches is not None
        else None
    )
    spikes = LossSpikes()
    followups: set[int] = set()
    stability_path = cfg.output_dir / "stability_steps.jsonl"
    if probe is not None:
        with stability_path.open("x") as f:
            f.write(
                json.dumps(
                    {"global_step": 0, "probe_count": probe.count, "probe_after": probe.recall()}
                )
                + "\n"
            )
    n_flow_params = sum(p.numel() for p in model.flow_net.parameters())
    n_ctx_params = sum(p.numel() for p in model.context_predictor.parameters())
    print(
        f"FlowPageContextModel params: context={n_ctx_params:,}, flow={n_flow_params:,}, "
        f"total={n_ctx_params + n_flow_params:,}"
    )

    (cfg.output_dir / "config.json").write_text(
        json.dumps(
            {
                "flow_config": asdict(flow_cfg),
                "train_config": {
                    k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()
                },
                "train_bubbles": len(train_ds),
                "steps_per_epoch": len(train_loader),
                "context_params": n_ctx_params,
                "flow_params": n_flow_params,
            },
            indent=2,
        )
        + "\n"
    )
    run = tracking.start_run(cfg)

    metrics_path = cfg.output_dir / "metrics.jsonl"
    step_losses_path = cfg.output_dir / "step_losses.jsonl"
    best_path = cfg.output_dir / "best.pt"
    last_path = cfg.output_dir / "last.pt"
    async_ckpt_dir = cfg.output_dir / "async_eval_ckpts"
    best_score_file = cfg.output_dir / "best_score.json"
    if cfg.async_eval and best_score > -1.0 and not best_score_file.exists():
        best_score_file.write_text(
            json.dumps({"best_score": best_score, "epoch": start_epoch}) + "\n"
        )
    global_step = 0
    end_epoch = start_epoch + cfg.epochs
    eval_proc: subprocess.Popen[bytes] | None = None

    for epoch in range(start_epoch + 1, end_epoch + 1):
        t0 = time.time()
        model.train()
        if probe is not None:
            train_ds.mixed_mode_epoch = epoch
        running: dict[str, list[float]] = {
            "total": [],
            "flow": [],
            "infonce": [],
            "grad_norm": [],
            "infonce_pos_cos": [],
        }
        window: dict[str, list[float]] = {k: [] for k in running}

        pbar = tqdm(train_loader, desc=f"FlowEpoch {epoch}/{end_epoch}")
        for batch in pbar:
            global_step += 1
            box_norm = batch["box_norm"].to(device, non_blocking=True)
            target_sonar = batch["target_sonar"].to(device, non_blocking=True)
            text_group_ids = batch["text_group_id"].to(device, non_blocking=True)
            ctx_panel_embs = batch["ctx_panel_embs"].to(device, non_blocking=True)
            ctx_panel_rel_pos = batch["ctx_panel_rel_pos"].to(device, non_blocking=True)
            ctx_panel_state = batch["ctx_panel_state"].to(device, non_blocking=True)
            ctx_panel_valid = batch["ctx_panel_valid"].to(device, non_blocking=True)
            sib_sonar_embs = batch["sib_sonar_embs"].to(device, non_blocking=True)
            sib_boxes = batch["sib_boxes"].to(device, non_blocking=True)
            sib_rel_order = batch["sib_rel_order"].to(device, non_blocking=True)
            sib_valid = batch["sib_valid"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                if panel_patches is not None:
                    p_idxs = batch["panel_idx"].to(device, non_blocking=True)
                    patches = panel_patches[p_idxs]
                else:
                    if vision_model is None:
                        raise ValueError("vision_model is required when panel_patches is None")
                    img_a = batch["img_all_masked"].to(device, non_blocking=True)
                    with torch.no_grad():
                        raw_p = vision_model(pixel_values=img_a).last_hidden_state
                        patches = pool_patch_tokens(raw_p, patch_pool=cfg.patch_pool)
                cond, ret_std = model.encode_context(
                    patch_tokens=patches,
                    box_norm=box_norm,
                    ctx_panel_embs=ctx_panel_embs,
                    ctx_panel_rel_pos=ctx_panel_rel_pos,
                    ctx_panel_state=ctx_panel_state,
                    ctx_panel_valid=ctx_panel_valid,
                    sib_sonar_embs=sib_sonar_embs,
                    sib_boxes=sib_boxes,
                    sib_rel_order=sib_rel_order,
                    sib_valid=sib_valid,
                )
                l_flow = model.compute_flow_loss(cond, target_sonar, apply_cfg_dropout=True)
                target_std = model.context_predictor.from_sonar_space(target_sonar)
                l_nce, nce_diag = queue.compute_loss(
                    ret_std,
                    target_std,
                    text_group_ids=text_group_ids,
                    update_queue=True,
                    mask_duplicates=cfg.mask_duplicates,
                )
                loss = cfg.w_flow * l_flow + cfg.w_infonce * l_nce

            loss.backward()
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item()
            )
            step_vals = {
                "total": float(loss.item()),
                "flow": float(l_flow.item()),
                "infonce": float(l_nce.item()),
                "grad_norm": grad_norm,
                "infonce_pos_cos": nce_diag["infonce_pos_cos"],
            }
            pre_probe = None
            excess, spike = None, False
            if probe is not None and nce_diag["queue_fill"] == cfg.queue_size:
                excess, spike = spikes.observe(step_vals["infonce"])
                if spike:
                    pre_probe = probe.recall()
                    followups.add(global_step + PROBE_FOLLOWUP)

            optimizer.step()
            scheduler.step()

            if probe is not None:
                post_probe = None
                if spike or global_step in followups or global_step % cfg.log_every == 0:
                    post_probe = probe.recall()
                    followups.discard(global_step)
                with stability_path.open("a") as f:
                    f.write(
                        json.dumps(
                            {
                                "epoch": epoch,
                                "global_step": global_step,
                                **step_vals,
                                **nce_diag,
                                "clipped": grad_norm > cfg.grad_clip,
                                "infonce_excess": excess,
                                "infonce_spike": spike,
                                "probe_before": pre_probe,
                                "probe_after": post_probe,
                            }
                        )
                        + "\n"
                    )
            for key, val in step_vals.items():
                running[key].append(val)
                window[key].append(val)

            if global_step % cfg.log_every == 0:
                win_avg = {k: float(np.mean(v)) for k, v in window.items()}
                with step_losses_path.open("a") as f:
                    f.write(
                        json.dumps({"epoch": epoch, "global_step": global_step, **win_avg}) + "\n"
                    )
                tracking.log_step(run, global_step, win_avg)
                pbar.set_postfix(
                    tot=f"{win_avg['total']:.3f}",
                    fm=f"{win_avg['flow']:.3f}",
                    nce=f"{win_avg['infonce']:.2f}",
                    gn=f"{win_avg['grad_norm']:.2f}",
                )
                for v in window.values():
                    v.clear()

        train_avgs = {k: float(np.mean(v)) for k, v in running.items()}
        train_elapsed = round(time.time() - t0, 1)
        run_preview = cfg.preview_every > 0 and (
            epoch % cfg.preview_every == 0 or epoch == end_epoch
        )

        if cfg.async_eval:
            if eval_proc is not None:
                ret_code = eval_proc.wait()
                if ret_code != 0:
                    raise RuntimeError(f"Background flow-epoch eval failed with code {ret_code}")
            async_ckpt_dir.mkdir(parents=True, exist_ok=True)
            ep_ckpt = async_ckpt_dir / f"ep{epoch:03d}.pt"
            ckpt_payload = {
                "epoch": epoch,
                "flow_config": asdict(flow_cfg),
                "backbone_checkpoint": str(cfg.backbone_checkpoint),
                "model_state_dict": unwrap_state_dict(model),
                "selection_score": best_score,
            }
            torch.save(ckpt_payload, ep_ckpt)
            shutil.copy2(ep_ckpt, last_path)
            cmd = [
                sys.executable,
                "-m",
                "cd_jepa.cli",
                "eval",
                "flow-epoch",
                "--checkpoint",
                str(ep_ckpt),
                "--output-dir",
                str(cfg.output_dir),
                "--processed-dir",
                str(cfg.processed_dir),
                "--batch-size",
                str(cfg.batch_size),
                "--num-workers",
                str(cfg.num_workers),
                "--num-steps",
                str(cfg.eval_steps),
                "--guidance-scale",
                str(cfg.eval_cfg),
                "--seed",
                str(cfg.seed),
                "--train-metrics-json",
                json.dumps(train_avgs),
                "--elapsed-sec",
                str(train_elapsed),
                "--sonar-decoder-id",
                cfg.sonar_decoder_id,
            ]
            if cfg.patch_cache is not None:
                cmd.extend(["--patch-cache", str(cfg.patch_cache)])
            if run_preview:
                cmd.append("--run-preview")
            print(
                f"[FlowEpoch {epoch}/{end_epoch}] train_sec={train_elapsed:.1f}s "
                f"fm={train_avgs['flow']:.4f} nce={train_avgs['infonce']:.3f} "
                f"-> launched async eval/preview worker"
            )
            eval_proc = subprocess.Popen(cmd)
            continue

        val_metrics: dict[str, dict[str, Any]] = {}
        for sp in ("manga_val", "comix_val"):
            val_metrics[sp] = {}
            for mode in EVAL_CONTEXT_MODES:
                m, _, _, _ = evaluate_flow_mode(
                    vision_model=vision_model,
                    model=model,
                    processed_dir=cfg.processed_dir,
                    split=sp,
                    mode=mode,
                    device=device,
                    panel_lookup=panel_lookup,
                    panel_patches=panel_patches,
                    batch_size=cfg.batch_size,
                    num_workers=cfg.num_workers,
                    num_steps=cfg.eval_steps,
                    guidance_scale=cfg.eval_cfg,
                    seed=cfg.seed,
                )
                val_metrics[sp][mode] = m

        # Select best checkpoint by mean sampled 1-in-10 Cloze R@1 across page-context modes.
        mv = val_metrics["manga_val"]
        score = float(
            np.mean(
                [
                    mv[m]["sample_cloze_1in10"]["recall_at_1"]
                    for m in ("silent_page", "causal_context", "bidirectional_infill")
                ]
            )
        )
        epoch_record: dict[str, Any] = {
            "epoch": epoch,
            "elapsed_sec": round(time.time() - t0, 1),
            "train": train_avgs,
            "val": val_metrics,
            "selection_score": score,
        }
        with metrics_path.open("a") as f:
            f.write(json.dumps(epoch_record) + "\n")
        tracking.log_epoch(run, epoch, epoch_record)

        print(
            f"[FlowEpoch {epoch}/{end_epoch}] "
            f"fm={train_avgs['flow']:.4f} nce={train_avgs['infonce']:.3f} | "
            f"manga_val sample R@1(10) "
            f"blind={mv['blind_single']['sample_cloze_1in10']['recall_at_1']:.3f} "
            f"silent={mv['silent_page']['sample_cloze_1in10']['recall_at_1']:.3f} "
            f"causal={mv['causal_context']['sample_cloze_1in10']['recall_at_1']:.3f} "
            f"bidir={mv['bidirectional_infill']['sample_cloze_1in10']['recall_at_1']:.3f} | "
            f"cos={mv['bidirectional_infill']['sample_cosine']:.3f} "
            f"norm_r={mv['bidirectional_infill']['sample_norm_ratio']:.3f} "
            f"homo_rt={mv['bidirectional_infill']['homo_roundtrip_cos']:.3f} "
            f"(+{mv['bidirectional_infill']['homo_roundtrip_delta']:.3f})"
        )

        ckpt_payload = {
            "epoch": epoch,
            "flow_config": asdict(flow_cfg),
            "backbone_checkpoint": str(cfg.backbone_checkpoint),
            "model_state_dict": unwrap_state_dict(model),
            "selection_score": score,
        }
        torch.save(ckpt_payload, last_path)
        if score > best_score:
            best_score = score
            torch.save(ckpt_payload, best_path)

        if run_preview:
            generate_epoch_flow_preview(
                model=model,
                vision_model=vision_model,
                panel_patches=panel_patches,
                processed_dir=cfg.processed_dir,
                out_png=cfg.output_dir / "previews" / f"ep{epoch:02d}_qualitative.png",
                epoch=epoch,
                device=device,
                sonar_decoder_id=cfg.sonar_decoder_id,
                num_steps=max(cfg.eval_steps, 25),
                guidance_scale=cfg.eval_cfg,
            )

    if eval_proc is not None:
        ret_code = eval_proc.wait()
        if ret_code != 0:
            raise RuntimeError(f"Final background flow-epoch eval failed with code {ret_code}")

    tracking.finish(run)
    return best_path


def run_eval_flow_epoch(
    checkpoint_path: Path,
    output_dir: Path,
    processed_dir: Path,
    train_metrics: dict[str, float],
    elapsed_sec: float,
    patch_cache: Path | None = None,
    batch_size: int = 512,
    num_workers: int = 4,
    num_steps: int = 20,
    guidance_scale: float = 2.0,
    seed: int = 42,
    run_preview: bool = False,
    sonar_decoder_id: str = SONAR_DECODER_ID,
) -> float:
    """Run per-epoch 4-mode validation, update metrics.jsonl & best.pt, and optionally preview."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    epoch = int(payload["epoch"])
    flow_cfg = FlowPredictorConfig(**payload["flow_config"])
    model = FlowPageContextModel(flow_cfg).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    panel_patches: torch.Tensor | None = None
    vision_model: torch.nn.Module | None = None
    if patch_cache is not None:
        panel_patches = load_patch_cache_tensor(patch_cache, device=device)
    else:
        backbone_model = load_checkpoint_model(Path(payload["backbone_checkpoint"]), device)
        vision_model = backbone_model.vision_model
        vision_model.eval()

    panel_lookup = build_panel_other_sonar_lookup(
        processed_dir, sonar_scale=float(flow_cfg.sonar_scale)
    )
    val_metrics: dict[str, dict[str, Any]] = {}
    for sp in ("manga_val", "comix_val"):
        val_metrics[sp] = {}
        for mode in EVAL_CONTEXT_MODES:
            m, _, _, _ = evaluate_flow_mode(
                vision_model=vision_model,
                model=model,
                processed_dir=processed_dir,
                split=sp,
                mode=mode,
                device=device,
                panel_lookup=panel_lookup,
                panel_patches=panel_patches,
                batch_size=batch_size,
                num_workers=num_workers,
                num_steps=num_steps,
                guidance_scale=guidance_scale,
                seed=seed,
            )
            val_metrics[sp][mode] = m

    mv = val_metrics["manga_val"]
    score = float(
        np.mean(
            [
                mv[m]["sample_cloze_1in10"]["recall_at_1"]
                for m in ("silent_page", "causal_context", "bidirectional_infill")
            ]
        )
    )
    epoch_record: dict[str, Any] = {
        "epoch": epoch,
        "elapsed_sec": elapsed_sec,
        "train": train_metrics,
        "val": val_metrics,
        "selection_score": score,
    }
    metrics_path = output_dir / "metrics.jsonl"
    with metrics_path.open("a") as f:
        f.write(json.dumps(epoch_record) + "\n")
    tracking.log_epoch(tracking.current_run(), epoch, epoch_record)

    best_score_file = output_dir / "best_score.json"
    prev_best = -1.0
    if best_score_file.exists():
        prev_best = float(json.loads(best_score_file.read_text()).get("best_score", -1.0))

    if score > prev_best:
        payload["selection_score"] = score
        tmp_best = output_dir / "best.pt.tmp"
        torch.save(payload, tmp_best)
        os.replace(tmp_best, output_dir / "best.pt")
        best_score_file.write_text(json.dumps({"best_score": score, "epoch": epoch}) + "\n")

    print(
        f"[AsyncEval Ep {epoch}] "
        f"manga_val sample R@1(10) "
        f"blind={mv['blind_single']['sample_cloze_1in10']['recall_at_1']:.3f} "
        f"silent={mv['silent_page']['sample_cloze_1in10']['recall_at_1']:.3f} "
        f"causal={mv['causal_context']['sample_cloze_1in10']['recall_at_1']:.3f} "
        f"bidir={mv['bidirectional_infill']['sample_cloze_1in10']['recall_at_1']:.3f} | "
        f"cos={mv['bidirectional_infill']['sample_cosine']:.3f} "
        f"norm_r={mv['bidirectional_infill']['sample_norm_ratio']:.3f} "
        f"homo_rt={mv['bidirectional_infill']['homo_roundtrip_cos']:.3f} "
        f"({mv['bidirectional_infill']['homo_roundtrip_delta']:+.3f})"
    )

    if run_preview:
        generate_epoch_flow_preview(
            model=model,
            vision_model=vision_model,
            panel_patches=panel_patches,
            processed_dir=processed_dir,
            out_png=output_dir / "previews" / f"ep{epoch:02d}_qualitative.png",
            epoch=epoch,
            device=device,
            sonar_decoder_id=sonar_decoder_id,
            num_steps=max(num_steps, 25),
            guidance_scale=guidance_scale,
        )

    if checkpoint_path.parent.name == "async_eval_ckpts" and checkpoint_path.exists():
        checkpoint_path.unlink()

    return score


def render_flow_qualitative_grid(
    processed_dir: Path,
    records: list[dict[str, Any]],
    panel_by_uid: dict[str, dict[str, Any]],
    out_path: Path,
    pad_frac: float = 0.08,
) -> None:
    panel_size = 240
    pad = 14
    text_w = 780
    row_h = panel_size + 28
    canvas_w = pad * 3 + panel_size + text_w
    canvas_h = 44 + len(records) * row_h

    canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 26, 31))
    draw = ImageDraw.Draw(canvas)
    h_font = load_bubble_font(14)
    b_font = load_bubble_font(12)

    draw.text((pad, 12), "Masked Target Panel", fill=(240, 242, 245), font=h_font)
    draw.text(
        (pad * 2 + panel_size, 12),
        "v5 Flow-Matching Native SONAR Decodes (Multi-Seed & Context Modes, No Text Pictured)",
        fill=(240, 242, 245),
        font=h_font,
    )

    for idx, rec in enumerate(records):
        panel = panel_by_uid[rec["panel_uid"]]
        raw = Image.open(processed_dir / panel["image_path"]).convert("RGB")
        masked = mask_panel_boxes(raw, panel["all_text_boxes"], pad_frac=pad_frac)
        resized = masked.resize((panel_size, panel_size), Image.Resampling.LANCZOS)
        rdraw = ImageDraw.Draw(resized)
        bx1, by1, bx2, by2 = rec["bbox_norm"]
        rdraw.rectangle(
            (
                int(bx1 * panel_size),
                int(by1 * panel_size),
                int(bx2 * panel_size),
                int(by2 * panel_size),
            ),
            outline=(239, 68, 68),
            width=3,
        )
        y = 44 + idx * row_h
        canvas.paste(resized, (pad, y))

        lines = [
            f"[{rec['split']}] {rec['bubble_uid']}",
            f"Blind [s1]  : {rec['blind_single_s1']!r}",
            f"Blind [s2]  : {rec['blind_single_s2']!r}",
            f"Silent Page : {rec['silent_page_s1']!r}",
            f"Causal Ctx  : {rec['causal_context_s1']!r}",
            f"Bidir [s1]  : {rec['bidirectional_infill_s1']!r}",
            f"Bidir [s2]  : {rec['bidirectional_infill_s2']!r}",
            f"Ground Truth: {rec['ocr_text']!r}",
        ]
        wrapped_lines: list[str] = []
        for line in lines:
            wrapped_lines.extend(textwrap.wrap(line, width=96) or [""])
        draw.multiline_text(
            (pad * 2 + panel_size, y + 2),
            "\n".join(wrapped_lines[:16]),
            fill=(230, 233, 240),
            font=b_font,
            spacing=3,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def run_eval_flow(
    checkpoint_path: Path,
    processed_dir: Path,
    output_dir: Path,
    splits: tuple[str, ...] = EVAL_SPLITS,
    sonar_decoder_id: str = SONAR_DECODER_ID,
    patch_cache: Path | None = None,
    batch_size: int = 128,
    num_workers: int = 8,
    num_steps: int = 25,
    guidance_scale: float = 2.0,
    seed: int = 42,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    flow_cfg = FlowPredictorConfig(**payload["flow_config"])
    model = FlowPageContextModel(flow_cfg).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    resolved_cache = patch_cache
    if resolved_cache is None:
        candidate = (
            processed_dir / "page_context" / f"panel_patches_p{flow_cfg.patch_pool}.safetensors"
        )
        if candidate.exists():
            resolved_cache = candidate

    panel_patches: torch.Tensor | None = None
    vision_model: torch.nn.Module | None = None
    if resolved_cache is not None:
        panel_patches = load_patch_cache_tensor(resolved_cache, device=device)
        print(f"Using cached panel patches for eval: {resolved_cache}")
    else:
        backbone_model = load_checkpoint_model(Path(payload["backbone_checkpoint"]), device)
        vision_model = backbone_model.vision_model
        vision_model.eval()

    panel_lookup = build_panel_other_sonar_lookup(
        processed_dir, sonar_scale=float(flow_cfg.sonar_scale)
    )
    splits_metrics: dict[str, dict[str, Any]] = {}
    all_metrics: dict[str, Any] = {
        "checkpoint": str(checkpoint_path),
        "backbone_checkpoint": str(payload["backbone_checkpoint"]),
        "flow_config": asdict(flow_cfg),
        "num_steps": num_steps,
        "guidance_scale": guidance_scale,
        "splits": splits_metrics,
    }
    s1_by_key: dict[tuple[str, str], torch.Tensor] = {}
    s2_by_key: dict[tuple[str, str], torch.Tensor] = {}
    pos_by_key: dict[tuple[str, str], dict[int, int]] = {}

    for split in splits:
        splits_metrics[split] = {}
        for mode in EVAL_CONTEXT_MODES:
            m, s1, s2, b_ids = evaluate_flow_mode(
                vision_model=vision_model,
                model=model,
                processed_dir=processed_dir,
                split=split,
                mode=mode,
                device=device,
                panel_lookup=panel_lookup,
                panel_patches=panel_patches,
                batch_size=batch_size,
                num_workers=num_workers,
                num_steps=num_steps,
                guidance_scale=guidance_scale,
                seed=seed,
            )
            splits_metrics[split][mode] = m
            s1_by_key[(split, mode)] = s1
            s2_by_key[(split, mode)] = s2
            pos_by_key[(split, mode)] = {b_id: i for i, b_id in enumerate(b_ids)}
            print(
                f"[{split:10s} | {mode:20s}] "
                f"cos={m['sample_cosine']:.3f} norm_r={m['sample_norm_ratio']:.3f} "
                f"div={m['sample_diversity']:.3f} "
                f"R@1(10)={m['sample_cloze_1in10']['recall_at_1']:.3f} "
                f"L2@1(10)={m['sample_cloze_1in10_l2']['recall_at_1']:.3f} "
                f"retR@1={m['retrieval_cloze_1in10']['recall_at_1']:.3f} "
                f"homoRT={m['homo_roundtrip_cos']:.3f}(+{m['homo_roundtrip_delta']:.3f})"
            )

    (output_dir / "eval_flow_metrics.json").write_text(json.dumps(all_metrics, indent=2) + "\n")

    qual_path = processed_dir / "eval" / "qualitative_test.json"
    qual_spec = json.loads(qual_path.read_text())
    qual_items: list[tuple[str, int]] = []
    for sp in ("manga_test", "comix_test"):
        if sp in all_metrics["splits"]:
            for b_id in qual_spec[sp][:4]:
                qual_items.append((sp, int(b_id)))

    if qual_items:
        if vision_model is not None:
            vision_model.to("cpu")
        model.to("cpu")
        panel_patches = None
        if device.type == "cuda":
            torch.cuda.empty_cache()

        panel_rows = pq.read_table(processed_dir / "panels.parquet").to_pylist()
        bubble_rows = pq.read_table(processed_dir / "bubbles.parquet").to_pylist()
        panel_by_uid = {str(r["panel_uid"]): r for r in panel_rows}

        decode_slots: list[tuple[str, str]] = [
            ("blind_single", "s1"),
            ("blind_single", "s2"),
            ("silent_page", "s1"),
            ("causal_context", "s1"),
            ("bidirectional_infill", "s1"),
            ("bidirectional_infill", "s2"),
        ]
        stacked: list[torch.Tensor] = []
        for mode, seed_tag in decode_slots:
            bank = s1_by_key if seed_tag == "s1" else s2_by_key
            for sp, b_id in qual_items:
                pos = pos_by_key[(sp, mode)][b_id]
                stacked.append(bank[(sp, mode)][pos])

        # Decode directly in native SONAR space (no ad-hoc norm rescaling).
        decoded_all = decode_sonar_vectors(torch.stack(stacked, dim=0), sonar_decoder_id, device)

        n_q = len(qual_items)
        qual_records: list[dict[str, Any]] = []
        for idx, (sp, b_id) in enumerate(qual_items):
            row = bubble_rows[b_id]
            rec: dict[str, Any] = {
                "split": sp,
                "bubble_idx": b_id,
                "bubble_uid": row["bubble_uid"],
                "panel_uid": row["panel_uid"],
                "bbox_norm": row["bbox_norm"],
                "ocr_text": row["ocr_text"],
            }
            for slot_idx, (mode, seed_tag) in enumerate(decode_slots):
                rec[f"{mode}_{seed_tag}"] = decoded_all[slot_idx * n_q + idx]
            qual_records.append(rec)

        (output_dir / "eval_flow_qualitative.json").write_text(
            json.dumps(qual_records, indent=2) + "\n"
        )
        grid_path = output_dir / "eval_flow_qualitative.png"
        render_flow_qualitative_grid(processed_dir, qual_records, panel_by_uid, grid_path)
        print(f"Saved flow qualitative grid -> {grid_path}")

    return all_metrics
