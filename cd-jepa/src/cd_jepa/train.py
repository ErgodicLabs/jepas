import json
import math
import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from cd_jepa import tracking
from cd_jepa.dataset import ComicDialogueDataset
from cd_jepa.evaluate import evaluate_split
from cd_jepa.losses import (
    effective_rank,
    homomorphic_loss,
    infonce_loss_with_diagnostics,
    relational_visual_anchor_loss,
    sigreg_loss,
)
from cd_jepa.model import DEFAULT_VISION_BACKBONE, CDJepaConfig, CDJepaModel


@dataclass(frozen=True)
class TrainConfig:
    processed_dir: Path
    output_dir: Path
    vision_model_id: str = DEFAULT_VISION_BACKBONE
    epochs: int = 6
    warmup_epochs: int = 1
    batch_size: int = 32
    num_workers: int = 4
    lr_head: float = 3e-4
    lr_backbone: float = 1e-5
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    w_homo: float = 1.0
    w_sigreg: float = 0.5
    w_vis: float = 2.0
    w_pred: float = 1.0
    pred_reg: str = "none"
    w_pred_reg: float = 0.2
    duplicate_aware_infonce: bool = True
    visual_dim: int = 0
    dual_pool: bool = False
    w_ortho_zero: float = 1.0
    w_vis_inv: float = 1.0
    vis_inv_mode: str = "cosine"
    compile_model: bool = False
    seed: int = 42
    log_every: int = 50
    init_from: Path | None = None


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_optimizer(model: CDJepaModel, cfg: TrainConfig) -> torch.optim.AdamW:
    backbone_params = list(model.vision_model.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    pool_params: list[torch.nn.Parameter] = []
    if model.sonar_pool is not None:
        pool_params.extend(model.sonar_pool.parameters())
    if model.visual_pool is not None:
        pool_params.extend(model.visual_pool.parameters())
    pool_ids = {id(p) for p in pool_params}
    head_params = [
        p for p in model.parameters() if id(p) not in backbone_ids and id(p) not in pool_ids
    ]
    use_fused = any(p.is_cuda for p in model.parameters())
    param_groups: list[dict[str, Any]] = [
        {"params": head_params, "lr": cfg.lr_head},
        {"params": backbone_params, "lr": cfg.lr_backbone},
    ]
    if pool_params:
        # Fine-tune cloned pretrained attention poolers at a gentler LR than random heads.
        param_groups.append({"params": pool_params, "lr": min(cfg.lr_head, 5e-5)})
    return torch.optim.AdamW(
        param_groups,
        weight_decay=cfg.weight_decay,
        fused=use_fused,
    )


def cosine_lr_multiplier(step: int, total_steps: int, min_ratio: float = 0.05) -> float:
    if total_steps <= 1:
        return 1.0
    progress = min(1.0, max(0.0, step / float(total_steps)))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))


def compute_batch_losses(
    model: CDJepaModel,
    batch: dict[str, torch.Tensor],
    cfg: TrainConfig,
    device: torch.device,
    encode_fn: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None = None,
    pred_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    img_u = batch["img_unmasked"].to(device, non_blocking=True)
    img_s = batch["img_single_masked"].to(device, non_blocking=True)
    img_a = batch["img_all_masked"].to(device, non_blocking=True)
    box = batch["box_norm"].to(device, non_blocking=True)
    target_std = model.from_sonar_space(batch["target_sonar"].to(device, non_blocking=True))
    panel_sum_std = model.from_sonar_space(batch["panel_sonar_sum"].to(device, non_blocking=True))
    siglip_ref = batch["siglip_ref"].to(device, non_blocking=True)
    num_bubbles = batch["num_bubbles"].to(device, non_blocking=True)

    run_encode = encode_fn if encode_fn is not None else model.encode_panel
    run_pred = pred_fn if pred_fn is not None else model.predict_dialogue
    bsz = img_u.shape[0]
    use_amp = device.type == "cuda"
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
        # Fuse all 3 image views into one static-shape vision forward for higher GPU occupancy.
        stacked_imgs = torch.cat([img_u, img_a, img_s], dim=0)
        stacked_embs, stacked_patches = run_encode(stacked_imgs)
        e_u = stacked_embs[:bsz]
        e_a = stacked_embs[bsz : 2 * bsz]
        e_s_raw = stacked_embs[2 * bsz :]
        patches_a = stacked_patches[bsz : 2 * bsz]
        e_s = torch.where((num_bubbles > 1).unsqueeze(-1), e_s_raw, e_a)

        pred_std = run_pred(patches_a, box)

    v_u, t_u = model.split_panel_emb(e_u)
    v_s, t_s = model.split_panel_emb(e_s)
    v_a, t_a = model.split_panel_emb(e_a)

    loss_homo_single = homomorphic_loss(t_s, target_std, t_u)
    loss_homo_all = homomorphic_loss(t_a, panel_sum_std, t_u)
    loss_homo = 0.5 * (loss_homo_single + loss_homo_all)

    loss_sigreg = sigreg_loss(v_a)
    loss_vis = relational_visual_anchor_loss(v_a, siglip_ref)
    loss_pred = F.mse_loss(pred_std.float(), target_std.float())

    if model.is_direct_sum():
        if cfg.vis_inv_mode == "cosine":
            # Scale-free cosine invariance prevents v norms from collapsing under unnormalized MSE.
            loss_vis_inv = 0.5 * (
                (1.0 - F.cosine_similarity(v_s.float(), v_u.float(), dim=-1)).mean()
                + (1.0 - F.cosine_similarity(v_a.float(), v_u.float(), dim=-1)).mean()
            )
        elif cfg.vis_inv_mode == "mse":
            loss_vis_inv = 0.5 * (
                F.mse_loss(v_s.float(), v_u.float()) + F.mse_loss(v_a.float(), v_u.float())
            )
        else:
            raise ValueError(f"Unsupported vis_inv_mode: {cfg.vis_inv_mode}")
        loss_ortho_zero = F.mse_loss(t_a.float(), torch.zeros_like(t_a, dtype=torch.float32))
    else:
        loss_vis_inv = torch.zeros((), device=device)
        loss_ortho_zero = torch.zeros((), device=device)

    infonce_diag = {
        "infonce_pos_cos": 0.0,
        "infonce_hard_neg_cos": 0.0,
        "infonce_masked_negs": 0.0,
    }
    if cfg.pred_reg == "none":
        loss_pred_reg = torch.zeros((), device=device)
    elif cfg.pred_reg == "sigreg":
        loss_pred_reg = sigreg_loss(pred_std)
    elif cfg.pred_reg == "infonce":
        text_gids = (
            batch["text_group_id"].to(device, non_blocking=True)
            if cfg.duplicate_aware_infonce and "text_group_id" in batch
            else None
        )
        loss_pred_reg, infonce_diag = infonce_loss_with_diagnostics(
            pred_std,
            target_std,
            text_group_ids=text_gids,
        )
    else:
        raise ValueError(f"Unsupported pred_reg: {cfg.pred_reg}")

    total = (
        cfg.w_homo * loss_homo
        + cfg.w_sigreg * loss_sigreg
        + cfg.w_vis * loss_vis
        + cfg.w_pred * loss_pred
        + cfg.w_pred_reg * loss_pred_reg
        + cfg.w_vis_inv * loss_vis_inv
        + cfg.w_ortho_zero * loss_ortho_zero
    )

    stats = {
        "total": float(total.item()),
        "homo_single": float(loss_homo_single.item()),
        "homo_all": float(loss_homo_all.item()),
        "sigreg": float(loss_sigreg.item()),
        "vis_anchor": float(loss_vis.item()),
        "pred": float(loss_pred.item()),
        "pred_reg": float(loss_pred_reg.item()),
        "vis_inv": float(loss_vis_inv.item()),
        "ortho_zero": float(loss_ortho_zero.item()),
        "t_masked_norm": float(t_a.detach().float().norm(dim=-1).mean().item()),
        "e_masked_std": float(v_a.detach().float().std(dim=0).mean().item()),
        "e_masked_rank": effective_rank(v_a),
        **infonce_diag,
    }
    return total, stats


def save_checkpoint(
    path: Path,
    model: CDJepaModel,
    epoch: int,
    val_metrics: dict[str, Any],
    train_cfg: TrainConfig,
) -> None:
    payload = {
        "epoch": epoch,
        "model_config": asdict(model.config),
        "train_config": {
            k: str(v) if isinstance(v, Path) else v for k, v in asdict(train_cfg).items()
        },
        "val_metrics": val_metrics,
        "model_state_dict": model.state_dict(),
    }
    torch.save(payload, path)


def run_train(cfg: TrainConfig) -> Path:
    seed_everything(cfg.seed)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    train_dataset = ComicDialogueDataset(processed_dir=cfg.processed_dir, split="manga_train")
    train_sonar = train_dataset.sonar_embs[train_dataset.split_bubble_indices]
    sonar_scale = float(train_sonar.std(dim=0).mean().item())

    model_cfg = CDJepaConfig(
        vision_model_id=cfg.vision_model_id,
        sonar_dim=int(train_sonar.shape[1]),
        visual_dim=cfg.visual_dim,
        dual_pool=cfg.dual_pool,
        sonar_scale=sonar_scale,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    model = CDJepaModel(config=model_cfg).to(device)
    if cfg.init_from is not None:
        init_payload = torch.load(cfg.init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(init_payload["model_state_dict"])
        print(f"Initialized model weights from {cfg.init_from}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(cfg.num_workers > 0),
        prefetch_factor=4 if cfg.num_workers > 0 else None,
    )
    optimizer = build_optimizer(model, cfg)
    encode_fn: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]] = model.encode_panel
    pred_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = model.predict_dialogue
    if cfg.compile_model and device.type == "cuda":
        encode_fn = torch.compile(model.encode_panel)
        pred_fn = torch.compile(model.predict_dialogue)
        print("Enabled torch.compile on encode_panel and predict_dialogue + fused AdamW")
    total_steps = cfg.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: cosine_lr_multiplier(step, total_steps),
    )

    config_record = {
        "model_config": asdict(model_cfg),
        "train_config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
        "train_bubbles": len(train_dataset),
        "steps_per_epoch": len(train_loader),
    }
    (cfg.output_dir / "config.json").write_text(json.dumps(config_record, indent=2) + "\n")
    run = tracking.start_run(cfg)

    metrics_log_path = cfg.output_dir / "metrics.jsonl"
    step_log_path = cfg.output_dir / "step_losses.jsonl"
    best_score = -1.0
    best_path = cfg.output_dir / "best.pt"
    global_step = 0

    for epoch in range(1, cfg.epochs + 1):
        backbone_trainable = epoch > cfg.warmup_epochs
        model.set_backbone_trainable(backbone_trainable)
        model.train()

        epoch_t0 = time.time()
        running: dict[str, float] = {}
        window_running: dict[str, float] = {}
        window_batches = 0
        max_step_pred_reg = -1.0
        max_step_grad_norm = 0.0
        max_step_pos_cos = 0.0
        max_step_hard_neg_cos = 0.0
        max_step_bubble_ids: list[int] = []
        num_batches = 0

        bb_state = "on" if backbone_trainable else "frozen"
        pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch}/{cfg.epochs} (backbone={bb_state})",
        )
        for batch in pbar:
            optimizer.zero_grad(set_to_none=True)
            loss, stats = compute_batch_losses(
                model, batch, cfg, device, encode_fn=encode_fn, pred_fn=pred_fn
            )
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip))
            stats["grad_norm"] = grad_norm
            optimizer.step()
            scheduler.step()
            global_step += 1
            num_batches += 1
            window_batches += 1

            for k, v in stats.items():
                running[k] = running.get(k, 0.0) + v
                window_running[k] = window_running.get(k, 0.0) + v

            if stats["pred_reg"] >= max_step_pred_reg:
                max_step_pred_reg = stats["pred_reg"]
                max_step_grad_norm = grad_norm
                max_step_pos_cos = stats["infonce_pos_cos"]
                max_step_hard_neg_cos = stats["infonce_hard_neg_cos"]
                max_step_bubble_ids = [int(x) for x in batch["bubble_idx"].tolist()]

            if global_step % cfg.log_every == 0:
                win_avg = {k: v / max(1, window_batches) for k, v in window_running.items()}
                pbar.set_postfix(
                    tot=f"{win_avg['total']:.2f}",
                    hs=f"{win_avg['homo_single']:.2f}",
                    pred=f"{win_avg['pred']:.2f}",
                    preg=f"{win_avg['pred_reg']:.2f}",
                    gn=f"{win_avg['grad_norm']:.2f}",
                )
                step_record = {
                    "epoch": epoch,
                    "global_step": global_step,
                    "window_steps": window_batches,
                    "lr_head": float(optimizer.param_groups[0]["lr"]),
                    "lr_backbone": float(optimizer.param_groups[1]["lr"]),
                    **win_avg,
                    "last_step_pred_reg": stats["pred_reg"],
                    "last_step_grad_norm": grad_norm,
                    "max_step_pred_reg": max_step_pred_reg,
                    "max_step_grad_norm": max_step_grad_norm,
                    "max_step_pos_cos": max_step_pos_cos,
                    "max_step_hard_neg_cos": max_step_hard_neg_cos,
                    "max_step_bubble_ids": max_step_bubble_ids,
                }
                with step_log_path.open("a") as sfh:
                    sfh.write(json.dumps(step_record) + "\n")
                tracking.log_step(run, global_step, step_record)
                window_running = {}
                window_batches = 0
                max_step_pred_reg = -1.0
                max_step_grad_norm = 0.0
                max_step_pos_cos = 0.0
                max_step_hard_neg_cos = 0.0
                max_step_bubble_ids = []

        train_avg = {k: v / max(1, num_batches) for k, v in running.items()}
        val_manga, _, _ = evaluate_split(
            model=model,
            processed_dir=cfg.processed_dir,
            split="manga_val",
            device=device,
            batch_size=cfg.batch_size * 2,
            num_workers=cfg.num_workers,
        )
        val_comix, _, _ = evaluate_split(
            model=model,
            processed_dir=cfg.processed_dir,
            split="comix_val",
            device=device,
            batch_size=cfg.batch_size * 2,
            num_workers=cfg.num_workers,
        )

        elapsed = time.time() - epoch_t0
        m_homo_r1 = val_manga["homomorphic_single"]["cloze_1in10"]["recall_at_1"]
        m_pred_r1 = val_manga["visual_pred"]["cloze_1in10"]["recall_at_1"]
        c_homo_r1 = val_comix["homomorphic_single"]["cloze_1in10"]["recall_at_1"]
        c_pred_r1 = val_comix["visual_pred"]["cloze_1in10"]["recall_at_1"]
        selection_score = 0.5 * (m_homo_r1 + m_pred_r1)

        epoch_record = {
            "epoch": epoch,
            "elapsed_sec": round(elapsed, 1),
            "backbone_trainable": backbone_trainable,
            "train": train_avg,
            "manga_val": val_manga,
            "comix_val": val_comix,
            "selection_score": selection_score,
        }
        with metrics_log_path.open("a") as fh:
            fh.write(json.dumps(epoch_record) + "\n")
        tracking.log_epoch(run, epoch, epoch_record)

        m_h_cos = val_manga["homomorphic_single"]["cosine"]
        m_p_cos = val_manga["visual_pred"]["cosine"]
        print(
            f"Epoch {epoch}/{cfg.epochs} ({elapsed:.0f}s) | "
            f"train tot={train_avg['total']:.3f} hs={train_avg['homo_single']:.3f} "
            f"pred={train_avg['pred']:.3f} sig={train_avg['sigreg']:.3f} | "
            f"manga_val HOMO R@1={m_homo_r1:.3f} (cos={m_h_cos:.3f}) "
            f"PRED R@1={m_pred_r1:.3f} (cos={m_p_cos:.3f}) "
            f"rank={val_manga['collapse']['e_masked_eff_rank']:.1f} | "
            f"comix_val HOMO R@1={c_homo_r1:.3f} PRED R@1={c_pred_r1:.3f}"
        )

        save_checkpoint(cfg.output_dir / "last.pt", model, epoch, epoch_record, cfg)
        if selection_score > best_score:
            best_score = selection_score
            save_checkpoint(best_path, model, epoch, epoch_record, cfg)

    tracking.finish(run)
    return best_path
