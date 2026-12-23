import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from cd_jepa.dataset import ComicDialogueDataset
from cd_jepa.evaluate import evaluate_split
from cd_jepa.losses import (
    effective_rank,
    homomorphic_loss,
    inbatch_infonce_loss,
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
    head_params = [p for p in model.parameters() if id(p) not in backbone_ids]
    return torch.optim.AdamW(
        [
            {"params": head_params, "lr": cfg.lr_head},
            {"params": backbone_params, "lr": cfg.lr_backbone},
        ],
        weight_decay=cfg.weight_decay,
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
) -> tuple[torch.Tensor, dict[str, float]]:
    img_u = batch["img_unmasked"].to(device, non_blocking=True)
    img_s = batch["img_single_masked"].to(device, non_blocking=True)
    img_a = batch["img_all_masked"].to(device, non_blocking=True)
    box = batch["box_norm"].to(device, non_blocking=True)
    target_std = model.from_sonar_space(batch["target_sonar"].to(device, non_blocking=True))
    panel_sum_std = model.from_sonar_space(batch["panel_sonar_sum"].to(device, non_blocking=True))
    siglip_ref = batch["siglip_ref"].to(device, non_blocking=True)
    num_bubbles = batch["num_bubbles"].to(device, non_blocking=True)

    use_amp = device.type == "cuda"
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
        e_u, _ = model.encode_panel(img_u)
        e_a, patches_a = model.encode_panel(img_a)

        # Avoid duplicate vision forward passes when single-bubble and all-bubble masks match.
        multi_mask = num_bubbles > 1
        if bool(multi_mask.any().item()):
            e_s_multi, _ = model.encode_panel(img_s[multi_mask])
            e_s = e_a.clone()
            e_s[multi_mask] = e_s_multi
        else:
            e_s = e_a

        pred_std = model.predict_dialogue(patches_a, box)

    loss_homo_single = homomorphic_loss(e_s, target_std, e_u)
    loss_homo_all = homomorphic_loss(e_a, panel_sum_std, e_u)
    loss_homo = 0.5 * (loss_homo_single + loss_homo_all)

    loss_sigreg = sigreg_loss(e_a)
    loss_vis = relational_visual_anchor_loss(e_a, siglip_ref)
    loss_pred = F.mse_loss(pred_std.float(), target_std.float())

    if cfg.pred_reg == "none":
        loss_pred_reg = torch.zeros((), device=device)
    elif cfg.pred_reg == "sigreg":
        loss_pred_reg = sigreg_loss(pred_std)
    elif cfg.pred_reg == "infonce":
        loss_pred_reg = inbatch_infonce_loss(pred_std, target_std)
    else:
        raise ValueError(f"Unsupported pred_reg: {cfg.pred_reg}")

    total = (
        cfg.w_homo * loss_homo
        + cfg.w_sigreg * loss_sigreg
        + cfg.w_vis * loss_vis
        + cfg.w_pred * loss_pred
        + cfg.w_pred_reg * loss_pred_reg
    )

    stats = {
        "total": float(total.item()),
        "homo_single": float(loss_homo_single.item()),
        "homo_all": float(loss_homo_all.item()),
        "sigreg": float(loss_sigreg.item()),
        "vis_anchor": float(loss_vis.item()),
        "pred": float(loss_pred.item()),
        "pred_reg": float(loss_pred_reg.item()),
        "e_masked_std": float(e_a.detach().float().std(dim=0).mean().item()),
        "e_masked_rank": effective_rank(e_a),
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
        sonar_scale=sonar_scale,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
    )
    optimizer = build_optimizer(model, cfg)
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
        num_batches = 0

        bb_state = "on" if backbone_trainable else "frozen"
        pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch}/{cfg.epochs} (backbone={bb_state})",
        )
        for batch in pbar:
            optimizer.zero_grad(set_to_none=True)
            loss, stats = compute_batch_losses(model, batch, cfg, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            scheduler.step()
            global_step += 1
            num_batches += 1

            for k, v in stats.items():
                running[k] = running.get(k, 0.0) + v

            if global_step % cfg.log_every == 0:
                pbar.set_postfix(
                    tot=f"{stats['total']:.2f}",
                    hs=f"{stats['homo_single']:.2f}",
                    pred=f"{stats['pred']:.2f}",
                    sig=f"{stats['sigreg']:.2f}",
                    rank=f"{stats['e_masked_rank']:.0f}",
                )
                step_record = {
                    "epoch": epoch,
                    "global_step": global_step,
                    "lr_head": float(optimizer.param_groups[0]["lr"]),
                    "lr_backbone": float(optimizer.param_groups[1]["lr"]),
                    **stats,
                }
                with step_log_path.open("a") as sfh:
                    sfh.write(json.dumps(step_record) + "\n")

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

    return best_path
