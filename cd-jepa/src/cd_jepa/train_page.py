import json
import textwrap
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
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
    rescale_embeddings_to_norm,
)
from cd_jepa.evaluate import load_checkpoint_model
from cd_jepa.infer import load_bubble_font
from cd_jepa.masking import mask_panel_boxes
from cd_jepa.page_context import (
    EVAL_CONTEXT_MODES,
    PageContextDialogueDataset,
    pool_patch_tokens,
)
from cd_jepa.page_model import (
    DuplicateAwareInfoNCEQueue,
    PageContextPredictor,
    PagePredictorConfig,
)
from cd_jepa.train import cosine_lr_multiplier, seed_everything


@dataclass(frozen=True)
class PageTrainConfig:
    processed_dir: Path
    backbone_checkpoint: Path
    output_dir: Path
    context_subdir: str = "page_context"
    patch_cache: Path | None = None
    patch_pool: int = 1
    compile_model: bool = False
    epochs: int = 8
    batch_size: int = 128
    num_workers: int = 8
    lr: float = 3e-4
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    w_mse: float = 0.5
    w_infonce: float = 0.5
    queue_size: int = 4096
    temperature: float = 0.07
    predictor_layers: int = 6
    predictor_heads: int = 8
    predictor_dim: int = 512
    dropout: float = 0.1
    seed: int = 42
    log_every: int = 50


def evaluate_page_mode(
    vision_model: torch.nn.Module | None,
    predictor: PageContextPredictor,
    processed_dir: Path,
    split: str,
    mode: str,
    device: torch.device,
    batch_size: int = 128,
    num_workers: int = 8,
    context_subdir: str = "page_context",
    panel_patches: torch.Tensor | None = None,
    patch_pool: int = 1,
) -> tuple[dict[str, Any], torch.Tensor, list[int]]:
    use_cache = panel_patches is not None
    dataset = PageContextDialogueDataset(
        processed_dir=processed_dir,
        split=split,
        mode=mode,
        sonar_scale=predictor.config.sonar_scale,
        skip_image=use_cache,
        context_subdir=context_subdir,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=min(num_workers, 4) if use_cache else num_workers,
        pin_memory=(device.type == "cuda"),
    )
    cloze_rows = pq.read_table(processed_dir / "eval" / f"cloze_{split}.parquet").to_pylist()
    cloze_by_bubble = {int(r["bubble_idx"]): r for r in cloze_rows}

    pred_list: list[torch.Tensor] = []
    target_list: list[torch.Tensor] = []
    bubble_ids: list[int] = []

    if vision_model is not None:
        vision_model.eval()
    predictor.eval()
    use_amp = device.type == "cuda"
    with torch.inference_mode():
        for batch in tqdm(loader, desc=f"Eval {split} [{mode}]", leave=False):
            box = batch["box_norm"].to(device, non_blocking=True)
            ctx_embs = batch["ctx_panel_embs"].to(device, non_blocking=True)
            ctx_pos = batch["ctx_panel_rel_pos"].to(device, non_blocking=True)
            ctx_state = batch["ctx_panel_state"].to(device, non_blocking=True)
            ctx_valid = batch["ctx_panel_valid"].to(device, non_blocking=True)
            sib_embs = batch["sib_sonar_embs"].to(device, non_blocking=True)
            sib_boxes = batch["sib_boxes"].to(device, non_blocking=True)
            sib_ord = batch["sib_rel_order"].to(device, non_blocking=True)
            sib_valid = batch["sib_valid"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                if panel_patches is not None:
                    patches = panel_patches[batch["panel_idx"].to(device, non_blocking=True)]
                else:
                    if vision_model is None:
                        raise ValueError("vision_model is required when panel_patches is None")
                    img_a = batch["img_all_masked"].to(device, non_blocking=True)
                    raw_p = vision_model(pixel_values=img_a).last_hidden_state
                    patches = pool_patch_tokens(raw_p, patch_pool=patch_pool)
                pred_std = predictor(
                    patch_tokens=patches,
                    box_norm=box,
                    ctx_panel_embs=ctx_embs,
                    ctx_panel_rel_pos=ctx_pos,
                    ctx_panel_state=ctx_state,
                    ctx_panel_valid=ctx_valid,
                    sib_sonar_embs=sib_embs,
                    sib_boxes=sib_boxes,
                    sib_rel_order=sib_ord,
                    sib_valid=sib_valid,
                )
            pred_sonar = predictor.to_sonar_space(pred_std.float()).cpu()
            pred_list.append(pred_sonar)
            target_list.append(batch["target_sonar"].float())
            bubble_ids.extend(int(x) for x in batch["bubble_idx"].tolist())

    preds_all = torch.cat(pred_list, dim=0)
    targets = torch.cat(target_list, dim=0)
    sonar_bank = load_file(str(processed_dir / "sonar_embeddings.safetensors"))["embeddings"]
    dist_10 = [cloze_by_bubble[b_id]["distractors_10"] for b_id in bubble_ids]
    dist_50 = [cloze_by_bubble[b_id]["distractors_50"] for b_id in bubble_ids]

    pred_cos = float(F.cosine_similarity(preds_all, targets, dim=-1).mean().item())
    pred_rel_l2 = float(
        ((preds_all - targets).norm(dim=-1) / targets.norm(dim=-1).clamp(min=1e-8)).mean().item()
    )
    metrics: dict[str, Any] = {
        "split": split,
        "mode": mode,
        "num_bubbles": len(bubble_ids),
        "cosine": pred_cos,
        "rel_l2": pred_rel_l2,
        "cloze_1in10": evaluate_cloze_retrieval(
            preds_all, sonar_bank, bubble_ids, dist_10, metric="cosine"
        ),
        "cloze_1in50": evaluate_cloze_retrieval(
            preds_all, sonar_bank, bubble_ids, dist_50, metric="cosine"
        ),
        "cloze_1in10_l2": evaluate_cloze_retrieval(
            preds_all, sonar_bank, bubble_ids, dist_10, metric="l2"
        ),
        "cloze_1in50_l2": evaluate_cloze_retrieval(
            preds_all, sonar_bank, bubble_ids, dist_50, metric="l2"
        ),
    }
    return metrics, preds_all, bubble_ids


def save_page_checkpoint(
    path: Path,
    predictor: PageContextPredictor,
    epoch: int,
    val_metrics: dict[str, Any],
    cfg: PageTrainConfig,
) -> None:
    payload = {
        "epoch": epoch,
        "backbone_checkpoint": str(cfg.backbone_checkpoint),
        "predictor_config": asdict(predictor.config),
        "train_config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
        "val_metrics": val_metrics,
        "predictor_state_dict": predictor.state_dict(),
    }
    torch.save(payload, path)


def run_train_page(cfg: PageTrainConfig) -> Path:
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
        panel_patches = load_file(str(cfg.patch_cache))["patches"].to(device=device)
        vision_dim = int(panel_patches.shape[-1])
        print(
            f"Loaded GPU-resident patch cache from {cfg.patch_cache} "
            f"(shape={tuple(panel_patches.shape)}, dtype={panel_patches.dtype})"
        )
    else:
        backbone_model = load_checkpoint_model(cfg.backbone_checkpoint, device)
        vision_model = backbone_model.vision_model
        for p in vision_model.parameters():
            p.requires_grad = False
        vision_model.eval()
        sonar_scale = float(backbone_model.config.sonar_scale)
        vision_dim = int(backbone_model.vision_dim)
        sonar_dim = int(backbone_model.config.sonar_dim)

    use_cache = panel_patches is not None
    train_dataset = PageContextDialogueDataset(
        processed_dir=cfg.processed_dir,
        split="manga_train",
        mode="train_mixed",
        sonar_scale=sonar_scale,
        seed=cfg.seed,
        skip_image=use_cache,
        context_subdir=cfg.context_subdir,
    )
    panel_emb_dim = int(train_dataset.panel_emb_masked.shape[1])

    pred_cfg = PagePredictorConfig(
        vision_dim=vision_dim,
        sonar_dim=sonar_dim,
        panel_emb_dim=panel_emb_dim,
        predictor_dim=cfg.predictor_dim,
        predictor_layers=cfg.predictor_layers,
        predictor_heads=cfg.predictor_heads,
        dropout=cfg.dropout,
        sonar_scale=sonar_scale,
    )
    predictor = PageContextPredictor(pred_cfg).to(device)
    infonce_queue = DuplicateAwareInfoNCEQueue(
        sonar_dim=sonar_dim,
        queue_size=cfg.queue_size,
        temperature=cfg.temperature,
    ).to(device)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=min(cfg.num_workers, 4) if use_cache else cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(cfg.num_workers > 0),
    )

    optimizer = torch.optim.AdamW(
        predictor.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        fused=(device.type == "cuda"),
    )
    predictor_fwd: Any = predictor
    if cfg.compile_model and device.type == "cuda":
        predictor_fwd = torch.compile(predictor)
        print("Enabled torch.compile on PageContextPredictor + fused AdamW")
    total_steps = cfg.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: cosine_lr_multiplier(step, total_steps),
    )

    config_record = {
        "predictor_config": asdict(pred_cfg),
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
    use_amp = device.type == "cuda"

    for epoch in range(1, cfg.epochs + 1):
        predictor.train()
        epoch_t0 = time.time()
        running: dict[str, float] = {}
        window_running: dict[str, float] = {}
        window_batches = 0
        num_batches = 0

        pbar = tqdm(train_loader, desc=f"PageEpoch {epoch}/{cfg.epochs}")
        for batch in pbar:
            box = batch["box_norm"].to(device, non_blocking=True)
            target_std = predictor.from_sonar_space(
                batch["target_sonar"].to(device, non_blocking=True)
            )
            ctx_embs = batch["ctx_panel_embs"].to(device, non_blocking=True)
            ctx_pos = batch["ctx_panel_rel_pos"].to(device, non_blocking=True)
            ctx_state = batch["ctx_panel_state"].to(device, non_blocking=True)
            ctx_valid = batch["ctx_panel_valid"].to(device, non_blocking=True)
            sib_embs = batch["sib_sonar_embs"].to(device, non_blocking=True)
            sib_boxes = batch["sib_boxes"].to(device, non_blocking=True)
            sib_ord = batch["sib_rel_order"].to(device, non_blocking=True)
            sib_valid = batch["sib_valid"].to(device, non_blocking=True)
            text_gids = batch["text_group_id"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            if panel_patches is not None:
                patches = panel_patches[batch["panel_idx"].to(device, non_blocking=True)]
            else:
                if vision_model is None:
                    raise ValueError("vision_model is required when panel_patches is None")
                img_a = batch["img_all_masked"].to(device, non_blocking=True)
                with torch.no_grad():
                    with torch.amp.autocast(
                        device_type=device.type, dtype=torch.bfloat16, enabled=use_amp
                    ):
                        raw_p = vision_model(pixel_values=img_a).last_hidden_state
                        patches = pool_patch_tokens(raw_p, patch_pool=cfg.patch_pool)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                pred_std = predictor_fwd(
                    patch_tokens=patches,
                    box_norm=box,
                    ctx_panel_embs=ctx_embs,
                    ctx_panel_rel_pos=ctx_pos,
                    ctx_panel_state=ctx_state,
                    ctx_panel_valid=ctx_valid,
                    sib_sonar_embs=sib_embs,
                    sib_boxes=sib_boxes,
                    sib_rel_order=sib_ord,
                    sib_valid=sib_valid,
                )

            loss_mse = F.mse_loss(pred_std.float(), target_std.float())
            loss_infonce, diag = infonce_queue.compute_loss(
                preds=pred_std,
                targets=target_std,
                text_group_ids=text_gids,
                update_queue=True,
            )
            total = cfg.w_mse * loss_mse + cfg.w_infonce * loss_infonce
            total.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(predictor.parameters(), cfg.grad_clip))
            optimizer.step()
            scheduler.step()

            global_step += 1
            num_batches += 1
            window_batches += 1
            stats = {
                "total": float(total.item()),
                "mse": float(loss_mse.item()),
                "infonce": float(loss_infonce.item()),
                "grad_norm": grad_norm,
                **diag,
            }
            for k, v in stats.items():
                running[k] = running.get(k, 0.0) + v
                window_running[k] = window_running.get(k, 0.0) + v

            if global_step % cfg.log_every == 0:
                win_avg = {k: v / max(1, window_batches) for k, v in window_running.items()}
                pbar.set_postfix(
                    tot=f"{win_avg['total']:.2f}",
                    mse=f"{win_avg['mse']:.2f}",
                    nce=f"{win_avg['infonce']:.2f}",
                    pos=f"{win_avg['infonce_pos_cos']:.2f}",
                    gn=f"{win_avg['grad_norm']:.2f}",
                )
                step_record = {
                    "epoch": epoch,
                    "global_step": global_step,
                    "window_steps": window_batches,
                    "lr": float(optimizer.param_groups[0]["lr"]),
                    **win_avg,
                }
                with step_log_path.open("a") as sfh:
                    sfh.write(json.dumps(step_record) + "\n")
                tracking.log_step(run, global_step, step_record)
                window_running = {}
                window_batches = 0

        train_avg = {k: v / max(1, num_batches) for k, v in running.items()}
        val_results: dict[str, dict[str, Any]] = {"manga_val": {}, "comix_val": {}}
        for sp in ("manga_val", "comix_val"):
            for mode in EVAL_CONTEXT_MODES:
                m, _, _ = evaluate_page_mode(
                    vision_model=vision_model,
                    predictor=predictor,
                    processed_dir=cfg.processed_dir,
                    split=sp,
                    mode=mode,
                    device=device,
                    batch_size=cfg.batch_size,
                    num_workers=cfg.num_workers,
                    context_subdir=cfg.context_subdir,
                    panel_patches=panel_patches,
                    patch_pool=cfg.patch_pool,
                )
                val_results[sp][mode] = m

        elapsed = time.time() - epoch_t0
        mv = val_results["manga_val"]
        cv = val_results["comix_val"]
        selection_score = float(
            sum(mv[m]["cloze_1in10"]["recall_at_1"] for m in EVAL_CONTEXT_MODES)
            / len(EVAL_CONTEXT_MODES)
        )
        epoch_record = {
            "epoch": epoch,
            "elapsed_sec": round(elapsed, 1),
            "train": train_avg,
            "val": val_results,
            "selection_score": selection_score,
        }
        with metrics_log_path.open("a") as fh:
            fh.write(json.dumps(epoch_record) + "\n")
        tracking.log_epoch(run, epoch, epoch_record)

        print(
            f"PageEpoch {epoch}/{cfg.epochs} ({elapsed:.0f}s) | "
            f"train tot={train_avg['total']:.3f} mse={train_avg['mse']:.3f} "
            f"nce={train_avg['infonce']:.3f} | "
            f"manga_val R@1 blind={mv['blind_single']['cloze_1in10']['recall_at_1']:.3f} "
            f"silent={mv['silent_page']['cloze_1in10']['recall_at_1']:.3f} "
            f"causal={mv['causal_context']['cloze_1in10']['recall_at_1']:.3f} "
            f"infill={mv['bidirectional_infill']['cloze_1in10']['recall_at_1']:.3f} | "
            f"comix_val R@1 blind={cv['blind_single']['cloze_1in10']['recall_at_1']:.3f} "
            f"silent={cv['silent_page']['cloze_1in10']['recall_at_1']:.3f} "
            f"infill={cv['bidirectional_infill']['cloze_1in10']['recall_at_1']:.3f}"
        )

        save_page_checkpoint(cfg.output_dir / "last.pt", predictor, epoch, epoch_record, cfg)
        if selection_score > best_score:
            best_score = selection_score
            save_page_checkpoint(best_path, predictor, epoch, epoch_record, cfg)

    tracking.finish(run)
    return best_path


def render_page_qualitative_grid(
    processed_dir: Path,
    records: list[dict[str, Any]],
    panel_by_uid: dict[str, dict[str, Any]],
    out_path: Path,
    panel_size: int = 240,
    pad_frac: float = 0.08,
) -> None:
    text_col_w = 600
    pad = 14
    row_h = panel_size + pad
    canvas_w = pad * 3 + panel_size + text_col_w
    canvas_h = 40 + len(records) * row_h + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (20, 22, 26))
    draw = ImageDraw.Draw(canvas)
    h_font = load_bubble_font(14)
    b_font = load_bubble_font(12)

    draw.text((pad, 10), "Masked Target Panel", fill=(235, 238, 245), font=h_font)
    draw.text(
        (pad * 2 + panel_size, 10),
        "v4 Page-Context Decodes Across Masking Modes (No Text Pictured)",
        fill=(235, 238, 245),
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
        y = 40 + idx * row_h
        canvas.paste(resized, (pad, y))

        lines = [
            f"[{rec['split']}] {rec['bubble_uid']}",
            f"Blind Single : {rec['blind_single_decoded']!r}",
            f"Silent Page  : {rec['silent_page_decoded']!r}",
            f"Causal Ctx   : {rec['causal_context_decoded']!r}",
            f"Bidir Infill : {rec['bidirectional_infill_decoded']!r}",
            f"Ground Truth : {rec['ocr_text']!r}",
        ]
        wrapped_lines: list[str] = []
        for line in lines:
            wrapped_lines.extend(textwrap.wrap(line, width=78) or [""])
        draw.multiline_text(
            (pad * 2 + panel_size, y + 6),
            "\n".join(wrapped_lines[:14]),
            fill=(230, 233, 240),
            font=b_font,
            spacing=3,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def run_eval_page(
    checkpoint_path: Path,
    processed_dir: Path,
    output_dir: Path,
    splits: tuple[str, ...] = EVAL_SPLITS,
    sonar_decoder_id: str = SONAR_DECODER_ID,
    batch_size: int = 128,
    num_workers: int = 8,
    context_subdir: str = "page_context",
    patch_cache: Path | None = None,
    patch_pool: int = 1,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    pred_cfg = PagePredictorConfig(**payload["predictor_config"])
    predictor = PageContextPredictor(pred_cfg).to(device)
    predictor.load_state_dict(payload["predictor_state_dict"])
    predictor.eval()

    panel_patches: torch.Tensor | None = None
    vision_model: torch.nn.Module | None = None
    if patch_cache is not None:
        panel_patches = load_file(str(patch_cache))["patches"].to(device=device)
    else:
        backbone_model = load_checkpoint_model(Path(payload["backbone_checkpoint"]), device)
        vision_model = backbone_model.vision_model
        vision_model.eval()

    all_metrics: dict[str, Any] = {
        "checkpoint": str(checkpoint_path),
        "backbone_checkpoint": str(payload["backbone_checkpoint"]),
        "predictor_config": asdict(pred_cfg),
        "splits": {},
    }
    vecs_by_split_mode: dict[tuple[str, str], torch.Tensor] = {}
    pos_by_split_mode: dict[tuple[str, str], dict[int, int]] = {}

    for split in splits:
        all_metrics["splits"][split] = {}
        for mode in EVAL_CONTEXT_MODES:
            m, vecs, b_ids = evaluate_page_mode(
                vision_model=vision_model,
                predictor=predictor,
                processed_dir=processed_dir,
                split=split,
                mode=mode,
                device=device,
                batch_size=batch_size,
                num_workers=num_workers,
                context_subdir=context_subdir,
                panel_patches=panel_patches,
                patch_pool=patch_pool,
            )
            all_metrics["splits"][split][mode] = m
            vecs_by_split_mode[(split, mode)] = vecs
            pos_by_split_mode[(split, mode)] = {b_id: i for i, b_id in enumerate(b_ids)}
            print(
                f"[{split:10s} | {mode:20s}] "
                f"cos={m['cosine']:.3f} R@1(10)={m['cloze_1in10']['recall_at_1']:.3f} "
                f"L2@1(10)={m['cloze_1in10_l2']['recall_at_1']:.3f} "
                f"R@5(10)={m['cloze_1in10']['recall_at_5']:.3f} "
                f"R@1(50)={m['cloze_1in50']['recall_at_1']:.3f}"
            )

    (output_dir / "eval_page_metrics.json").write_text(json.dumps(all_metrics, indent=2) + "\n")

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
        predictor.to("cpu")
        panel_patches = None
        if device.type == "cuda":
            torch.cuda.empty_cache()

        panel_rows = pq.read_table(processed_dir / "panels.parquet").to_pylist()
        bubble_rows = pq.read_table(processed_dir / "bubbles.parquet").to_pylist()
        sonar_bank = load_file(str(processed_dir / "sonar_embeddings.safetensors"))["embeddings"]
        panel_by_uid = {str(r["panel_uid"]): r for r in panel_rows}
        mean_norm = float(sonar_bank.float().norm(dim=-1).mean().item())

        stacked_list: list[torch.Tensor] = []
        for mode in EVAL_CONTEXT_MODES:
            for sp, b_id in qual_items:
                pos = pos_by_split_mode[(sp, mode)][b_id]
                stacked_list.append(vecs_by_split_mode[(sp, mode)][pos])

        decode_in = rescale_embeddings_to_norm(torch.stack(stacked_list, dim=0), mean_norm)
        decoded_all = decode_sonar_vectors(decode_in, sonar_decoder_id, device=device)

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
            for m_idx, mode in enumerate(EVAL_CONTEXT_MODES):
                rec[f"{mode}_decoded"] = decoded_all[m_idx * n_q + idx]
            qual_records.append(rec)

        (output_dir / "eval_page_qualitative.json").write_text(
            json.dumps(qual_records, indent=2) + "\n"
        )
        grid_path = output_dir / "eval_page_qualitative.png"
        render_page_qualitative_grid(processed_dir, qual_records, panel_by_uid, grid_path)
        print(f"Saved page qualitative grid -> {grid_path}")

    return all_metrics
