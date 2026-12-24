"""v8: train the CD-JEPA encoder together with the Qwen readout.

The v6 readout reads patch tokens from a frozen encoder. Here the last `unfreeze_layers` blocks of
the vision tower also receive the dialogue loss, optionally alongside the encoder's own training
loss (`jepa_weight`), and the page-context predictor's guess can be added as one prefix token.
"""

import json
import math
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from cd_jepa import tracking
from cd_jepa.build_eval import EVAL_SPLITS
from cd_jepa.dataset import ComicDialogueDataset
from cd_jepa.evaluate import evaluate_split, load_checkpoint_model
from cd_jepa.llm_decoder import (
    DEFAULT_LLM_MODEL_ID,
    JepaLlmConfig,
    JepaPrefixProjector,
    extract_trainable_state_dict,
    load_trainable_state_dict,
)
from cd_jepa.model import CDJepaModel
from cd_jepa.page_context import (
    EVAL_CONTEXT_MODES,
    PageContextDialogueDataset,
    pool_patch_tokens,
    run_build_page_context,
)
from cd_jepa.page_model import PageContextPredictor, PagePredictorConfig
from cd_jepa.train import TrainConfig, compute_batch_losses, save_checkpoint, seed_everything
from cd_jepa.train_llm import (
    LengthBucketBatchSampler,
    build_lm_inputs,
    compute_target_lm_loss,
    evaluate_llm_mode_ppl,
    generate_llm_qualitative_preview,
    load_frozen_llm_with_lora,
    resolve_llm_hidden_size,
)

PREFIX_KEYS = (
    "box_norm",
    "ctx_panel_embs",
    "ctx_panel_rel_pos",
    "ctx_panel_state",
    "ctx_panel_valid",
    "sib_sonar_embs",
    "sib_boxes",
    "sib_rel_order",
    "sib_valid",
)


@dataclass(frozen=True)
class JointTrainConfig:
    processed_dir: Path
    backbone_checkpoint: Path
    output_dir: Path
    predictor_checkpoint: Path | None = None
    train_predictor: bool = False
    unfreeze_layers: int = 0
    jepa_weight: float = 1.0
    jepa_batch_size: int = 8
    patch_pool: int = 2
    llm_model_id: str = DEFAULT_LLM_MODEL_ID
    epochs: int = 4
    batch_size: int = 32
    grad_accum: int = 4
    num_workers: int = 4
    lr_projector: float = 3e-4
    lr_lora: float = 1e-4
    lr_predictor: float = 3e-5
    lr_encoder: float = 1e-6
    lr_jepa_heads: float = 1e-5
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    max_target_tokens: int = 64
    lora_rank: int = 16
    grad_checkpoint: bool = False
    seed: int = 42
    log_every: int = 50


class JointPrefixProjector(JepaPrefixProjector):
    """The v6 prefix, plus one token carrying the page-context predictor's dialogue guess."""

    def __init__(self, config: JepaLlmConfig, predictor: PageContextPredictor | None) -> None:
        super().__init__(config)
        self.predictor = predictor
        self.pred_to_llm: nn.Module | None = None
        if predictor is not None:
            self.pred_to_llm = nn.Sequential(
                nn.LayerNorm(config.sonar_dim),
                nn.Linear(config.sonar_dim, config.llm_dim),
            )
        self.last_prediction: torch.Tensor | None = None

    def forward(  # type: ignore[override]
        self, **inputs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prefix, mask = super().forward(**inputs)
        if self.predictor is None or self.pred_to_llm is None:
            return prefix, mask
        self.last_prediction = self.predictor(**inputs)
        token = self.pred_to_llm(self.last_prediction).unsqueeze(1).to(dtype=prefix.dtype)
        # The learned separator stays last.
        prefix = torch.cat([prefix[:, :-1], token, prefix[:, -1:]], dim=1)
        mask = torch.cat([mask, mask.new_ones((mask.shape[0], 1))], dim=1)
        return prefix, mask


def freeze_encoder(model: CDJepaModel, unfreeze_layers: int) -> None:
    """Freeze everything, then open the last `unfreeze_layers` ViT blocks and the JEPA heads."""
    model.requires_grad_(False)
    if unfreeze_layers == 0:
        return
    vision: Any = model.vision_model
    blocks = vision.encoder.layers
    if not 0 < unfreeze_layers <= len(blocks):
        raise ValueError(f"unfreeze_layers must be in [0, {len(blocks)}], got {unfreeze_layers}")
    for name, child in model.named_children():
        if name != "vision_model":
            child.requires_grad_(True)
    for block in blocks[-unfreeze_layers:]:
        block.requires_grad_(True)
    vision.post_layernorm.requires_grad_(True)


def load_predictor(checkpoint: Path, device: torch.device) -> PageContextPredictor:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    predictor = PageContextPredictor(PagePredictorConfig(**payload["predictor_config"]))
    predictor.load_state_dict(payload["predictor_state_dict"])
    return predictor.to(device)


def jepa_loss_config(backbone_checkpoint: Path) -> TrainConfig:
    """Rebuild the encoder's own training config so its loss weights carry over unchanged."""
    payload = torch.load(backbone_checkpoint, map_location="cpu", weights_only=False)
    saved = payload["train_config"]
    names = {f.name for f in fields(TrainConfig)}
    kwargs = {k: v for k, v in saved.items() if k in names}
    for key in ("processed_dir", "output_dir", "init_from"):
        if kwargs.get(key) is not None:
            kwargs[key] = Path(kwargs[key])
    return TrainConfig(**kwargs)


def cycle(loader: DataLoader[Any]) -> Iterator[dict[str, torch.Tensor]]:
    while True:
        yield from loader


def evaluate_ppl(
    projector: JointPrefixProjector,
    llm: Any,
    tokenizer: Any,
    prompt_ids: torch.Tensor,
    vision_model: nn.Module,
    bubble_texts: list[str],
    processed_dir: Path,
    context_dir: Path,
    splits: tuple[str, ...],
    device: torch.device,
    batch_size: int,
    num_workers: int,
    max_target_tokens: int,
) -> dict[str, dict[str, Any]]:
    return {
        split: {
            mode: evaluate_llm_mode_ppl(
                projector=projector,
                llm=llm,
                tokenizer=tokenizer,
                prompt_ids=prompt_ids,
                processed_dir=processed_dir,
                split=split,
                mode=mode,
                device=device,
                bubble_texts=bubble_texts,
                vision_model=vision_model,
                batch_size=batch_size,
                num_workers=num_workers,
                max_target_tokens=max_target_tokens,
                context_subdir=str(context_dir),
            )
            for mode in EVAL_CONTEXT_MODES
        }
        for split in splits
    }


def evaluate_retrieval(
    model: CDJepaModel,
    processed_dir: Path,
    splits: tuple[str, ...],
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for split in splits:
        metrics, _, _ = evaluate_split(
            model=model,
            processed_dir=processed_dir,
            split=split,
            device=device,
            batch_size=batch_size,
            num_workers=num_workers,
        )
        out[split] = metrics
    return out


def tokenize_prompt(tokenizer: Any, text: str, device: torch.device) -> torch.Tensor:
    ids = tokenizer.encode(text, add_special_tokens=False)
    return torch.tensor(ids, dtype=torch.long, device=device)


def run_train_joint(cfg: JointTrainConfig) -> Path:
    seed_everything(cfg.seed)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    if use_amp:
        torch.set_float32_matmul_precision("high")

    encoder = load_checkpoint_model(cfg.backbone_checkpoint, device)
    freeze_encoder(encoder, cfg.unfreeze_layers)
    encoder_trains = cfg.unfreeze_layers > 0
    sonar_scale = float(encoder.sonar_scale.item())
    jepa_cfg = jepa_loss_config(cfg.backbone_checkpoint)

    predictor = None
    if cfg.predictor_checkpoint is not None:
        predictor = load_predictor(cfg.predictor_checkpoint, device)
        predictor.requires_grad_(cfg.train_predictor)

    visual_dim = encoder.config.visual_dim
    base_cfg = JepaLlmConfig(
        llm_model_id=cfg.llm_model_id,
        vision_dim=encoder.vision_dim,
        sonar_dim=encoder.config.sonar_dim,
        panel_emb_dim=visual_dim + encoder.config.sonar_dim,
        sonar_scale=sonar_scale,
        patch_pool=cfg.patch_pool,
        lora_rank=cfg.lora_rank,
    )
    tokenizer, llm = load_frozen_llm_with_lora(
        base_cfg, device=device, grad_checkpoint=cfg.grad_checkpoint
    )
    llm_cfg = JepaLlmConfig(**{**asdict(base_cfg), "llm_dim": resolve_llm_hidden_size(llm)})
    projector = JointPrefixProjector(llm_cfg, predictor).to(device)
    prompt_ids = tokenize_prompt(tokenizer, llm_cfg.prompt_text, device)
    embed_tokens = llm.get_input_embeddings()
    bubble_rows = pq.read_table(cfg.processed_dir / "bubbles.parquet").to_pylist()
    bubble_texts = [str(r["ocr_text"]) for r in bubble_rows]

    # Neighbouring panels are fed as cached encoder outputs, which go stale when the encoder
    # changes, so this run keeps its own cache and rebuilds it after every trained epoch.
    context_dir = (cfg.output_dir / "page_context").resolve()

    def build_context(checkpoint: Path) -> None:
        run_build_page_context(
            checkpoint,
            cfg.processed_dir,
            num_workers=cfg.num_workers,
            context_subdir=str(context_dir),
        )

    build_context(cfg.backbone_checkpoint)

    proj_params = [p for n, p in projector.named_parameters() if not n.startswith("predictor.")]
    pred_params = [p for n, p in projector.named_parameters() if n.startswith("predictor.")]
    lora_params = [p for p in llm.parameters() if p.requires_grad]
    encoder_params = [p for p in encoder.vision_model.parameters() if p.requires_grad]
    encoder_ids = {id(p) for p in encoder_params}
    head_params = [p for p in encoder.parameters() if p.requires_grad and id(p) not in encoder_ids]
    groups: list[dict[str, Any]] = [
        {"params": proj_params, "lr": cfg.lr_projector},
        {"params": lora_params, "lr": cfg.lr_lora},
        {"params": [p for p in pred_params if p.requires_grad], "lr": cfg.lr_predictor},
        {"params": encoder_params, "lr": cfg.lr_encoder},
        {"params": head_params, "lr": cfg.lr_jepa_heads},
    ]
    groups = [g for g in groups if g["params"]]
    all_trainable = [p for g in groups for p in g["params"]]
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay, fused=use_amp)

    train_ds = PageContextDialogueDataset(
        processed_dir=cfg.processed_dir,
        split="manga_train",
        mode="train_mixed",
        sonar_scale=sonar_scale,
        seed=cfg.seed,
        context_subdir=str(context_dir),
    )
    lengths = [
        min(
            cfg.max_target_tokens,
            len(tokenizer.encode(bubble_texts[i], add_special_tokens=False)) + 1,
        )
        for i in train_ds.split_bubble_indices
    ]
    sampler = LengthBucketBatchSampler(lengths, cfg.batch_size, seed=cfg.seed)
    steps_per_epoch = math.ceil(len(sampler) / cfg.grad_accum)
    total_steps = cfg.epochs * steps_per_epoch
    warmup = max(int(0.05 * total_steps), 1)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = min((step - warmup) / max(total_steps - warmup, 1), 1.0)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    jepa_batches = None
    if encoder_trains and cfg.jepa_weight > 0:
        jepa_batches = cycle(
            DataLoader(
                ComicDialogueDataset(processed_dir=cfg.processed_dir, split="manga_train"),
                batch_size=cfg.jepa_batch_size,
                shuffle=True,
                drop_last=True,
                num_workers=cfg.num_workers,
            )
        )

    record = {
        "llm_config": asdict(llm_cfg),
        "train_config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
        "trainable_params": sum(p.numel() for p in all_trainable),
    }
    (cfg.output_dir / "config.json").write_text(json.dumps(record, indent=2) + "\n")
    run = tracking.start_run(cfg)

    best_ppl = float("inf")
    best_path = cfg.output_dir / "best.pt"
    global_step = 0
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        projector.train()
        llm.train()
        encoder.train(encoder_trains)
        if predictor is not None:
            predictor.train(cfg.train_predictor)
        # A new dataset each epoch so it reads the rebuilt page-context cache.
        train_ds = PageContextDialogueDataset(
            processed_dir=cfg.processed_dir,
            split="manga_train",
            mode="train_mixed",
            sonar_scale=sonar_scale,
            seed=cfg.seed,
            context_subdir=str(context_dir),
        )
        loader = DataLoader(
            train_ds,
            batch_sampler=sampler,
            num_workers=cfg.num_workers,
            pin_memory=use_amp,
        )
        nlls: list[float] = []
        jepa_totals: list[float] = []
        optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(loader, desc=f"JointEpoch {epoch}/{cfg.epochs}")
        for batch_idx, batch in enumerate(pbar, start=1):
            texts = [bubble_texts[int(i)] for i in batch["bubble_idx"]]
            images = batch["img_all_masked"].to(device, non_blocking=True)
            inputs = {k: batch[k].to(device, non_blocking=True) for k in PREFIX_KEYS}
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                with torch.set_grad_enabled(encoder_trains):
                    raw = encoder.vision_model(pixel_values=images).last_hidden_state
                    patches = pool_patch_tokens(raw, patch_pool=cfg.patch_pool)
                prefix, prefix_mask = projector(patch_tokens=patches, **inputs)
                embeds, attention_mask, labels = build_lm_inputs(
                    prefix_embeds=prefix,
                    prefix_mask=prefix_mask,
                    prompt_ids=prompt_ids,
                    target_texts=texts,
                    tokenizer=tokenizer,
                    embed_tokens=embed_tokens,
                    max_target_tokens=cfg.max_target_tokens,
                )
                lm_loss, _ = compute_target_lm_loss(llm, embeds, attention_mask, labels)
                loss = lm_loss
                # Without this the dialogue loss alone would turn the guess into an arbitrary code.
                if predictor is not None and cfg.train_predictor and cfg.jepa_weight > 0:
                    target = batch["target_sonar"].to(device)
                    assert projector.last_prediction is not None
                    guess = projector.last_prediction.float()
                    pred_loss = (1.0 - F.cosine_similarity(guess, target, dim=-1)).mean()
                    loss = loss + cfg.jepa_weight * pred_loss
            (loss / cfg.grad_accum).backward()
            nlls.append(float(lm_loss.detach().item()))

            if jepa_batches is not None:
                jepa_total, _ = compute_batch_losses(encoder, next(jepa_batches), jepa_cfg, device)
                (cfg.jepa_weight * jepa_total / cfg.grad_accum).backward()
                jepa_totals.append(float(jepa_total.detach().item()))

            if batch_idx % cfg.grad_accum == 0 or batch_idx == len(loader):
                grad_norm = float(torch.nn.utils.clip_grad_norm_(all_trainable, cfg.grad_clip))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % cfg.log_every == 0:
                    step_record = {
                        "epoch": epoch,
                        "global_step": global_step,
                        "nll": float(np.mean(nlls[-cfg.log_every * cfg.grad_accum :])),
                        "grad_norm": grad_norm,
                    }
                    if jepa_totals:
                        step_record["jepa"] = float(
                            np.mean(jepa_totals[-cfg.log_every * cfg.grad_accum :])
                        )
                    with (cfg.output_dir / "step_losses.jsonl").open("a") as fh:
                        fh.write(json.dumps(step_record) + "\n")
                    tracking.log_step(run, global_step, step_record)

        encoder.eval()
        encoder_path = cfg.output_dir / "last_encoder.pt"
        save_checkpoint(encoder_path, encoder, epoch, {}, jepa_cfg)
        if encoder_trains:
            build_context(encoder_path)

        val = evaluate_ppl(
            projector,
            llm,
            tokenizer,
            prompt_ids,
            encoder.vision_model,
            bubble_texts,
            cfg.processed_dir,
            context_dir,
            ("manga_val", "comix_val"),
            device,
            cfg.batch_size,
            cfg.num_workers,
            cfg.max_target_tokens,
        )
        retrieval = evaluate_retrieval(
            encoder,
            cfg.processed_dir,
            ("manga_val", "comix_val"),
            device,
            cfg.batch_size,
            cfg.num_workers,
        )
        sel_ppl = float(
            np.mean(
                [
                    val["manga_val"][m]["ppl"]
                    for m in ("silent_page", "causal_context", "bidirectional_infill")
                ]
            )
        )
        epoch_record = {
            "epoch": epoch,
            "elapsed_sec": round(time.time() - t0, 1),
            "train": {"nll": float(np.mean(nlls))},
            "val": val,
            "retrieval": retrieval,
            "selection_ppl": sel_ppl,
        }
        with (cfg.output_dir / "metrics.jsonl").open("a") as fh:
            fh.write(json.dumps(epoch_record) + "\n")
        tracking.log_epoch(run, epoch, epoch_record)
        homo = retrieval["manga_val"]["homomorphic_single"]["cloze_1in10"]["recall_at_1"]
        print(f"[JointEpoch {epoch}/{cfg.epochs}] manga_val PPL={sel_ppl:.2f} HOMO R@1={homo:.3f}")

        payload = {
            "epoch": epoch,
            "llm_config": asdict(llm_cfg),
            "predictor_config": asdict(predictor.config) if predictor is not None else None,
            "trainable_state": extract_trainable_state_dict(projector, llm),
            "selection_ppl": sel_ppl,
        }
        # The encoder file name is stored relative to the checkpoint so the run can be moved.
        torch.save({**payload, "encoder_checkpoint": "last_encoder.pt"}, cfg.output_dir / "last.pt")
        if sel_ppl < best_ppl:
            best_ppl = sel_ppl
            save_checkpoint(cfg.output_dir / "best_encoder.pt", encoder, epoch, {}, jepa_cfg)
            torch.save({**payload, "encoder_checkpoint": "best_encoder.pt"}, best_path)

        generate_llm_qualitative_preview(
            projector=projector,
            llm=llm,
            tokenizer=tokenizer,
            prompt_ids=prompt_ids,
            processed_dir=cfg.processed_dir,
            out_png=cfg.output_dir / "previews" / f"ep{epoch:02d}_qualitative.png",
            epoch_label=f"Ep {epoch}",
            device=device,
            vision_model=encoder.vision_model,
            context_subdir=str(context_dir),
        )

    tracking.finish(run)
    return best_path


def run_eval_joint(
    checkpoint_path: Path,
    processed_dir: Path,
    output_dir: Path,
    splits: tuple[str, ...] = EVAL_SPLITS,
    batch_size: int = 32,
    num_workers: int = 4,
    max_target_tokens: int = 64,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    encoder_path = checkpoint_path.parent / payload["encoder_checkpoint"]
    encoder = load_checkpoint_model(encoder_path, device)

    llm_cfg = JepaLlmConfig(**payload["llm_config"])
    tokenizer, llm = load_frozen_llm_with_lora(llm_cfg, device=device)
    predictor = None
    if payload["predictor_config"] is not None:
        predictor = PageContextPredictor(PagePredictorConfig(**payload["predictor_config"]))
    projector = JointPrefixProjector(llm_cfg, predictor).to(device)
    load_trainable_state_dict(projector, llm, payload["trainable_state"])
    llm.eval()

    context_dir = (output_dir / "eval_page_context").resolve()
    run_build_page_context(
        encoder_path, processed_dir, num_workers=num_workers, context_subdir=str(context_dir)
    )
    bubble_rows = pq.read_table(processed_dir / "bubbles.parquet").to_pylist()
    metrics = {
        "checkpoint": str(checkpoint_path),
        "ppl": evaluate_ppl(
            projector,
            llm,
            tokenizer,
            tokenize_prompt(tokenizer, llm_cfg.prompt_text, device),
            encoder.vision_model,
            [str(r["ocr_text"]) for r in bubble_rows],
            processed_dir,
            context_dir,
            splits,
            device,
            batch_size,
            num_workers,
            max_target_tokens,
        ),
        "retrieval": evaluate_retrieval(
            encoder, processed_dir, splits, device, batch_size, num_workers
        ),
    }
    (output_dir / "eval_joint_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics
