"""v8: train the CD-JEPA encoder together with the Qwen readout.

The v6 readout reads patch tokens from a frozen encoder. Here the last `unfreeze_layers` blocks of
the vision tower can also receive the dialogue loss alongside a bfloat16 JEPA guardrail batch once
per optimizer step, and the page-context predictor's guess can be added as one prefix token. Frozen
arms (`unfreeze_layers == 0`) support reusing an existing page-context cache, GPU-resident patch
caching (`--patch-cache`), and `torch.compile` for fast 13-shard ablations.
"""

import json
import math
import textwrap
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
from PIL import Image, ImageDraw
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from tqdm import tqdm

from cd_jepa import tracking
from cd_jepa.build_eval import (
    EVAL_SPLITS,
    evaluate_cloze_retrieval,
)
from cd_jepa.dataset import ComicDialogueDataset
from cd_jepa.encode_targets import SONAR_ENCODER_ID, encode_sonar_texts
from cd_jepa.evaluate import evaluate_split, load_checkpoint_model
from cd_jepa.infer import load_bubble_font
from cd_jepa.llm_decoder import (
    DEFAULT_LLM_MODEL_ID,
    JepaLlmConfig,
    JepaPrefixProjector,
    extract_trainable_state_dict,
    load_trainable_state_dict,
)
from cd_jepa.masking import mask_panel_boxes
from cd_jepa.model import CDJepaModel
from cd_jepa.page_context import (
    EVAL_CONTEXT_MODES,
    PageContextDialogueDataset,
    pool_patch_tokens,
    run_build_page_context,
)
from cd_jepa.page_model import (
    DuplicateAwareInfoNCEQueue,
    PageContextPredictor,
    PagePredictorConfig,
)
from cd_jepa.train import TrainConfig, compute_batch_losses, save_checkpoint, seed_everything
from cd_jepa.train_flow import load_patch_cache_tensor
from cd_jepa.train_llm import (
    LengthBucketBatchSampler,
    build_lm_inputs,
    compute_target_lm_loss,
    evaluate_llm_mode_ppl,
    generate_dialogue_batch,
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
    context_subdir: str | None = None
    patch_cache: Path | None = None
    train_predictor: bool = False
    pred_loss_mode: str = "queue_infonce"
    unfreeze_layers: int = 0
    jepa_weight: float = 1.0
    jepa_batch_size: int = 32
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
    compile_model: bool = False
    preview_every: int = 1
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
    vision_model: nn.Module | None,
    bubble_texts: list[str],
    processed_dir: Path,
    context_dir: str,
    splits: tuple[str, ...],
    device: torch.device,
    batch_size: int,
    num_workers: int,
    max_target_tokens: int,
    panel_patches: torch.Tensor | None = None,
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
                panel_patches=panel_patches,
                vision_model=vision_model,
                batch_size=batch_size,
                num_workers=num_workers,
                max_target_tokens=max_target_tokens,
                context_subdir=context_dir,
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


def build_sonar_slice_lookup(
    processed_dir: Path,
    context_dir: str,
    sonar_dim: int,
    sonar_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, dict[int, int], torch.Tensor]:
    """Load masked/unmasked SONAR-half panel embeddings (works for both 1024-d and 1792-d)."""
    ctx_path = Path(context_dir)
    if not ctx_path.is_absolute():
        ctx_path = processed_dir / context_dir
    panel_masked = (
        load_file(str(ctx_path / "panel_emb_masked.safetensors"))["embeddings"][
            :, -sonar_dim:
        ].float()
        * sonar_scale
    )
    panel_unmasked = (
        load_file(str(ctx_path / "panel_emb_unmasked.safetensors"))["embeddings"][
            :, -sonar_dim:
        ].float()
        * sonar_scale
    )

    panel_rows = pq.read_table(processed_dir / "panels.parquet").to_pylist()
    bubble_rows = pq.read_table(processed_dir / "bubbles.parquet").to_pylist()
    sonar_bank = load_file(str(processed_dir / "sonar_embeddings.safetensors"))[
        "embeddings"
    ].float()
    pidx_by_uid = {str(r["panel_uid"]): i for i, r in enumerate(panel_rows)}

    bubble_to_pidx: dict[int, int] = {}
    panel_sonar_sum = torch.zeros((len(panel_rows), sonar_dim), dtype=torch.float32)
    for b_idx, row in enumerate(bubble_rows):
        p_idx = pidx_by_uid[str(row["panel_uid"])]
        bubble_to_pidx[b_idx] = p_idx
        panel_sonar_sum[p_idx] += sonar_bank[b_idx]
    return panel_masked, panel_unmasked, bubble_to_pidx, panel_sonar_sum


@torch.no_grad()
def generate_llm_page_strip_preview(
    projector: JointPrefixProjector,
    llm: Any,
    tokenizer: Any,
    prompt_ids: torch.Tensor,
    processed_dir: Path,
    context_dir: str,
    out_png: Path,
    device: torch.device,
    panel_patches: torch.Tensor | None = None,
    vision_model: nn.Module | None = None,
    per_split: int = 3,
    pad_frac: float = 0.08,
) -> list[dict[str, Any]]:
    """Render page-strip contextual LLM decodes showing [p-2, p-1, TARGET MASKED, p+1]."""
    projector.eval()
    llm.eval()
    panel_rows = pq.read_table(processed_dir / "panels.parquet").to_pylist()
    bubble_rows = pq.read_table(processed_dir / "bubbles.parquet").to_pylist()
    bubbles_by_panel: dict[str, list[int]] = {}
    for b_idx, row in enumerate(bubble_rows):
        bubbles_by_panel.setdefault(str(row["panel_uid"]), []).append(b_idx)

    use_cache = panel_patches is not None
    records: list[dict[str, Any]] = []
    for split in ("manga_test", "comix_test"):
        pages: dict[str, list[tuple[int, int, dict[str, Any]]]] = {}
        for p_idx, p_row in enumerate(panel_rows):
            if p_row["split"] != split:
                continue
            pages.setdefault(str(p_row["page_id"]), []).append(
                (int(p_row.get("panel_order", p_idx)), p_idx, p_row)
            )
        for pid in pages:
            pages[pid].sort(key=lambda x: x[0])

        ds_by_mode = {
            mode: PageContextDialogueDataset(
                processed_dir=processed_dir,
                split=split,
                mode=mode,
                sonar_scale=projector.config.sonar_scale,
                skip_image=use_cache,
                context_subdir=context_dir,
            )
            for mode in EVAL_CONTEXT_MODES
        }
        bidx_to_ds = {
            int(b): i for i, b in enumerate(ds_by_mode["blind_single"].split_bubble_indices)
        }

        candidates: list[tuple[int, list[tuple[int, int, dict[str, Any]]], int]] = []
        for _, plist in sorted(pages.items()):
            if len(plist) < 4:
                continue
            for pos in range(2, len(plist) - 1):
                _, _, p_row = plist[pos]
                b_ids = bubbles_by_panel.get(str(p_row["panel_uid"]), [])
                if not b_ids:
                    continue
                b_idx = b_ids[0]
                if b_idx not in bidx_to_ds:
                    continue
                candidates.append((pos, plist, b_idx))
                break
            if len(candidates) >= per_split * 3:
                break
        if not candidates:
            continue
        step = max(1, len(candidates) // per_split)
        chosen = candidates[::step][:per_split]

        for pos, plist, b_idx in chosen:
            ds_idx = bidx_to_ds[b_idx]
            gens: dict[str, str] = {}
            for mode in EVAL_CONTEXT_MODES:
                item = ds_by_mode[mode][ds_idx]
                batch: dict[str, torch.Tensor] = {}
                for k, val in item.items():
                    if isinstance(val, torch.Tensor):
                        batch[k] = val.unsqueeze(0).to(device)
                    elif isinstance(val, int):
                        batch[k] = torch.tensor([val], dtype=torch.long, device=device)
                if panel_patches is not None:
                    patches = panel_patches[batch["panel_idx"]]
                else:
                    if vision_model is None:
                        raise ValueError("vision_model is required when panel_patches is None")
                    raw_p = vision_model(pixel_values=batch["img_all_masked"]).last_hidden_state
                    patches = pool_patch_tokens(raw_p, patch_pool=projector.config.patch_pool)
                gens[mode] = generate_dialogue_batch(
                    projector, llm, tokenizer, prompt_ids, patches, batch, do_sample=False
                )[0]
                if mode == "bidirectional_infill":
                    gens["bidirectional_infill_s2"] = generate_dialogue_batch(
                        projector,
                        llm,
                        tokenizer,
                        prompt_ids,
                        patches,
                        batch,
                        do_sample=True,
                        temperature=0.8,
                        top_p=0.9,
                    )[0]

            row = bubble_rows[b_idx]
            p_row = plist[pos][2]
            records.append(
                {
                    "split": split,
                    "panel_uid": str(p_row["panel_uid"]),
                    "ctx_m2_path": str(plist[pos - 2][2]["image_path"]),
                    "ctx_m1_path": str(plist[pos - 1][2]["image_path"]),
                    "target_path": str(p_row["image_path"]),
                    "target_all_boxes": p_row["all_text_boxes"],
                    "bbox_norm": row["bbox_norm"],
                    "ctx_p1_path": str(plist[pos + 1][2]["image_path"]),
                    "ocr_text": str(row["ocr_text"]),
                    "gens": gens,
                }
            )

    if not records:
        return records

    panel_size = 220
    pad = 12
    text_w = 540
    row_h = panel_size + 28
    canvas_w = pad * 6 + panel_size * 4 + text_w
    canvas_h = 44 + len(records) * row_h
    canvas = Image.new("RGB", (canvas_w, canvas_h), (20, 22, 26))
    draw = ImageDraw.Draw(canvas)
    h_font = load_bubble_font(13)
    b_font = load_bubble_font(12)

    headers = [
        ("Context p-2 (Unmasked)", (215, 220, 228)),
        ("Context p-1 (Unmasked)", (215, 220, 228)),
        ("TARGET p (MASKED)", (248, 113, 113)),
        ("Context p+1 (Unmasked)", (215, 220, 228)),
    ]
    for col, (title, color) in enumerate(headers):
        draw.text((pad + col * (panel_size + pad), 12), title, fill=color, font=h_font)
    draw.text(
        (pad * 5 + panel_size * 4, 12),
        "v8 Qwen3-4B Contextual Decodes (4 Modes + GT)",
        fill=(240, 242, 245),
        font=h_font,
    )

    for idx, rec in enumerate(records):
        y0 = 40 + idx * row_h
        img_paths = [rec["ctx_m2_path"], rec["ctx_m1_path"], rec["target_path"], rec["ctx_p1_path"]]
        for col, rel_path in enumerate(img_paths):
            raw = Image.open(processed_dir / rel_path).convert("RGB")
            if col == 2:
                raw = mask_panel_boxes(raw, rec["target_all_boxes"], pad_frac=pad_frac)
            tile = raw.resize((panel_size, panel_size), Image.Resampling.LANCZOS)
            if col == 2:
                tdraw = ImageDraw.Draw(tile)
                bx1, by1, bx2, by2 = rec["bbox_norm"]
                tdraw.rectangle(
                    (
                        int(bx1 * panel_size),
                        int(by1 * panel_size),
                        int(bx2 * panel_size),
                        int(by2 * panel_size),
                    ),
                    outline=(235, 50, 50),
                    width=3,
                )
            x0 = pad + col * (panel_size + pad)
            canvas.paste(tile, (x0, y0))
            border_color = (239, 68, 68) if col == 2 else (75, 85, 99)
            draw.rectangle(
                (x0 - 1, y0 - 1, x0 + panel_size, y0 + panel_size),
                outline=border_color,
                width=3 if col == 2 else 1,
            )

        tx = pad * 5 + panel_size * 4
        gens = rec["gens"]
        lines = [
            f"[{rec['split']}] {rec['panel_uid']}",
            f"Blind Single : {gens['blind_single']}",
            f"Silent Page  : {gens['silent_page']}",
            f"Causal Ctx   : {gens['causal_context']}",
            f"Bidir Infill : {gens['bidirectional_infill']}",
            f"Bidir (T=0.8): {gens.get('bidirectional_infill_s2', '')}",
            f"Ground Truth : {rec['ocr_text']}",
        ]
        ty = y0
        for line in lines:
            for chunk in textwrap.wrap(line, width=76) or [""]:
                draw.text((tx, ty), chunk, fill=(228, 232, 238), font=b_font)
                ty += 16
                if ty > y0 + panel_size - 12:
                    break

    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_png.with_suffix(".json").write_text(json.dumps(records, indent=2) + "\n")
    canvas.save(out_png)
    print(f"Saved page-strip LLM qualitative preview -> {out_png}")
    return records


@tracking.tracked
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

    panel_patches: torch.Tensor | None = None
    if cfg.patch_cache is not None and not encoder_trains:
        panel_patches = load_patch_cache_tensor(cfg.patch_cache, device=device)
        print(
            f"Loaded GPU-resident patch cache from {cfg.patch_cache} "
            f"(shape={tuple(panel_patches.shape)}, dtype={panel_patches.dtype})"
        )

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

    # Reuse an existing page-context cache when the encoder is frozen; otherwise build per-run.
    reused_context = False
    if not encoder_trains and cfg.context_subdir is not None:
        candidate = cfg.processed_dir / cfg.context_subdir / "panel_emb_masked.safetensors"
        if candidate.exists():
            context_dir = cfg.context_subdir
            reused_context = True
            print(f"Reusing cached frozen page context -> {candidate.parent}")
    if not reused_context:
        context_dir = str((cfg.output_dir / "page_context").resolve())
        run_build_page_context(
            cfg.backbone_checkpoint,
            cfg.processed_dir,
            num_workers=cfg.num_workers,
            context_subdir=context_dir,
        )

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

    llm_forward: Any = llm
    if cfg.compile_model and device.type == "cuda":
        llm_forward = torch.compile(llm, dynamic=True)
        print("Enabled torch.compile(dynamic=True) on LLM forward + fused AdamW")

    use_cache = panel_patches is not None
    train_ds = PageContextDialogueDataset(
        processed_dir=cfg.processed_dir,
        split="manga_train",
        mode="train_mixed",
        sonar_scale=sonar_scale,
        seed=cfg.seed,
        skip_image=use_cache,
        context_subdir=context_dir,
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
                pin_memory=use_amp,
                persistent_workers=(cfg.num_workers > 0),
            )
        )

    pred_queue: DuplicateAwareInfoNCEQueue | None = None
    if (
        predictor is not None
        and cfg.train_predictor
        and cfg.jepa_weight > 0
        and cfg.pred_loss_mode == "queue_infonce"
    ):
        pred_queue = DuplicateAwareInfoNCEQueue(
            sonar_dim=encoder.config.sonar_dim,
            queue_size=4096,
            temperature=0.07,
        ).to(device)

    record = {
        "llm_config": asdict(llm_cfg),
        "train_config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
        "trainable_params": sum(p.numel() for p in all_trainable),
    }
    (cfg.output_dir / "config.json").write_text(json.dumps(record, indent=2) + "\n")
    run = tracking.current_run()

    cached_frozen_retrieval: dict[str, Any] | None = None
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

        if epoch > 1 and encoder_trains:
            train_ds = PageContextDialogueDataset(
                processed_dir=cfg.processed_dir,
                split="manga_train",
                mode="train_mixed",
                sonar_scale=sonar_scale,
                seed=cfg.seed,
                skip_image=False,
                context_subdir=context_dir,
            )
        loader = DataLoader(
            train_ds,
            batch_sampler=sampler,
            num_workers=min(cfg.num_workers, 4) if use_cache else cfg.num_workers,
            pin_memory=use_amp,
        )
        nlls: list[float] = []
        jepa_totals: list[float] = []
        optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(loader, desc=f"JointEpoch {epoch}/{cfg.epochs}")
        for batch_idx, batch in enumerate(pbar, start=1):
            texts = [bubble_texts[int(i)] for i in batch["bubble_idx"]]
            inputs = {k: batch[k].to(device, non_blocking=True) for k in PREFIX_KEYS}
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                if panel_patches is not None:
                    patches = panel_patches[batch["panel_idx"].to(device, non_blocking=True)]
                else:
                    images = batch["img_all_masked"].to(device, non_blocking=True)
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
                lm_loss, _ = compute_target_lm_loss(llm_forward, embeds, attention_mask, labels)
                loss = lm_loss
                if predictor is not None and cfg.train_predictor and cfg.jepa_weight > 0:
                    target_native = batch["target_sonar"].to(device, non_blocking=True).float()
                    assert projector.last_prediction is not None
                    guess_std = projector.last_prediction.float()
                    if pred_queue is not None:
                        target_std = target_native / sonar_scale
                        gids = batch["text_group_id"].to(device, non_blocking=True)
                        mse_p = F.mse_loss(guess_std, target_std)
                        nce_p, _ = pred_queue.compute_loss(guess_std, target_std, gids)
                        pred_loss = 0.5 * mse_p + 0.5 * nce_p
                    else:
                        pred_loss = (
                            1.0 - F.cosine_similarity(guess_std, target_native, dim=-1)
                        ).mean()
                    loss = loss + cfg.jepa_weight * pred_loss
            (loss / cfg.grad_accum).backward()
            nlls.append(float(lm_loss.detach().item()))

            is_opt_step = batch_idx % cfg.grad_accum == 0 or batch_idx == len(loader)
            if is_opt_step:
                # Run one full bfloat16 JEPA guardrail batch per optimizer step for stable
                # InfoNCE / SIGReg / visual-anchor batch statistics without fp32 overhead.
                if jepa_batches is not None:
                    with torch.amp.autocast(
                        device_type=device.type, dtype=torch.bfloat16, enabled=use_amp
                    ):
                        jepa_total, _ = compute_batch_losses(
                            encoder, next(jepa_batches), jepa_cfg, device
                        )
                    (cfg.jepa_weight * jepa_total).backward()
                    jepa_totals.append(float(jepa_total.detach().item()))

                grad_norm = float(torch.nn.utils.clip_grad_norm_(all_trainable, cfg.grad_clip))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % cfg.log_every == 0:
                    step_record: dict[str, Any] = {
                        "epoch": epoch,
                        "global_step": global_step,
                        "nll": float(np.mean(nlls[-cfg.log_every * cfg.grad_accum :])),
                        "grad_norm": grad_norm,
                    }
                    if jepa_totals:
                        step_record["jepa"] = float(np.mean(jepa_totals[-cfg.log_every :]))
                    with (cfg.output_dir / "step_losses.jsonl").open("a") as fh:
                        fh.write(json.dumps(step_record) + "\n")
                    tracking.log_step(run, global_step, step_record)

        encoder.eval()
        encoder_path = cfg.output_dir / "last_encoder.pt"
        if encoder_trains or epoch == 1:
            save_checkpoint(encoder_path, encoder, epoch, {}, jepa_cfg)
        if encoder_trains:
            run_build_page_context(
                encoder_path,
                cfg.processed_dir,
                num_workers=cfg.num_workers,
                context_subdir=context_dir,
            )

        val = evaluate_ppl(
            projector=projector,
            llm=llm,
            tokenizer=tokenizer,
            prompt_ids=prompt_ids,
            vision_model=None if use_cache else encoder.vision_model,
            bubble_texts=bubble_texts,
            processed_dir=cfg.processed_dir,
            context_dir=context_dir,
            splits=("manga_val", "comix_val"),
            device=device,
            batch_size=cfg.batch_size,
            num_workers=cfg.num_workers,
            max_target_tokens=cfg.max_target_tokens,
            panel_patches=panel_patches,
        )
        if encoder_trains or cached_frozen_retrieval is None:
            retrieval = evaluate_retrieval(
                encoder,
                cfg.processed_dir,
                ("manga_val", "comix_val"),
                device,
                cfg.batch_size,
                cfg.num_workers,
            )
            if not encoder_trains:
                cached_frozen_retrieval = retrieval
        else:
            retrieval = cached_frozen_retrieval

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
        cm_blind = val["comix_val"]["blind_single"]["ppl"]
        cm_infill = val["comix_val"]["bidirectional_infill"]["ppl"]
        print(
            f"[JointEpoch {epoch}/{cfg.epochs}] ({epoch_record['elapsed_sec']}s) "
            f"manga_val PPL={sel_ppl:.2f} | comix_val blind={cm_blind:.2f} infill={cm_infill:.2f} "
            f"| HOMO R@1={homo:.3f}"
        )

        payload = {
            "epoch": epoch,
            "llm_config": asdict(llm_cfg),
            "predictor_config": asdict(predictor.config) if predictor is not None else None,
            "trainable_state": extract_trainable_state_dict(projector, llm),
            "selection_ppl": sel_ppl,
            "encoder_trains": encoder_trains,
        }
        torch.save({**payload, "encoder_checkpoint": "last_encoder.pt"}, cfg.output_dir / "last.pt")
        if sel_ppl < best_ppl:
            best_ppl = sel_ppl
            save_checkpoint(cfg.output_dir / "best_encoder.pt", encoder, epoch, {}, jepa_cfg)
            torch.save({**payload, "encoder_checkpoint": "best_encoder.pt"}, best_path)

        if cfg.preview_every > 0 and (epoch % cfg.preview_every == 0 or epoch == cfg.epochs):
            generate_llm_qualitative_preview(
                projector=projector,
                llm=llm,
                tokenizer=tokenizer,
                prompt_ids=prompt_ids,
                processed_dir=cfg.processed_dir,
                out_png=cfg.output_dir / "previews" / f"ep{epoch:02d}_qualitative.png",
                epoch_label=f"Ep {epoch}",
                device=device,
                panel_patches=panel_patches,
                vision_model=None if use_cache else encoder.vision_model,
                context_subdir=context_dir,
            )

    return best_path


def run_eval_joint(
    checkpoint_path: Path,
    processed_dir: Path,
    output_dir: Path,
    splits: tuple[str, ...] = EVAL_SPLITS,
    batch_size: int = 32,
    num_workers: int = 4,
    max_target_tokens: int = 64,
    context_subdir: str | None = None,
    patch_cache: Path | None = None,
    gen_eval_count: int = 0,
    sonar_encoder_id: str = SONAR_ENCODER_ID,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    encoder_path = checkpoint_path.parent / payload["encoder_checkpoint"]
    encoder = load_checkpoint_model(encoder_path, device)
    encoder_trains = bool(payload.get("encoder_trains", True))

    llm_cfg = JepaLlmConfig(**payload["llm_config"])
    tokenizer, llm = load_frozen_llm_with_lora(llm_cfg, device=device)
    predictor = None
    if payload["predictor_config"] is not None:
        predictor = PageContextPredictor(PagePredictorConfig(**payload["predictor_config"]))
    projector = JointPrefixProjector(llm_cfg, predictor).to(device)
    load_trainable_state_dict(projector, llm, payload["trainable_state"])
    projector.eval()
    llm.eval()

    panel_patches: torch.Tensor | None = None
    if patch_cache is not None and not encoder_trains:
        panel_patches = load_patch_cache_tensor(patch_cache, device=device)

    reused_ctx = False
    if not encoder_trains and context_subdir is not None:
        candidate = processed_dir / context_subdir / "panel_emb_masked.safetensors"
        if candidate.exists():
            context_dir = context_subdir
            reused_ctx = True
    if not reused_ctx:
        context_dir = str((output_dir / "eval_page_context").resolve())
        run_build_page_context(
            encoder_path, processed_dir, num_workers=num_workers, context_subdir=context_dir
        )

    prompt_ids = tokenize_prompt(tokenizer, llm_cfg.prompt_text, device)
    bubble_rows = pq.read_table(processed_dir / "bubbles.parquet").to_pylist()
    bubble_texts = [str(r["ocr_text"]) for r in bubble_rows]
    use_cache = panel_patches is not None

    ppl = evaluate_ppl(
        projector=projector,
        llm=llm,
        tokenizer=tokenizer,
        prompt_ids=prompt_ids,
        vision_model=None if use_cache else encoder.vision_model,
        bubble_texts=bubble_texts,
        processed_dir=processed_dir,
        context_dir=context_dir,
        splits=splits,
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
        max_target_tokens=max_target_tokens,
        panel_patches=panel_patches,
    )

    # Render page-strip contextual qualitative preview showing [p-2, p-1, TARGET, p+1].
    generate_llm_page_strip_preview(
        projector=projector,
        llm=llm,
        tokenizer=tokenizer,
        prompt_ids=prompt_ids,
        processed_dir=processed_dir,
        context_dir=context_dir,
        out_png=output_dir / "eval_joint_page_strip.png",
        device=device,
        panel_patches=panel_patches,
        vision_model=None if use_cache else encoder.vision_model,
    )

    generated_samples: dict[tuple[str, str], tuple[list[int], list[str]]] = {}
    if gen_eval_count > 0:
        for split in splits:
            for mode in EVAL_CONTEXT_MODES:
                ds = PageContextDialogueDataset(
                    processed_dir=processed_dir,
                    split=split,
                    mode=mode,
                    sonar_scale=llm_cfg.sonar_scale,
                    skip_image=use_cache,
                    context_subdir=context_dir,
                )
                n_eval = min(gen_eval_count, len(ds))
                sub_bids: list[int] = []
                sub_texts: list[str] = []
                gen_bs = min(batch_size, 32)
                for start in range(0, n_eval, gen_bs):
                    items = [ds[i] for i in range(start, min(start + gen_bs, n_eval))]
                    batch: dict[str, torch.Tensor] = {}
                    for k, val in items[0].items():
                        if isinstance(val, torch.Tensor):
                            batch[k] = torch.stack([it[k] for it in items]).to(device)
                        elif isinstance(val, int):
                            batch[k] = torch.tensor(
                                [it[k] for it in items], dtype=torch.long, device=device
                            )
                    if panel_patches is not None:
                        patches = panel_patches[batch["panel_idx"]]
                    else:
                        raw_p = encoder.vision_model(
                            pixel_values=batch["img_all_masked"]
                        ).last_hidden_state
                        patches = pool_patch_tokens(raw_p, patch_pool=llm_cfg.patch_pool)
                    gen_texts = generate_dialogue_batch(
                        projector, llm, tokenizer, prompt_ids, patches, batch, do_sample=False
                    )
                    sub_bids.extend(int(it["bubble_idx"]) for it in items)
                    sub_texts.extend(gen_texts)
                generated_samples[(split, mode)] = (sub_bids, sub_texts)

    # Free LLM VRAM before encoder retrieval & SONAR round-trip scoring.
    llm.to("cpu")
    projector.to("cpu")
    panel_patches = None
    if device.type == "cuda":
        torch.cuda.empty_cache()

    retrieval = evaluate_retrieval(encoder, processed_dir, splits, device, batch_size, num_workers)

    if generated_samples:
        sonar_bank = load_file(str(processed_dir / "sonar_embeddings.safetensors"))[
            "embeddings"
        ].float()
        panel_masked, panel_unmasked, bubble_to_pidx, panel_sonar_sum = build_sonar_slice_lookup(
            processed_dir=processed_dir,
            context_dir=context_dir,
            sonar_dim=llm_cfg.sonar_dim,
            sonar_scale=float(llm_cfg.sonar_scale),
        )
        eps = 1e-8
        for split in splits:
            cloze_rows = pq.read_table(
                processed_dir / "eval" / f"cloze_{split}.parquet"
            ).to_pylist()
            cloze_by_b = {int(r["bubble_idx"]): r for r in cloze_rows}
            for mode in EVAL_CONTEXT_MODES:
                sub_bids, sub_texts = generated_samples[(split, mode)]
                gen_embs = encode_sonar_texts(
                    sub_texts, model_id=sonar_encoder_id, batch_size=128, device=device
                ).float()
                tgt_embs = sonar_bank[sub_bids]
                gen_cos = float(
                    (
                        (gen_embs * tgt_embs).sum(dim=-1)
                        / (
                            gen_embs.norm(dim=-1).clamp(min=eps)
                            * tgt_embs.norm(dim=-1).clamp(min=eps)
                        )
                    )
                    .mean()
                    .item()
                )
                dist_10 = [cloze_by_b[b_id]["distractors_10"] for b_id in sub_bids]
                cloze_10 = evaluate_cloze_retrieval(
                    gen_embs, sonar_bank, sub_bids, dist_10, metric="cosine"
                )
                cloze_10_l2 = evaluate_cloze_retrieval(
                    gen_embs, sonar_bank, sub_bids, dist_10, metric="l2"
                )
                p_idxs = torch.tensor([bubble_to_pidx[b_id] for b_id in sub_bids], dtype=torch.long)
                e_base = panel_masked[p_idxs] + (panel_sonar_sum[p_idxs] - tgt_embs)
                e_pred_u = e_base + gen_embs
                e_u = panel_unmasked[p_idxs]
                hrt_cos = float(
                    (
                        (e_pred_u * e_u).sum(dim=-1)
                        / (e_pred_u.norm(dim=-1).clamp(min=eps) * e_u.norm(dim=-1).clamp(min=eps))
                    )
                    .mean()
                    .item()
                )
                hrt_base = float(
                    (
                        (e_base * e_u).sum(dim=-1)
                        / (e_base.norm(dim=-1).clamp(min=eps) * e_u.norm(dim=-1).clamp(min=eps))
                    )
                    .mean()
                    .item()
                )
                ppl[split][mode].update(
                    {
                        "gen_eval_count": len(sub_bids),
                        "gen_sonar_cosine": gen_cos,
                        "gen_cloze_1in10": cloze_10,
                        "gen_cloze_1in10_l2": cloze_10_l2,
                        "homo_roundtrip_cos": hrt_cos,
                        "homo_roundtrip_delta": hrt_cos - hrt_base,
                    }
                )
                print(
                    f"  SONAR-check [{split:10s} | {mode:20s}] "
                    f"cos={gen_cos:.3f} R@1(10)={cloze_10['recall_at_1']:.3f} "
                    f"L2@1(10)={cloze_10_l2['recall_at_1']:.3f} "
                    f"homoRT={hrt_cos:.3f}({hrt_cos - hrt_base:+.3f})"
                )

    metrics = {
        "checkpoint": str(checkpoint_path),
        "ppl": ppl,
        "retrieval": retrieval,
    }
    (output_dir / "eval_joint_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics
