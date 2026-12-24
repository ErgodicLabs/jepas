import json
import math
import random
import textwrap
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Sampler
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from cd_jepa import tracking
from cd_jepa.build_eval import EVAL_SPLITS, evaluate_cloze_retrieval
from cd_jepa.encode_targets import SONAR_ENCODER_ID, encode_sonar_texts
from cd_jepa.evaluate import load_checkpoint_model
from cd_jepa.infer import load_bubble_font
from cd_jepa.llm_decoder import (
    DEFAULT_LLM_MODEL_ID,
    JepaLlmConfig,
    JepaPrefixProjector,
    extract_trainable_state_dict,
    inject_lora_adapters,
    load_trainable_state_dict,
)
from cd_jepa.masking import mask_panel_boxes
from cd_jepa.page_context import EVAL_CONTEXT_MODES, PageContextDialogueDataset, pool_patch_tokens
from cd_jepa.train import seed_everything
from cd_jepa.train_flow import build_panel_other_sonar_lookup, load_patch_cache_tensor


@dataclass
class LlmTrainConfig:
    processed_dir: Path
    backbone_checkpoint: Path
    output_dir: Path
    patch_cache: Path | None = None
    patch_pool: int = 2
    llm_model_id: str = DEFAULT_LLM_MODEL_ID
    resume_from: Path | None = None
    epochs: int = 4
    batch_size: int = 64
    grad_accum: int = 2
    num_workers: int = 4
    lr_projector: float = 3e-4
    lr_lora: float = 1e-4
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    max_target_tokens: int = 64
    bridge_dim: int = 512
    num_visual_queries: int = 16
    resampler_layers: int = 2
    resampler_heads: int = 8
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_dropout: float = 0.05
    dropout: float = 0.1
    grad_checkpoint: bool = True
    compile_model: bool = False
    length_bucket: bool = True
    preview_every: int = 1
    seed: int = 42
    log_every: int = 50


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Shuffled mega-bucket sampler grouping similar-length dialogues to minimize padding."""

    def __init__(
        self,
        lengths: list[int],
        batch_size: int,
        mega_mult: int = 32,
        drop_last: bool = True,
        seed: int = 42,
    ) -> None:
        self.lengths = lengths
        self.batch_size = batch_size
        self.mega_mult = mega_mult
        self.drop_last = drop_last
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.lengths) // self.batch_size
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        indices = list(range(len(self.lengths)))
        rng.shuffle(indices)

        mega_size = self.batch_size * self.mega_mult
        batches: list[list[int]] = []
        for start in range(0, len(indices), mega_size):
            chunk = indices[start : start + mega_size]
            chunk.sort(key=lambda idx: self.lengths[idx])
            for b_start in range(0, len(chunk), self.batch_size):
                batch = chunk[b_start : b_start + self.batch_size]
                if len(batch) == self.batch_size or not self.drop_last:
                    batches.append(batch)

        rng.shuffle(batches)
        return iter(batches)


def resolve_llm_hidden_size(llm: Any) -> int:
    text_cfg = getattr(llm.config, "text_config", llm.config)
    hidden = getattr(text_cfg, "hidden_size", None)
    if hidden is not None:
        return int(hidden)
    return int(llm.get_input_embeddings().weight.shape[-1])


def load_frozen_llm_with_lora(
    cfg: JepaLlmConfig,
    device: torch.device,
    grad_checkpoint: bool = False,
) -> tuple[Any, Any]:
    tokenizer = AutoTokenizer.from_pretrained(cfg.llm_model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    llm = AutoModelForCausalLM.from_pretrained(cfg.llm_model_id, dtype=dtype)
    for p in llm.parameters():
        p.requires_grad_(False)
    llm.to(device)
    replaced = inject_lora_adapters(
        llm,
        rank=cfg.lora_rank,
        alpha=cfg.lora_alpha,
        dropout=cfg.lora_dropout,
    )
    if grad_checkpoint:
        llm.config.use_cache = False
        text_cfg = getattr(llm.config, "text_config", None)
        if text_cfg is not None:
            text_cfg.use_cache = False
        llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        llm.enable_input_require_grads()
    print(
        f"Loaded {cfg.llm_model_id} (dtype={dtype}, grad_ckpt={grad_checkpoint}) "
        f"with {replaced} LoRA layers (r={cfg.lora_rank})"
    )
    return tokenizer, llm


def compute_target_lm_loss(
    llm: Any,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor,
    target_labels: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    """Compute causal LM cross-entropy strictly on the trailing target dialogue tokens."""
    tgt_len = int(target_labels.shape[1])
    out = llm(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        use_cache=False,
        logits_to_keep=tgt_len + 1,
    )
    shift_logits = out.logits[:, :-1, :].contiguous()
    loss = F.cross_entropy(
        shift_logits.float().view(-1, shift_logits.size(-1)),
        target_labels.view(-1),
        ignore_index=-100,
    )
    valid_tokens = int((target_labels != -100).sum().item())
    return loss, valid_tokens


def build_lm_inputs(
    prefix_embeds: torch.Tensor,
    prefix_mask: torch.Tensor,
    prompt_ids: torch.Tensor,
    target_texts: list[str],
    tokenizer: Any,
    embed_tokens: torch.nn.Module,
    max_target_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assemble [JEPA prefix | prompt | dialogue + EOS] inputs and target-only causal labels."""
    batch_size = prefix_embeds.shape[0]
    device = prefix_embeds.device
    eos_id = int(tokenizer.eos_token_id)
    pad_id = int(tokenizer.pad_token_id)

    encoded_targets: list[list[int]] = []
    max_len = 1
    for text in target_texts:
        toks = tokenizer.encode(text, add_special_tokens=False)[: max_target_tokens - 1]
        toks = toks + [eos_id]
        encoded_targets.append(toks)
        max_len = max(max_len, len(toks))

    # Pad to a multiple of 8 for Tensor Core alignment and minimal torch.compile shape churn.
    padded_len = min(max_target_tokens, ((max_len + 7) // 8) * 8)

    target_ids = torch.full((batch_size, padded_len), pad_id, dtype=torch.long, device=device)
    target_mask = torch.zeros((batch_size, padded_len), dtype=torch.bool, device=device)
    target_labels = torch.full((batch_size, padded_len), -100, dtype=torch.long, device=device)
    for i, toks in enumerate(encoded_targets):
        n = len(toks)
        t_tensor = torch.tensor(toks, dtype=torch.long, device=device)
        target_ids[i, :n] = t_tensor
        target_mask[i, :n] = True
        target_labels[i, :n] = t_tensor

    prompt_batch = prompt_ids.unsqueeze(0).expand(batch_size, -1)
    prompt_mask = torch.ones_like(prompt_batch, dtype=torch.bool)
    prompt_embeds = embed_tokens(prompt_batch)
    target_embeds = embed_tokens(target_ids)

    inputs_embeds = torch.cat(
        [prefix_embeds.to(dtype=prompt_embeds.dtype), prompt_embeds, target_embeds], dim=1
    )
    attention_mask = torch.cat([prefix_mask, prompt_mask, target_mask], dim=1).long()
    return inputs_embeds, attention_mask, target_labels


@torch.no_grad()
def generate_dialogue_batch(
    projector: JepaPrefixProjector,
    llm: Any,
    tokenizer: Any,
    prompt_ids: torch.Tensor,
    patches: torch.Tensor,
    batch: dict[str, torch.Tensor],
    max_new_tokens: int = 48,
    do_sample: bool = True,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> list[str]:
    """Generate dialogue completions conditioned on JEPA prefix tokens."""
    device = patches.device
    use_amp = device.type == "cuda"
    embed_tokens = llm.get_input_embeddings()

    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
        prefix_embeds, prefix_mask = projector(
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
        prompt_embeds = embed_tokens(prompt_ids.unsqueeze(0).expand(patches.shape[0], -1))
        prompt_mask = torch.ones(
            (patches.shape[0], prompt_ids.shape[0]), dtype=torch.bool, device=device
        )
        inputs_embeds = torch.cat(
            [prefix_embeds.to(dtype=prompt_embeds.dtype), prompt_embeds], dim=1
        )
        attention_mask = torch.cat([prefix_mask, prompt_mask], dim=1).long()

        gen_kwargs: dict[str, Any] = {
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "repetition_penalty": 1.12,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p

        out_ids = llm.generate(**gen_kwargs)

    decoded = tokenizer.batch_decode(out_ids, skip_special_tokens=True)
    return [text.strip().replace("\n", " ") for text in decoded]


@torch.no_grad()
def evaluate_llm_mode_ppl(
    projector: JepaPrefixProjector,
    llm: Any,
    tokenizer: Any,
    prompt_ids: torch.Tensor,
    processed_dir: Path,
    split: str,
    mode: str,
    device: torch.device,
    bubble_texts: list[str],
    panel_patches: torch.Tensor | None = None,
    vision_model: torch.nn.Module | None = None,
    batch_size: int = 64,
    num_workers: int = 4,
    max_target_tokens: int = 64,
    context_subdir: str = "page_context",
) -> dict[str, float]:
    projector.eval()
    llm.eval()
    use_cache = panel_patches is not None
    ds = PageContextDialogueDataset(
        processed_dir=processed_dir,
        split=split,
        mode=mode,
        sonar_scale=projector.config.sonar_scale,
        skip_image=use_cache,
        context_subdir=context_subdir,
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0 if use_cache else num_workers,
        pin_memory=(device.type == "cuda"),
    )
    embed_tokens = llm.get_input_embeddings()
    use_amp = device.type == "cuda"
    total_nll = 0.0
    total_tokens = 0

    for batch in tqdm(loader, desc=f"EvalLLM {split} [{mode}]", leave=False):
        b_ids = [int(x) for x in batch["bubble_idx"].tolist()]
        texts = [bubble_texts[b_id] for b_id in b_ids]
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            if panel_patches is not None:
                patches = panel_patches[batch["panel_idx"].to(device, non_blocking=True)]
            else:
                if vision_model is None:
                    raise ValueError("vision_model is required when panel_patches is None")
                raw_p = vision_model(
                    pixel_values=batch["img_all_masked"].to(device, non_blocking=True)
                ).last_hidden_state
                patches = pool_patch_tokens(raw_p, patch_pool=projector.config.patch_pool)
            prefix_embeds, prefix_mask = projector(
                patch_tokens=patches,
                box_norm=batch["box_norm"].to(device, non_blocking=True),
                ctx_panel_embs=batch["ctx_panel_embs"].to(device, non_blocking=True),
                ctx_panel_rel_pos=batch["ctx_panel_rel_pos"].to(device, non_blocking=True),
                ctx_panel_state=batch["ctx_panel_state"].to(device, non_blocking=True),
                ctx_panel_valid=batch["ctx_panel_valid"].to(device, non_blocking=True),
                sib_sonar_embs=batch["sib_sonar_embs"].to(device, non_blocking=True),
                sib_boxes=batch["sib_boxes"].to(device, non_blocking=True),
                sib_rel_order=batch["sib_rel_order"].to(device, non_blocking=True),
                sib_valid=batch["sib_valid"].to(device, non_blocking=True),
            )
            inputs_embeds, attention_mask, target_labels = build_lm_inputs(
                prefix_embeds=prefix_embeds,
                prefix_mask=prefix_mask,
                prompt_ids=prompt_ids,
                target_texts=texts,
                tokenizer=tokenizer,
                embed_tokens=embed_tokens,
                max_target_tokens=max_target_tokens,
            )
            loss_val, valid_toks = compute_target_lm_loss(
                llm=llm,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                target_labels=target_labels,
            )
            total_nll += float(loss_val.item()) * valid_toks
            total_tokens += valid_toks

    mean_nll = total_nll / max(total_tokens, 1)
    return {
        "nll": mean_nll,
        "ppl": math.exp(min(mean_nll, 20.0)),
        "num_tokens": float(total_tokens),
        "num_bubbles": float(len(ds)),
    }


def render_llm_qualitative_grid(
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
        "v6 VL-JEPA (Homomorphic CD-JEPA Encoder -> LoRA LLM Decoder, No Text Pictured)",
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


@torch.no_grad()
def generate_llm_qualitative_preview(
    projector: JepaPrefixProjector,
    llm: Any,
    tokenizer: Any,
    prompt_ids: torch.Tensor,
    processed_dir: Path,
    out_png: Path,
    epoch_label: str,
    device: torch.device,
    panel_patches: torch.Tensor | None = None,
    vision_model: torch.nn.Module | None = None,
    context_subdir: str = "page_context",
) -> list[dict[str, Any]]:
    projector.eval()
    llm.eval()
    qual_spec = json.loads((processed_dir / "eval" / "qualitative_test.json").read_text())
    qual_items = [(sp, int(b)) for sp in ("manga_test", "comix_test") for b in qual_spec[sp][:4]]
    use_cache = panel_patches is not None

    gens_by_key: dict[tuple[str, int, str, str], str] = {}
    for mode in EVAL_CONTEXT_MODES:
        for sp in ("manga_test", "comix_test"):
            ds = PageContextDialogueDataset(
                processed_dir=processed_dir,
                split=sp,
                mode=mode,
                sonar_scale=projector.config.sonar_scale,
                skip_image=use_cache,
                context_subdir=context_subdir,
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

            if panel_patches is not None:
                patches = panel_patches[batch["panel_idx"]]
            else:
                if vision_model is None:
                    raise ValueError("vision_model is required when panel_patches is None")
                raw_p = vision_model(pixel_values=batch["img_all_masked"]).last_hidden_state
                patches = pool_patch_tokens(raw_p, patch_pool=projector.config.patch_pool)

            torch.manual_seed(143)
            s1_texts = generate_dialogue_batch(
                projector, llm, tokenizer, prompt_ids, patches, batch, do_sample=True
            )
            for i, b_id in enumerate(sp_bids):
                gens_by_key[(sp, b_id, mode, "s1")] = s1_texts[i]

            if mode in ("blind_single", "bidirectional_infill"):
                torch.manual_seed(244)
                s2_texts = generate_dialogue_batch(
                    projector, llm, tokenizer, prompt_ids, patches, batch, do_sample=True
                )
                for i, b_id in enumerate(sp_bids):
                    gens_by_key[(sp, b_id, mode, "s2")] = s2_texts[i]

    panel_rows = pq.read_table(processed_dir / "panels.parquet").to_pylist()
    bubble_rows = pq.read_table(processed_dir / "bubbles.parquet").to_pylist()
    panel_by_uid = {str(r["panel_uid"]): r for r in panel_rows}

    records: list[dict[str, Any]] = []
    for sp, b_id in qual_items:
        row = bubble_rows[b_id]
        uid_str = str(row["bubble_uid"])
        records.append(
            {
                "split": sp,
                "bubble_idx": b_id,
                "bubble_uid": f"{uid_str} ({epoch_label})",
                "panel_uid": row["panel_uid"],
                "bbox_norm": row["bbox_norm"],
                "ocr_text": row["ocr_text"],
                "blind_single_s1": gens_by_key[(sp, b_id, "blind_single", "s1")],
                "blind_single_s2": gens_by_key[(sp, b_id, "blind_single", "s2")],
                "silent_page_s1": gens_by_key[(sp, b_id, "silent_page", "s1")],
                "causal_context_s1": gens_by_key[(sp, b_id, "causal_context", "s1")],
                "bidirectional_infill_s1": gens_by_key[(sp, b_id, "bidirectional_infill", "s1")],
                "bidirectional_infill_s2": gens_by_key[(sp, b_id, "bidirectional_infill", "s2")],
            }
        )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_png.with_suffix(".json").write_text(json.dumps(records, indent=2) + "\n")
    render_llm_qualitative_grid(processed_dir, records, panel_by_uid, out_png)
    print(f"Saved LLM qualitative preview ({epoch_label}) -> {out_png}")
    return records


def run_train_llm(cfg: LlmTrainConfig) -> Path:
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

    init_llm_cfg = JepaLlmConfig(
        llm_model_id=cfg.llm_model_id,
        vision_dim=vision_dim,
        sonar_dim=sonar_dim,
        bridge_dim=cfg.bridge_dim,
        num_visual_queries=cfg.num_visual_queries,
        resampler_layers=cfg.resampler_layers,
        resampler_heads=cfg.resampler_heads,
        dropout=cfg.dropout,
        sonar_scale=sonar_scale,
        patch_pool=cfg.patch_pool,
        lora_rank=cfg.lora_rank,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
    )
    tokenizer, llm = load_frozen_llm_with_lora(
        init_llm_cfg, device=device, grad_checkpoint=cfg.grad_checkpoint
    )
    llm_dim = resolve_llm_hidden_size(llm)
    llm_cfg = JepaLlmConfig(**{**asdict(init_llm_cfg), "llm_dim": llm_dim})
    projector = JepaPrefixProjector(llm_cfg).to(device)

    start_epoch = 0
    best_ppl = float("inf")
    if cfg.resume_from is not None:
        res_payload = torch.load(cfg.resume_from, map_location="cpu", weights_only=False)
        load_trainable_state_dict(projector, llm, res_payload["trainable_state"])
        start_epoch = int(res_payload.get("epoch", 0))
        best_ppl = float(res_payload.get("selection_ppl", float("inf")))
        print(f"Resumed v6 projector+LoRA from {cfg.resume_from} (start_epoch={start_epoch})")

    prompt_ids = torch.tensor(
        tokenizer.encode(llm_cfg.prompt_text, add_special_tokens=False),
        dtype=torch.long,
        device=device,
    )
    bubble_rows = pq.read_table(cfg.processed_dir / "bubbles.parquet").to_pylist()
    bubble_texts = [str(r["ocr_text"]) for r in bubble_rows]

    use_cache = panel_patches is not None
    train_ds = PageContextDialogueDataset(
        processed_dir=cfg.processed_dir,
        split="manga_train",
        mode="train_mixed",
        sonar_scale=sonar_scale,
        seed=cfg.seed,
        skip_image=use_cache,
    )
    if cfg.length_bucket:
        train_lengths = [
            min(
                cfg.max_target_tokens,
                len(tokenizer.encode(bubble_texts[b_idx], add_special_tokens=False)) + 1,
            )
            for b_idx in train_ds.split_bubble_indices
        ]
        batch_sampler = LengthBucketBatchSampler(
            lengths=train_lengths,
            batch_size=cfg.batch_size,
            drop_last=True,
            seed=cfg.seed,
        )
        train_loader = DataLoader(
            train_ds,
            batch_sampler=batch_sampler,
            num_workers=min(cfg.num_workers, 4) if use_cache else cfg.num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(cfg.num_workers > 0),
        )
        print(
            f"Enabled length-bucketed batching "
            f"(median_toks={int(np.median(train_lengths))}, mean_toks={np.mean(train_lengths):.1f})"
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=min(cfg.num_workers, 4) if use_cache else cfg.num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(cfg.num_workers > 0),
            drop_last=True,
        )

    lora_params = [p for p in llm.parameters() if p.requires_grad]
    proj_params = list(projector.parameters())
    n_proj = sum(p.numel() for p in proj_params)
    n_lora = sum(p.numel() for p in lora_params)
    print(f"Trainable v6 params: projector={n_proj:,}, lora={n_lora:,}, total={n_proj + n_lora:,}")

    optimizer = torch.optim.AdamW(
        [
            {"params": proj_params, "lr": cfg.lr_projector},
            {"params": lora_params, "lr": cfg.lr_lora},
        ],
        weight_decay=cfg.weight_decay,
        fused=(device.type == "cuda"),
    )

    llm_forward: Any = llm
    if cfg.compile_model and device.type == "cuda":
        llm_forward = torch.compile(llm, dynamic=True)
        print("Enabled torch.compile(dynamic=True) on LLM forward + fused AdamW")
    steps_per_epoch = max(len(train_loader) // max(cfg.grad_accum, 1), 1)
    total_opt_steps = max(cfg.epochs * steps_per_epoch, 1)
    warmup_steps = max(int(0.05 * total_opt_steps), 1)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(total_opt_steps - warmup_steps, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    (cfg.output_dir / "config.json").write_text(
        json.dumps(
            {
                "llm_config": asdict(llm_cfg),
                "train_config": {
                    k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()
                },
                "train_bubbles": len(train_ds),
                "projector_params": n_proj,
                "lora_params": n_lora,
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
    embed_tokens = llm.get_input_embeddings()
    all_trainable = proj_params + lora_params

    global_step = 0
    end_epoch = start_epoch + cfg.epochs
    for epoch in range(start_epoch + 1, end_epoch + 1):
        t0 = time.time()
        projector.train()
        llm.train()
        running_loss: list[float] = []
        running_gn: list[float] = []
        win_loss: list[float] = []
        win_gn: list[float] = []
        optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(train_loader, desc=f"LlmEpoch {epoch}/{end_epoch}")
        for batch_idx, batch in enumerate(pbar, start=1):
            b_ids = [int(x) for x in batch["bubble_idx"].tolist()]
            texts = [bubble_texts[b_id] for b_id in b_ids]
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                if panel_patches is not None:
                    patches = panel_patches[batch["panel_idx"].to(device, non_blocking=True)]
                else:
                    if vision_model is None:
                        raise ValueError("vision_model is required when panel_patches is None")
                    with torch.no_grad():
                        raw_p = vision_model(
                            pixel_values=batch["img_all_masked"].to(device, non_blocking=True)
                        ).last_hidden_state
                        patches = pool_patch_tokens(raw_p, patch_pool=cfg.patch_pool)
                prefix_embeds, prefix_mask = projector(
                    patch_tokens=patches,
                    box_norm=batch["box_norm"].to(device, non_blocking=True),
                    ctx_panel_embs=batch["ctx_panel_embs"].to(device, non_blocking=True),
                    ctx_panel_rel_pos=batch["ctx_panel_rel_pos"].to(device, non_blocking=True),
                    ctx_panel_state=batch["ctx_panel_state"].to(device, non_blocking=True),
                    ctx_panel_valid=batch["ctx_panel_valid"].to(device, non_blocking=True),
                    sib_sonar_embs=batch["sib_sonar_embs"].to(device, non_blocking=True),
                    sib_boxes=batch["sib_boxes"].to(device, non_blocking=True),
                    sib_rel_order=batch["sib_rel_order"].to(device, non_blocking=True),
                    sib_valid=batch["sib_valid"].to(device, non_blocking=True),
                )
                inputs_embeds, attention_mask, target_labels = build_lm_inputs(
                    prefix_embeds=prefix_embeds,
                    prefix_mask=prefix_mask,
                    prompt_ids=prompt_ids,
                    target_texts=texts,
                    tokenizer=tokenizer,
                    embed_tokens=embed_tokens,
                    max_target_tokens=cfg.max_target_tokens,
                )
                step_loss, _ = compute_target_lm_loss(
                    llm=llm_forward,
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    target_labels=target_labels,
                )
                loss = step_loss / float(cfg.grad_accum)

            loss.backward()
            raw_loss = float(step_loss.detach().item())
            running_loss.append(raw_loss)
            win_loss.append(raw_loss)

            if batch_idx % cfg.grad_accum == 0 or batch_idx == len(train_loader):
                global_step += 1
                gn = float(torch.nn.utils.clip_grad_norm_(all_trainable, cfg.grad_clip).item())
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                running_gn.append(gn)
                win_gn.append(gn)

                if global_step % cfg.log_every == 0:
                    avg_l = float(np.mean(win_loss))
                    avg_g = float(np.mean(win_gn))
                    step_record = {
                        "epoch": epoch,
                        "global_step": global_step,
                        "nll": avg_l,
                        "ppl": math.exp(min(avg_l, 20.0)),
                        "grad_norm": avg_g,
                    }
                    with step_losses_path.open("a") as f:
                        f.write(json.dumps(step_record) + "\n")
                    tracking.log_step(run, global_step, step_record)
                    pbar.set_postfix(
                        nll=f"{avg_l:.3f}",
                        ppl=f"{math.exp(min(avg_l, 20.0)):.1f}",
                        gn=f"{avg_g:.2f}",
                    )
                    win_loss.clear()
                    win_gn.clear()

        val_metrics: dict[str, dict[str, Any]] = {}
        for sp in ("manga_val", "comix_val"):
            val_metrics[sp] = {}
            for mode in EVAL_CONTEXT_MODES:
                val_metrics[sp][mode] = evaluate_llm_mode_ppl(
                    projector=projector,
                    llm=llm,
                    tokenizer=tokenizer,
                    prompt_ids=prompt_ids,
                    processed_dir=cfg.processed_dir,
                    split=sp,
                    mode=mode,
                    device=device,
                    bubble_texts=bubble_texts,
                    panel_patches=panel_patches,
                    vision_model=vision_model,
                    batch_size=cfg.batch_size,
                    num_workers=cfg.num_workers,
                    max_target_tokens=cfg.max_target_tokens,
                )

        mv = val_metrics["manga_val"]
        sel_ppl = float(
            np.mean(
                [mv[m]["ppl"] for m in ("silent_page", "causal_context", "bidirectional_infill")]
            )
        )
        train_nll = float(np.mean(running_loss))
        epoch_record: dict[str, Any] = {
            "epoch": epoch,
            "elapsed_sec": round(time.time() - t0, 1),
            "train": {
                "nll": train_nll,
                "ppl": math.exp(min(train_nll, 20.0)),
                "grad_norm": float(np.mean(running_gn)) if running_gn else 0.0,
            },
            "val": val_metrics,
            "selection_ppl": sel_ppl,
        }
        with metrics_path.open("a") as f:
            f.write(json.dumps(epoch_record) + "\n")
        tracking.log_epoch(run, epoch, epoch_record)

        cv = val_metrics["comix_val"]
        print(
            f"[LlmEpoch {epoch}/{end_epoch}] ({epoch_record['elapsed_sec']}s) "
            f"train_nll={train_nll:.3f} | "
            f"manga_val PPL blind={mv['blind_single']['ppl']:.2f} "
            f"silent={mv['silent_page']['ppl']:.2f} "
            f"causal={mv['causal_context']['ppl']:.2f} "
            f"bidir={mv['bidirectional_infill']['ppl']:.2f} | "
            f"comix_val PPL blind={cv['blind_single']['ppl']:.2f} "
            f"bidir={cv['bidirectional_infill']['ppl']:.2f}"
        )

        ckpt_payload = {
            "epoch": epoch,
            "llm_config": asdict(llm_cfg),
            "backbone_checkpoint": str(cfg.backbone_checkpoint),
            "trainable_state": extract_trainable_state_dict(projector, llm),
            "selection_ppl": sel_ppl,
        }
        torch.save(ckpt_payload, last_path)
        if sel_ppl < best_ppl:
            best_ppl = sel_ppl
            torch.save(ckpt_payload, best_path)

        if cfg.preview_every > 0 and (epoch % cfg.preview_every == 0 or epoch == end_epoch):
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
                vision_model=vision_model,
            )

    tracking.finish(run)
    return best_path


def run_eval_llm(
    checkpoint_path: Path,
    processed_dir: Path,
    output_dir: Path,
    splits: tuple[str, ...] = EVAL_SPLITS,
    patch_cache: Path | None = None,
    batch_size: int = 64,
    num_workers: int = 4,
    gen_eval_count: int = 256,
    sonar_encoder_id: str = SONAR_ENCODER_ID,
    seed: int = 42,
) -> dict[str, Any]:
    seed_everything(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    llm_cfg = JepaLlmConfig(**payload["llm_config"])
    tokenizer, llm = load_frozen_llm_with_lora(llm_cfg, device=device)
    projector = JepaPrefixProjector(llm_cfg).to(device)
    load_trainable_state_dict(projector, llm, payload["trainable_state"])
    projector.eval()
    llm.eval()

    resolved_cache = patch_cache
    if resolved_cache is None:
        candidate = (
            processed_dir / "page_context" / f"panel_patches_p{llm_cfg.patch_pool}.safetensors"
        )
        if candidate.exists():
            resolved_cache = candidate

    panel_patches: torch.Tensor | None = None
    vision_model: torch.nn.Module | None = None
    if resolved_cache is not None:
        panel_patches = load_patch_cache_tensor(resolved_cache, device=device)
    else:
        backbone_model = load_checkpoint_model(Path(payload["backbone_checkpoint"]), device)
        vision_model = backbone_model.vision_model
        vision_model.eval()

    prompt_ids = torch.tensor(
        tokenizer.encode(llm_cfg.prompt_text, add_special_tokens=False),
        dtype=torch.long,
        device=device,
    )
    bubble_rows = pq.read_table(processed_dir / "bubbles.parquet").to_pylist()
    bubble_texts = [str(r["ocr_text"]) for r in bubble_rows]

    splits_metrics: dict[str, dict[str, Any]] = {}
    all_metrics: dict[str, Any] = {
        "checkpoint": str(checkpoint_path),
        "backbone_checkpoint": str(payload["backbone_checkpoint"]),
        "llm_config": asdict(llm_cfg),
        "splits": splits_metrics,
    }

    # First evaluate perplexity across all 4 splits x 4 modes and generate sample texts on a subset.
    generated_samples: dict[tuple[str, str], tuple[list[int], list[str]]] = {}
    use_cache = panel_patches is not None
    for split in splits:
        splits_metrics[split] = {}
        for mode in EVAL_CONTEXT_MODES:
            ppl_m = evaluate_llm_mode_ppl(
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
            )
            splits_metrics[split][mode] = ppl_m
            print(f"[{split:10s} | {mode:20s}] nll={ppl_m['nll']:.3f} ppl={ppl_m['ppl']:.2f}")

            # Generate greedy dialogue completions on first gen_eval_count bubbles for SONAR check.
            ds = PageContextDialogueDataset(
                processed_dir=processed_dir,
                split=split,
                mode=mode,
                sonar_scale=llm_cfg.sonar_scale,
                skip_image=use_cache,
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
                    if vision_model is None:
                        raise ValueError("vision_model is required when panel_patches is None")
                    raw_p = vision_model(pixel_values=batch["img_all_masked"]).last_hidden_state
                    patches = pool_patch_tokens(raw_p, patch_pool=llm_cfg.patch_pool)
                gen_texts = generate_dialogue_batch(
                    projector, llm, tokenizer, prompt_ids, patches, batch, do_sample=False
                )
                sub_bids.extend(int(it["bubble_idx"]) for it in items)
                sub_texts.extend(gen_texts)
            generated_samples[(split, mode)] = (sub_bids, sub_texts)

    # Render final qualitative grid before freeing LLM VRAM to run SONAR encoder check.
    generate_llm_qualitative_preview(
        projector=projector,
        llm=llm,
        tokenizer=tokenizer,
        prompt_ids=prompt_ids,
        processed_dir=processed_dir,
        out_png=output_dir / "eval_llm_qualitative.png",
        epoch_label="Best",
        device=device,
        panel_patches=panel_patches,
        vision_model=vision_model,
    )

    # Free LLM from GPU and score generated texts in frozen SONAR space + homomorphic round-trip.
    llm.to("cpu")
    projector.to("cpu")
    if vision_model is not None:
        vision_model.to("cpu")
    panel_patches = None
    if device.type == "cuda":
        torch.cuda.empty_cache()

    sonar_bank = load_file(str(processed_dir / "sonar_embeddings.safetensors"))[
        "embeddings"
    ].float()
    panel_masked, panel_unmasked, bubble_to_pidx, panel_sonar_sum = build_panel_other_sonar_lookup(
        processed_dir, sonar_scale=float(llm_cfg.sonar_scale)
    )
    eps = 1e-8

    for split in splits:
        cloze_rows = pq.read_table(processed_dir / "eval" / f"cloze_{split}.parquet").to_pylist()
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
                    / (gen_embs.norm(dim=-1).clamp(min=eps) * tgt_embs.norm(dim=-1).clamp(min=eps))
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

            splits_metrics[split][mode].update(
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

    (output_dir / "eval_llm_metrics.json").write_text(json.dumps(all_metrics, indent=2) + "\n")
    return all_metrics
