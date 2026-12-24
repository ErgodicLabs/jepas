import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from cd_jepa.dataset import SIGLIP2_IMAGE_SIZE, image_to_siglip_tensor, normalize_dialogue_key
from cd_jepa.evaluate import load_checkpoint_model
from cd_jepa.masking import mask_panel_boxes

MAX_CTX_PANELS = 8
MAX_SIB_BUBBLES = 6
MAX_PANEL_REL_OFFSET = 8
MAX_SIB_REL_OFFSET = 6

PANEL_STATE_PAD = 0
PANEL_STATE_MASKED = 1
PANEL_STATE_UNMASKED = 2

EVAL_CONTEXT_MODES = (
    "blind_single",
    "silent_page",
    "causal_context",
    "bidirectional_infill",
)


def parse_panel_order(panel_uid: str) -> int:
    suffix = panel_uid.rsplit("_p", 1)[-1]
    return int(suffix)


def build_page_index_rows(panel_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    panels_by_page: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    for p_idx, row in enumerate(panel_rows):
        key = (str(row["split"]), str(row["page_id"]))
        panels_by_page[key].append((parse_panel_order(str(row["panel_uid"])), p_idx))

    page_members: dict[tuple[str, str], list[int]] = {}
    for key, items in panels_by_page.items():
        items.sort(key=lambda pair: (pair[0], pair[1]))
        page_members[key] = [p_idx for _, p_idx in items]

    index_rows: list[dict[str, Any]] = []
    for p_idx, row in enumerate(panel_rows):
        key = (str(row["split"]), str(row["page_id"]))
        ordered = page_members[key]
        pos = ordered.index(p_idx)
        index_rows.append(
            {
                "panel_idx": p_idx,
                "panel_uid": str(row["panel_uid"]),
                "split": str(row["split"]),
                "page_id": str(row["page_id"]),
                "panel_pos_in_page": pos,
                "page_panel_indices": ordered,
            }
        )
    return index_rows


class PanelPairEncodeDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        processed_dir: Path,
        panel_rows: list[dict[str, Any]],
        image_size: int = SIGLIP2_IMAGE_SIZE,
        pad_frac: float = 0.08,
    ) -> None:
        self.processed_dir = processed_dir
        self.panel_rows = panel_rows
        self.image_size = image_size
        self.pad_frac = pad_frac

    def __len__(self) -> int:
        return len(self.panel_rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.panel_rows[idx]
        image = Image.open(self.processed_dir / row["image_path"]).convert("RGB")
        masked = mask_panel_boxes(image, row["all_text_boxes"], pad_frac=self.pad_frac)
        return {
            "img_unmasked": image_to_siglip_tensor(image, self.image_size),
            "img_masked": image_to_siglip_tensor(masked, self.image_size),
        }


def run_build_page_context(
    checkpoint_path: Path,
    processed_dir: Path,
    batch_size: int = 64,
    num_workers: int = 8,
    pad_frac: float = 0.08,
    context_subdir: str = "page_context",
) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_checkpoint_model(checkpoint_path, device)
    panel_rows = pq.read_table(processed_dir / "panels.parquet").to_pylist()

    out_dir = processed_dir / context_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    index_rows = build_page_index_rows(panel_rows)
    pq.write_table(pa.Table.from_pylist(index_rows), out_dir / "page_index.parquet")

    dataset = PanelPairEncodeDataset(
        processed_dir=processed_dir,
        panel_rows=panel_rows,
        pad_frac=pad_frac,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    unmasked_chunks: list[torch.Tensor] = []
    masked_chunks: list[torch.Tensor] = []
    use_amp = device.type == "cuda"
    with torch.inference_mode():
        for batch in tqdm(loader, desc="Caching CD-JEPA page panel embeddings"):
            img_u = batch["img_unmasked"].to(device, non_blocking=True)
            img_m = batch["img_masked"].to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                e_u, _ = model.encode_panel(img_u)
                e_m, _ = model.encode_panel(img_m)
            unmasked_chunks.append(e_u.float().cpu())
            masked_chunks.append(e_m.float().cpu())

    unmasked_all = torch.cat(unmasked_chunks, dim=0)
    masked_all = torch.cat(masked_chunks, dim=0)
    save_file({"embeddings": unmasked_all}, str(out_dir / "panel_emb_unmasked.safetensors"))
    save_file({"embeddings": masked_all}, str(out_dir / "panel_emb_masked.safetensors"))
    print(
        f"Saved page context cache -> {out_dir} "
        f"(panels={unmasked_all.shape[0]}, dim={unmasked_all.shape[1]})"
    )
    return out_dir


def pool_patch_tokens(patches: torch.Tensor, patch_pool: int = 1) -> torch.Tensor:
    """Spatially average-pool square ViT patch grids (e.g. 24x24 -> 12x12 for patch_pool=2)."""
    if patch_pool == 1:
        return patches
    if patch_pool < 1:
        raise ValueError(f"patch_pool must be >= 1, got {patch_pool}")
    batch_size, num_tokens, dim = patches.shape
    side = math.isqrt(num_tokens)
    if side * side != num_tokens or side % patch_pool != 0:
        raise ValueError(
            f"Cannot pool {num_tokens} tokens with patch_pool={patch_pool} (side={side})"
        )
    grid = patches.transpose(1, 2).reshape(batch_size, dim, side, side)
    pooled = F.avg_pool2d(grid, kernel_size=patch_pool, stride=patch_pool)
    return pooled.flatten(2).transpose(1, 2).contiguous()


class MaskedPanelEncodeDataset(Dataset[torch.Tensor]):
    def __init__(
        self,
        processed_dir: Path,
        panel_rows: list[dict[str, Any]],
        image_size: int = SIGLIP2_IMAGE_SIZE,
        pad_frac: float = 0.08,
    ) -> None:
        self.processed_dir = processed_dir
        self.panel_rows = panel_rows
        self.image_size = image_size
        self.pad_frac = pad_frac

    def __len__(self) -> int:
        return len(self.panel_rows)

    def __getitem__(self, idx: int) -> torch.Tensor:
        row = self.panel_rows[idx]
        image = Image.open(self.processed_dir / row["image_path"]).convert("RGB")
        masked = mask_panel_boxes(image, row["all_text_boxes"], pad_frac=self.pad_frac)
        return image_to_siglip_tensor(masked, self.image_size)


def run_cache_panel_patches(
    checkpoint_path: Path,
    processed_dir: Path,
    patch_pool: int = 2,
    batch_size: int = 128,
    num_workers: int = 8,
    pad_frac: float = 0.08,
    context_subdir: str = "page_context",
) -> Path:
    """Precompute and cache frozen masked-panel patch tokens in bfloat16 for fast predictor runs."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_checkpoint_model(checkpoint_path, device)
    vision_model = model.vision_model
    vision_model.eval()

    panel_rows = pq.read_table(processed_dir / "panels.parquet").to_pylist()
    dataset = MaskedPanelEncodeDataset(
        processed_dir=processed_dir,
        panel_rows=panel_rows,
        pad_frac=pad_frac,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    chunks: list[torch.Tensor] = []
    use_amp = device.type == "cuda"
    with torch.inference_mode():
        for img_m in tqdm(loader, desc=f"Caching masked patches (pool={patch_pool})"):
            img_m = img_m.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                patches = vision_model(pixel_values=img_m).last_hidden_state
                pooled = pool_patch_tokens(patches, patch_pool=patch_pool)
            chunks.append(pooled.to(dtype=torch.bfloat16).cpu())

    all_patches = torch.cat(chunks, dim=0).contiguous()
    out_dir = processed_dir / context_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"panel_patches_p{patch_pool}.safetensors"
    save_file({"patches": all_patches}, str(out_path))
    meta_path = out_dir / f"panel_patches_p{patch_pool}_meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "checkpoint": str(checkpoint_path),
                "patch_pool": patch_pool,
                "shape": list(all_patches.shape),
                "dtype": "bfloat16",
            },
            indent=2,
        )
        + "\n"
    )
    print(
        f"Saved cached panel patches -> {out_path} "
        f"(shape={tuple(all_patches.shape)}, dtype={all_patches.dtype})"
    )
    return out_path


def select_context_panel_specs(
    page_panel_indices: list[int],
    target_pos: int,
    mode: str,
    rng: random.Random,
    max_ctx_panels: int = MAX_CTX_PANELS,
) -> list[tuple[int, int, int]]:
    """Return list of (panel_idx, rel_offset, state) for surrounding panels on the same page."""
    if mode == "blind_single":
        return []

    candidates: list[tuple[int, int]] = []
    for pos, p_idx in enumerate(page_panel_indices):
        if pos == target_pos:
            continue
        rel = pos - target_pos
        if mode == "causal_context" and rel > 0:
            continue
        candidates.append((p_idx, rel))

    # Prefer panels closest in reading order to the target panel if page exceeds max_ctx_panels.
    candidates.sort(key=lambda item: (abs(item[1]), item[1]))
    selected = candidates[:max_ctx_panels]
    selected.sort(key=lambda item: item[1])

    result: list[tuple[int, int, int]] = []
    for p_idx, rel in selected:
        if mode == "silent_page":
            result.append((p_idx, rel, PANEL_STATE_MASKED))
        elif mode in ("causal_context", "bidirectional_infill"):
            result.append((p_idx, rel, PANEL_STATE_UNMASKED))
        elif mode == "bidirectional_mixed":
            draw = rng.random()
            if draw < 0.50:
                result.append((p_idx, rel, PANEL_STATE_UNMASKED))
            elif draw < 0.80:
                result.append((p_idx, rel, PANEL_STATE_MASKED))
            # Remaining 20% drop this context panel completely (whole-panel masking).
        else:
            raise ValueError(f"Unsupported page context mode: {mode!r}")
    return result


def select_sibling_bubble_specs(
    sibling_indices: list[int],
    target_bubble_idx: int,
    mode: str,
    rng: random.Random,
    max_sib_bubbles: int = MAX_SIB_BUBBLES,
) -> list[tuple[int, int]]:
    """Return list of (bubble_idx, rel_order) for sibling bubbles on the same panel."""
    if mode in ("blind_single", "silent_page"):
        return []

    target_pos = sibling_indices.index(target_bubble_idx)
    candidates: list[tuple[int, int]] = []
    for pos, b_idx in enumerate(sibling_indices):
        if b_idx == target_bubble_idx:
            continue
        rel = pos - target_pos
        if mode == "causal_context" and rel > 0:
            continue
        if mode == "bidirectional_mixed" and rng.random() >= 0.5:
            continue
        candidates.append((b_idx, rel))

    candidates.sort(key=lambda item: (abs(item[1]), item[1]))
    selected = candidates[:max_sib_bubbles]
    selected.sort(key=lambda item: item[1])
    return selected


def sample_training_mode(rng: random.Random) -> str:
    draw = rng.random()
    if draw < 0.20:
        return "blind_single"
    if draw < 0.45:
        return "silent_page"
    if draw < 0.65:
        return "causal_context"
    return "bidirectional_mixed"


class PageContextDialogueDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        processed_dir: Path,
        split: str,
        mode: str = "train_mixed",
        sonar_scale: float = 0.005899203475564718,
        image_size: int = SIGLIP2_IMAGE_SIZE,
        pad_frac: float = 0.08,
        max_ctx_panels: int = MAX_CTX_PANELS,
        max_sib_bubbles: int = MAX_SIB_BUBBLES,
        seed: int = 42,
        skip_image: bool = False,
        context_subdir: str = "page_context",
    ) -> None:
        self.processed_dir = processed_dir
        self.split = split
        self.mode = mode
        self.sonar_scale = float(sonar_scale)
        self.image_size = image_size
        self.pad_frac = pad_frac
        self.max_ctx_panels = max_ctx_panels
        self.max_sib_bubbles = max_sib_bubbles
        self.seed = seed
        self.skip_image = skip_image
        self.context_subdir = context_subdir

        self.panel_rows: list[dict[str, Any]] = pq.read_table(
            processed_dir / "panels.parquet"
        ).to_pylist()
        self.bubble_rows: list[dict[str, Any]] = pq.read_table(
            processed_dir / "bubbles.parquet"
        ).to_pylist()
        self.sonar_embs: torch.Tensor = load_file(
            str(processed_dir / "sonar_embeddings.safetensors")
        )["embeddings"].float()

        ctx_dir = processed_dir / context_subdir
        page_index_rows = pq.read_table(ctx_dir / "page_index.parquet").to_pylist()
        self.page_index_by_panel: dict[int, dict[str, Any]] = {
            int(r["panel_idx"]): r for r in page_index_rows
        }
        self.panel_emb_unmasked: torch.Tensor = load_file(
            str(ctx_dir / "panel_emb_unmasked.safetensors")
        )["embeddings"].float()
        self.panel_emb_masked: torch.Tensor = load_file(
            str(ctx_dir / "panel_emb_masked.safetensors")
        )["embeddings"].float()

        self.panel_idx_by_uid: dict[str, int] = {
            str(row["panel_uid"]): idx for idx, row in enumerate(self.panel_rows)
        }
        self.bubbles_by_panel: dict[str, list[int]] = {}
        for b_idx, row in enumerate(self.bubble_rows):
            self.bubbles_by_panel.setdefault(str(row["panel_uid"]), []).append(b_idx)

        self.split_bubble_indices: list[int] = [
            idx for idx, row in enumerate(self.bubble_rows) if row["split"] == split
        ]
        if not self.split_bubble_indices:
            raise ValueError(f"No bubbles found for split '{split}' in {processed_dir}")

        key_to_id: dict[str, int] = {}
        self.text_group_ids: list[int] = []
        for row in self.bubble_rows:
            key = normalize_dialogue_key(str(row["ocr_text"]))
            gid = key_to_id.get(key)
            if gid is None:
                gid = len(key_to_id)
                key_to_id[key] = gid
            self.text_group_ids.append(gid)

    def __len__(self) -> int:
        return len(self.split_bubble_indices)

    def __getitem__(self, item_idx: int) -> dict[str, Any]:
        b_idx = self.split_bubble_indices[item_idx]
        bubble = self.bubble_rows[b_idx]
        p_uid = str(bubble["panel_uid"])
        p_idx = self.panel_idx_by_uid[p_uid]
        panel = self.panel_rows[p_idx]
        page_meta = self.page_index_by_panel[p_idx]

        img_tensor: torch.Tensor | None = None
        if not self.skip_image:
            image = Image.open(self.processed_dir / panel["image_path"]).convert("RGB")
            all_masked = mask_panel_boxes(image, panel["all_text_boxes"], pad_frac=self.pad_frac)
            img_tensor = image_to_siglip_tensor(all_masked, self.image_size)

        if self.mode == "train_mixed":
            rng = random.Random()
            active_mode = sample_training_mode(rng)
        else:
            rng = random.Random(self.seed + b_idx)
            active_mode = self.mode

        ctx_specs = select_context_panel_specs(
            page_panel_indices=[int(x) for x in page_meta["page_panel_indices"]],
            target_pos=int(page_meta["panel_pos_in_page"]),
            mode=active_mode,
            rng=rng,
            max_ctx_panels=self.max_ctx_panels,
        )
        sib_specs = select_sibling_bubble_specs(
            sibling_indices=self.bubbles_by_panel[p_uid],
            target_bubble_idx=b_idx,
            mode=active_mode,
            rng=rng,
            max_sib_bubbles=self.max_sib_bubbles,
        )

        sonar_dim = int(self.sonar_embs.shape[1])
        panel_emb_dim = int(self.panel_emb_masked.shape[1])
        ctx_embs = torch.zeros((self.max_ctx_panels, panel_emb_dim), dtype=torch.float32)
        ctx_rel_pos = torch.full((self.max_ctx_panels,), MAX_PANEL_REL_OFFSET, dtype=torch.long)
        ctx_state = torch.full((self.max_ctx_panels,), PANEL_STATE_PAD, dtype=torch.long)
        ctx_valid = torch.zeros((self.max_ctx_panels,), dtype=torch.bool)

        for slot, (ctx_p_idx, rel, state) in enumerate(ctx_specs):
            if state == PANEL_STATE_UNMASKED:
                ctx_embs[slot] = self.panel_emb_unmasked[ctx_p_idx]
            else:
                ctx_embs[slot] = self.panel_emb_masked[ctx_p_idx]
            clamped_rel = max(-MAX_PANEL_REL_OFFSET, min(MAX_PANEL_REL_OFFSET, rel))
            ctx_rel_pos[slot] = clamped_rel + MAX_PANEL_REL_OFFSET
            ctx_state[slot] = state
            ctx_valid[slot] = True

        sib_embs = torch.zeros((self.max_sib_bubbles, sonar_dim), dtype=torch.float32)
        sib_boxes = torch.zeros((self.max_sib_bubbles, 4), dtype=torch.float32)
        sib_rel_ord = torch.full((self.max_sib_bubbles,), MAX_SIB_REL_OFFSET, dtype=torch.long)
        sib_valid = torch.zeros((self.max_sib_bubbles,), dtype=torch.bool)

        for slot, (sib_b_idx, rel_ord) in enumerate(sib_specs):
            sib_embs[slot] = self.sonar_embs[sib_b_idx] / self.sonar_scale
            sib_boxes[slot] = torch.tensor(self.bubble_rows[sib_b_idx]["bbox_norm"])
            clamped_ord = max(-MAX_SIB_REL_OFFSET, min(MAX_SIB_REL_OFFSET, rel_ord))
            sib_rel_ord[slot] = clamped_ord + MAX_SIB_REL_OFFSET
            sib_valid[slot] = True

        sample: dict[str, Any] = {
            "box_norm": torch.tensor(bubble["bbox_norm"], dtype=torch.float32),
            "target_sonar": self.sonar_embs[b_idx],
            "ctx_panel_embs": ctx_embs,
            "ctx_panel_rel_pos": ctx_rel_pos,
            "ctx_panel_state": ctx_state,
            "ctx_panel_valid": ctx_valid,
            "sib_sonar_embs": sib_embs,
            "sib_boxes": sib_boxes,
            "sib_rel_order": sib_rel_ord,
            "sib_valid": sib_valid,
            "bubble_idx": b_idx,
            "panel_idx": p_idx,
            "text_group_id": self.text_group_ids[b_idx],
        }
        if img_tensor is not None:
            sample["img_all_masked"] = img_tensor
        return sample
