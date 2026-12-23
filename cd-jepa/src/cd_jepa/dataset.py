import re
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch
from PIL import Image
from safetensors.torch import load_file
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

from cd_jepa.masking import mask_panel_boxes

SIGLIP2_IMAGE_SIZE = 384


def normalize_dialogue_key(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
    if cleaned:
        return cleaned
    return " ".join(text.lower().split())


def image_to_siglip_tensor(
    image: Image.Image,
    image_size: int = SIGLIP2_IMAGE_SIZE,
) -> torch.Tensor:
    resized = image.resize((image_size, image_size), Image.Resampling.BICUBIC)
    tensor = TF.to_tensor(resized)
    # SigLIP2 uses symmetric [-1, 1] normalization (mean=0.5, std=0.5).
    return (tensor - 0.5) / 0.5


class ComicDialogueDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        processed_dir: Path,
        split: str,
        image_size: int = SIGLIP2_IMAGE_SIZE,
        pad_frac: float = 0.08,
    ) -> None:
        self.processed_dir = processed_dir
        self.split = split
        self.image_size = image_size
        self.pad_frac = pad_frac

        self.panel_rows: list[dict[str, Any]] = pq.read_table(
            processed_dir / "panels.parquet"
        ).to_pylist()
        self.bubble_rows: list[dict[str, Any]] = pq.read_table(
            processed_dir / "bubbles.parquet"
        ).to_pylist()
        self.sonar_embs: torch.Tensor = load_file(
            str(processed_dir / "sonar_embeddings.safetensors")
        )["embeddings"].float()
        self.siglip_ref: torch.Tensor = load_file(str(processed_dir / "siglip_ref.safetensors"))[
            "embeddings"
        ].float()

        self.panel_idx_by_uid: dict[str, int] = {
            row["panel_uid"]: idx for idx, row in enumerate(self.panel_rows)
        }
        self.bubbles_by_panel: dict[str, list[int]] = {}
        for b_idx, row in enumerate(self.bubble_rows):
            self.bubbles_by_panel.setdefault(row["panel_uid"], []).append(b_idx)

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

        image = Image.open(self.processed_dir / panel["image_path"]).convert("RGB")
        single_masked = mask_panel_boxes(image, [bubble["bbox_norm"]], pad_frac=self.pad_frac)
        all_masked = mask_panel_boxes(image, panel["all_text_boxes"], pad_frac=self.pad_frac)

        sibling_ids = self.bubbles_by_panel[p_uid]
        panel_sonar_sum = self.sonar_embs[sibling_ids].sum(dim=0)

        return {
            "img_unmasked": image_to_siglip_tensor(image, self.image_size),
            "img_single_masked": image_to_siglip_tensor(single_masked, self.image_size),
            "img_all_masked": image_to_siglip_tensor(all_masked, self.image_size),
            "box_norm": torch.tensor(bubble["bbox_norm"], dtype=torch.float32),
            "target_sonar": self.sonar_embs[b_idx],
            "panel_sonar_sum": panel_sonar_sum,
            "siglip_ref": self.siglip_ref[p_idx],
            "bubble_idx": b_idx,
            "panel_idx": p_idx,
            "num_bubbles": int(panel["num_bubbles"]),
            "text_group_id": self.text_group_ids[b_idx],
        }
