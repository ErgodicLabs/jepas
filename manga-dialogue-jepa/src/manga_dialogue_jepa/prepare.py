"""Build the v1 cache: masked 224x224 panels, target boxes, and frozen text embeddings."""

import argparse
import hashlib
import io
import json
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw
from sentence_transformers import SentenceTransformer

DATASET = "masterofaudio2077/manga-magi-pages"
DATASET_REVISION = "7484037842ac78638d447b6878021312fe953657"
TEXT_ENCODER = "BAAI/bge-small-en-v1.5"
TEXT_ENCODER_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
IMAGE_SIZE = 224
MASK_PAD = 0.08
MIN_DIALOG_CONFIDENCE = 0.5
MIN_TEXT_CHARS = 4
COLUMNS = ["page_id", "panels", "texts", "ocr_text", "text_panel", "dialog_confidences", "image"]


def split_of(page_id: str) -> str:
    u = int(hashlib.sha256(page_id.encode()).hexdigest()[:8], 16) / 2**32
    if u < 0.85:
        return "train"
    if u < 0.925:
        return "val"
    return "test"


def keep_text(text: str | None, confidence: float) -> bool:
    return (
        text is not None
        and confidence >= MIN_DIALOG_CONFIDENCE
        and len(text.strip()) >= MIN_TEXT_CHARS
    )


def padded(box: list[float]) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * MASK_PAD, (y2 - y1) * MASK_PAD
    return x1 - dx, y1 - dy, x2 + dx, y2 + dy


def process_page(row: dict[str, Any]) -> list[tuple[np.ndarray, list[dict[str, Any]]]]:
    image = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
    width, height = image.size
    # Every text box on the page is whited out before cropping, so text from overlapping
    # panels or unassigned boxes cannot leak into a crop.
    draw = ImageDraw.Draw(image)
    for box in row["texts"]:
        draw.rectangle(padded(box), fill=(255, 255, 255))
    out = []
    for p, panel in enumerate(row["panels"]):
        bubbles = []
        px1, py1 = max(0.0, panel[0]), max(0.0, panel[1])
        px2, py2 = min(float(width), panel[2]), min(float(height), panel[3])
        pw, ph = px2 - px1, py2 - py1
        for t, box in enumerate(row["texts"]):
            if row["text_panel"][t] != p or not keep_text(
                row["ocr_text"][t], row["dialog_confidences"][t]
            ):
                continue
            norm = [
                (box[0] - px1) / pw,
                (box[1] - py1) / ph,
                (box[2] - px1) / pw,
                (box[3] - py1) / ph,
            ]
            bubbles.append(
                {
                    "page_id": row["page_id"],
                    "panel": p,
                    "text_index": t,
                    "text": row["ocr_text"][t].strip(),
                    "box": [min(1.0, max(0.0, v)) for v in norm],
                    "split": split_of(row["page_id"]),
                }
            )
        if bubbles:
            crop = image.crop((round(px1), round(py1), round(px2), round(py2)))
            pixels = np.asarray(crop.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC))
            out.append((pixels, bubbles))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shards", type=int, default=3)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    args.out.mkdir(parents=True)

    panels: list[np.ndarray] = []
    bubbles: list[dict[str, Any]] = []
    for shard in range(args.shards):
        path = hf_hub_download(
            DATASET,
            f"data/train-{shard:05d}.parquet",
            repo_type="dataset",
            revision=DATASET_REVISION,
        )
        rows = pq.read_table(path, columns=COLUMNS).to_pylist()
        with Pool(args.workers) as pool:
            for page in pool.imap(process_page, rows, chunksize=8):
                for pixels, panel_bubbles in page:
                    for b in panel_bubbles:
                        b["panel_index"] = len(panels)
                    panels.append(pixels)
                    bubbles.extend(panel_bubbles)
        print(f"shard {shard}: {len(panels)} panels, {len(bubbles)} bubbles", flush=True)

    encoder = SentenceTransformer(TEXT_ENCODER, revision=TEXT_ENCODER_REVISION, device="cuda")
    embeddings = encoder.encode(
        [b["text"] for b in bubbles],
        batch_size=256,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    np.save(args.out / "panels.npy", np.stack(panels))
    np.save(args.out / "embeddings.npy", embeddings.astype(np.float32))
    np.save(args.out / "boxes.npy", np.array([b["box"] for b in bubbles], dtype=np.float32))
    with open(args.out / "bubbles.jsonl", "w") as f:
        for b in bubbles:
            f.write(json.dumps(b) + "\n")
    counts = {s: sum(b["split"] == s for b in bubbles) for s in ("train", "val", "test")}
    print(json.dumps({"panels": len(panels), "bubbles": len(bubbles), **counts}))


if __name__ == "__main__":
    main()
