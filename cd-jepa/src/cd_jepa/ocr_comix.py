import argparse
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from cd_jepa.masking import crop_padded_box

OCR_PROMPT = (
    "Transcribe only the English dialogue text inside this comic speech bubble verbatim. "
    "Preserve punctuation and capitalization, join wrapped lines with spaces, "
    "and output nothing else."
)
MIN_OCR_CHARS = 4
MIN_CROP_SIDE = 56
MAX_CROP_SIDE = 512


def resize_crop_for_vlm(crop: Image.Image) -> Image.Image:
    width, height = crop.size
    min_side = min(width, height)
    max_side = max(width, height)
    scale = 1.0
    if min_side < MIN_CROP_SIDE:
        scale = MIN_CROP_SIDE / min_side
    elif max_side > MAX_CROP_SIDE:
        scale = MAX_CROP_SIDE / max_side
    if scale == 1.0:
        return crop
    new_w = max(MIN_CROP_SIDE, int(round(width * scale)))
    new_h = max(MIN_CROP_SIDE, int(round(height * scale)))
    return crop.resize((new_w, new_h), Image.Resampling.LANCZOS)


def clean_ocr_output(text: str) -> str:
    cleaned = " ".join(text.strip().split())
    if len(cleaned) >= 2 and cleaned[0] == '"' and cleaned[-1] == '"':
        cleaned = cleaned[1:-1].strip()
    return cleaned


def run_comix_ocr(
    processed_dir: Path,
    model_id: str,
    batch_size: int,
    pad_frac: float,
) -> None:
    panels_path = processed_dir / "panels.parquet"
    bubbles_path = processed_dir / "bubbles.parquet"

    panel_rows: list[dict[str, Any]] = pq.read_table(panels_path).to_pylist()
    bubble_rows: list[dict[str, Any]] = pq.read_table(bubbles_path).to_pylist()

    panel_by_uid = {row["panel_uid"]: row for row in panel_rows}
    comix_indices = [idx for idx, row in enumerate(bubble_rows) if row["source"] == "comix"]
    print(f"Running OCR on {len(comix_indices)} CoMix bubbles with {model_id}...")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = AutoProcessor.from_pretrained(model_id)
    processor.tokenizer.padding_side = "left"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)
    model.eval()

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": OCR_PROMPT},
            ],
        }
    ]
    prompt_text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    image_cache: dict[str, Image.Image] = {}

    def get_panel_image(panel_uid: str) -> Image.Image:
        if panel_uid not in image_cache:
            if len(image_cache) > 64:
                image_cache.clear()
            img_path = processed_dir / panel_by_uid[panel_uid]["image_path"]
            image_cache[panel_uid] = Image.open(img_path).convert("RGB")
        return image_cache[panel_uid]

    for start in tqdm(range(0, len(comix_indices), batch_size), desc="CoMix OCR"):
        batch_indices = comix_indices[start : start + batch_size]
        crops = []
        for idx in batch_indices:
            row = bubble_rows[idx]
            panel_img = get_panel_image(row["panel_uid"])
            crop = crop_padded_box(panel_img, row["bbox_norm"], pad_frac=pad_frac)
            crops.append(resize_crop_for_vlm(crop))

        inputs = processor(
            text=[prompt_text] * len(crops),
            images=crops,
            padding=True,
            return_tensors="pt",
        ).to(device)

        with torch.inference_mode():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=96,
                do_sample=False,
            )

        prompt_len = inputs["input_ids"].shape[1]
        trimmed = generated_ids[:, prompt_len:]
        decoded = processor.batch_decode(trimmed, skip_special_tokens=True)

        for idx, text in zip(batch_indices, decoded, strict=True):
            bubble_rows[idx]["ocr_text"] = clean_ocr_output(text)

    kept_bubbles = [
        row
        for row in bubble_rows
        if row["source"] != "comix" or len(row["ocr_text"]) >= MIN_OCR_CHARS
    ]
    bubble_counts_by_panel: dict[str, int] = {}
    for row in kept_bubbles:
        uid = row["panel_uid"]
        bubble_counts_by_panel[uid] = bubble_counts_by_panel.get(uid, 0) + 1

    kept_panels = []
    for row in panel_rows:
        count = bubble_counts_by_panel.get(row["panel_uid"], 0)
        if count > 0:
            row["num_bubbles"] = count
            kept_panels.append(row)

    pq.write_table(pa.Table.from_pylist(kept_panels), panels_path)
    pq.write_table(pa.Table.from_pylist(kept_bubbles), bubbles_path)

    comix_kept = [row for row in kept_bubbles if row["source"] == "comix"]
    print(
        f"Kept {len(comix_kept)}/{len(comix_indices)} CoMix bubbles with >= {MIN_OCR_CHARS} chars."
    )
    print("\nSample CoMix OCR transcripts:")
    for sample in comix_kept[:10]:
        print(f"  [{sample['split']}] {sample['bubble_uid']}: {sample['ocr_text']!r}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one-time OCR on held-out CoMix bubbles.")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--pad-frac", type=float, default=0.08)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_comix_ocr(
        processed_dir=args.processed_dir,
        model_id=args.model_id,
        batch_size=args.batch_size,
        pad_frac=args.pad_frac,
    )


if __name__ == "__main__":
    main()
