import argparse
import io
import json
import tarfile
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
from tqdm import tqdm

from cd_jepa.masking import assign_text_to_panel, box_containment, normalize_box_to_panel

MIN_PANEL_SIDE = 64
MIN_BUBBLE_SIDE = 16
MIN_DIALOG_CONFIDENCE = 0.5
MIN_OCR_CHARS = 4
MIN_COMIX_SCORE = 0.45
OVERLAP_MASK_CONTAINMENT = 0.3


def resolve_manga_train_shards(
    manga_dir: Path,
    train_shards: list[str],
    eval_shard: str,
) -> list[str]:
    if len(train_shards) == 1 and train_shards[0].lower() == "auto":
        data_dir = manga_dir / "data"
        discovered = sorted(
            p.name for p in data_dir.glob("train-*.parquet") if p.name != eval_shard
        )
        if not discovered:
            raise FileNotFoundError(f"No train-*.parquet shards found in {data_dir}")
        return discovered
    return train_shards


def append_unique_norm_box(
    boxes: list[list[float]],
    norm_box: tuple[float, float, float, float],
    tol: float = 1e-4,
) -> None:
    for existing in boxes:
        if all(abs(existing[i] - norm_box[i]) <= tol for i in range(4)):
            return
    boxes.append(list(norm_box))


def apply_cached_comix_ocr(
    bubble_rows: list[dict[str, Any]],
    reuse_comix_ocr_from: Path | None,
) -> int:
    if reuse_comix_ocr_from is None:
        return 0
    cached_rows = pq.read_table(reuse_comix_ocr_from).to_pylist()
    ocr_by_uid = {
        str(r["bubble_uid"]): str(r["ocr_text"])
        for r in cached_rows
        if r.get("source") == "comix" and str(r.get("ocr_text", "")).strip()
    }
    restored = 0
    kept: list[dict[str, Any]] = []
    for row in bubble_rows:
        if row["source"] != "comix":
            kept.append(row)
            continue
        cached = ocr_by_uid.get(str(row["bubble_uid"]))
        if cached is not None:
            row["ocr_text"] = cached
            kept.append(row)
            restored += 1
    bubble_rows[:] = kept
    return restored


def decode_parquet_image(image_cell: Any) -> Image.Image:
    if isinstance(image_cell, dict) and image_cell.get("bytes") is not None:
        return Image.open(io.BytesIO(image_cell["bytes"])).convert("RGB")
    if isinstance(image_cell, (bytes, bytearray)):
        return Image.open(io.BytesIO(image_cell)).convert("RGB")
    raise TypeError(f"Unsupported image cell type: {type(image_cell)}")


def clip_pixel_box(
    box: list[float],
    width: int,
    height: int,
) -> tuple[int, int, int, int] | None:
    x1 = max(0, min(width, int(round(box[0]))))
    y1 = max(0, min(height, int(round(box[1]))))
    x2 = max(0, min(width, int(round(box[2]))))
    y2 = max(0, min(height, int(round(box[3]))))
    if (x2 - x1) < MIN_PANEL_SIDE or (y2 - y1) < MIN_PANEL_SIDE:
        return None
    return (x1, y1, x2, y2)


def process_manga_shards(
    manga_dir: Path,
    panels_dir: Path,
    train_shards: list[str],
    eval_shard: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    panel_rows: list[dict[str, Any]] = []
    bubble_rows: list[dict[str, Any]] = []

    resolved_train_shards = resolve_manga_train_shards(manga_dir, train_shards, eval_shard)
    all_shards = [*resolved_train_shards, eval_shard]
    for shard_name in all_shards:
        shard_path = manga_dir / "data" / shard_name
        table = pq.read_table(shard_path)
        num_rows = table.num_rows
        is_eval_shard = shard_name == eval_shard
        midpoint = num_rows // 2

        rows = table.to_pylist()
        # Sort eval shard by page_id so contiguous scrape timestamps stay together across val/test.
        if is_eval_shard:
            rows.sort(key=lambda r: str(r["page_id"]))

        for row_idx, row in enumerate(tqdm(rows, desc=f"Manga {shard_name}")):
            if not is_eval_shard:
                split = "manga_train"
            elif row_idx < midpoint:
                split = "manga_val"
            else:
                split = "manga_test"

            page_id = str(row["page_id"])
            image = decode_parquet_image(row["image"])
            img_w, img_h = image.size

            panels = row["panels"] or []
            texts = row["texts"] or []
            ocr_texts = row["ocr_text"] or []
            text_panels = row["text_panel"] or []
            dialog_confs = row["dialog_confidences"] or []
            reading_orders = row["reading_order"] or []

            all_boxes_by_panel: dict[int, list[list[float]]] = {}
            valid_bubbles_by_panel: dict[int, list[dict[str, Any]]] = {}

            for t_idx, t_box in enumerate(texts):
                # Mask every overlapping detected text box (including unassigned/adjacent ones)
                # so readable text cannot leak into all-masked panel crops.
                for other_p_idx, other_panel_box in enumerate(panels):
                    if box_containment(t_box, other_panel_box) >= OVERLAP_MASK_CONTAINMENT:
                        overlap_norm = normalize_box_to_panel(t_box, other_panel_box)
                        if overlap_norm is not None:
                            append_unique_norm_box(
                                all_boxes_by_panel.setdefault(other_p_idx, []), overlap_norm
                            )

                p_idx = text_panels[t_idx] if t_idx < len(text_panels) else None
                if p_idx is None or p_idx < 0 or p_idx >= len(panels):
                    continue
                panel_box = panels[p_idx]
                norm_box = normalize_box_to_panel(t_box, panel_box)
                if norm_box is None:
                    continue
                append_unique_norm_box(all_boxes_by_panel.setdefault(p_idx, []), norm_box)

                conf = float(dialog_confs[t_idx]) if t_idx < len(dialog_confs) else 0.0
                raw_text = ocr_texts[t_idx] if t_idx < len(ocr_texts) else None
                clean_text = " ".join(str(raw_text).split()) if raw_text is not None else ""
                if conf < MIN_DIALOG_CONFIDENCE or len(clean_text) < MIN_OCR_CHARS:
                    continue

                bw = float(t_box[2]) - float(t_box[0])
                bh = float(t_box[3]) - float(t_box[1])
                if bw < MIN_BUBBLE_SIDE or bh < MIN_BUBBLE_SIDE:
                    continue

                rank = int(reading_orders[t_idx]) if t_idx < len(reading_orders) else t_idx
                valid_bubbles_by_panel.setdefault(p_idx, []).append(
                    {
                        "bbox_norm": list(norm_box),
                        "ocr_text": clean_text,
                        "dialog_confidence": conf,
                        "reading_order": rank,
                    }
                )

            split_panel_dir = panels_dir / split
            split_panel_dir.mkdir(parents=True, exist_ok=True)

            for p_idx, valid_bubbles in sorted(valid_bubbles_by_panel.items()):
                clipped = clip_pixel_box(panels[p_idx], img_w, img_h)
                if clipped is None:
                    continue
                crop = image.crop(clipped)
                panel_uid = f"manga_{Path(page_id).stem}_p{p_idx:02d}"
                rel_img_path = f"panels/{split}/{panel_uid}.jpg"
                crop.save(panels_dir.parent / rel_img_path, format="JPEG", quality=95)

                valid_bubbles.sort(key=lambda b: b["reading_order"])
                panel_rows.append(
                    {
                        "panel_uid": panel_uid,
                        "source": "manga",
                        "book_id": shard_name,
                        "page_id": page_id,
                        "split": split,
                        "image_path": rel_img_path,
                        "width": crop.size[0],
                        "height": crop.size[1],
                        "num_bubbles": len(valid_bubbles),
                        "all_text_boxes": all_boxes_by_panel[p_idx],
                    }
                )
                for b_idx, bubble in enumerate(valid_bubbles):
                    bubble_rows.append(
                        {
                            "bubble_uid": f"{panel_uid}_b{b_idx:02d}",
                            "panel_uid": panel_uid,
                            "source": "manga",
                            "book_id": shard_name,
                            "page_id": page_id,
                            "split": split,
                            "bbox_norm": bubble["bbox_norm"],
                            "ocr_text": bubble["ocr_text"],
                            "dialog_confidence": bubble["dialog_confidence"],
                            "reading_order": bubble["reading_order"],
                        }
                    )

    return panel_rows, bubble_rows


def process_comix_tars(
    comix_dir: Path,
    panels_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    panel_rows: list[dict[str, Any]] = []
    bubble_rows: list[dict[str, Any]] = []

    tar_paths = sorted(comix_dir.glob("pages-*.tar"))
    for tar_path in tar_paths:
        split = "comix_val" if "validation" in tar_path.name else "comix_test"
        split_panel_dir = panels_dir / split
        split_panel_dir.mkdir(parents=True, exist_ok=True)

        with tarfile.open(tar_path) as tf:
            json_names = sorted(n for n in tf.getnames() if n.endswith(".json"))
            for json_name in tqdm(json_names, desc=f"CoMix {tar_path.name}"):
                json_member = tf.extractfile(json_name)
                if json_member is None:
                    raise RuntimeError(f"Failed to read {json_name} from {tar_path}")
                meta = json.loads(json_member.read())
                if str(meta.get("page_class", "")).lower() != "story":
                    continue

                jpg_name = json_name[:-5] + ".jpg"
                jpg_member = tf.extractfile(jpg_name)
                if jpg_member is None:
                    raise RuntimeError(f"Missing image {jpg_name} in {tar_path}")
                image = Image.open(io.BytesIO(jpg_member.read())).convert("RGB")
                img_w, img_h = image.size

                magi = meta["detections"]["magi"]
                raw_panels = [
                    p["bbox"]
                    for p in magi["panels"]
                    if float(p.get("score", 1.0)) >= MIN_COMIX_SCORE
                ]
                raw_texts = [
                    t for t in magi["text"] if float(t.get("score", 1.0)) >= MIN_COMIX_SCORE
                ]
                if not raw_panels or not raw_texts:
                    continue

                # Sort Western comic panels top-to-bottom in row bands, then left-to-right.
                raw_panels.sort(key=lambda b: (int(b[1] // 200), b[0]))

                boxes_by_panel: dict[int, list[tuple[list[float], float]]] = {}
                for t_item in raw_texts:
                    t_box = t_item["bbox"]
                    bw = float(t_box[2]) - float(t_box[0])
                    bh = float(t_box[3]) - float(t_box[1])
                    if bw < MIN_BUBBLE_SIDE or bh < MIN_BUBBLE_SIDE:
                        continue
                    p_idx = assign_text_to_panel(t_box, raw_panels, min_containment=0.5)
                    if p_idx is None:
                        continue
                    norm_box = normalize_box_to_panel(t_box, raw_panels[p_idx])
                    if norm_box is None:
                        continue
                    boxes_by_panel.setdefault(p_idx, []).append(
                        (list(norm_box), float(t_item.get("score", 1.0)))
                    )

                page_id = str(meta["page_id"])
                book_id = str(meta["book_id"])

                for p_idx, panel_texts in sorted(boxes_by_panel.items()):
                    clipped = clip_pixel_box(raw_panels[p_idx], img_w, img_h)
                    if clipped is None:
                        continue
                    crop = image.crop(clipped)
                    panel_uid = f"comix_{page_id}_p{p_idx:02d}"
                    rel_img_path = f"panels/{split}/{panel_uid}.jpg"
                    crop.save(panels_dir.parent / rel_img_path, format="JPEG", quality=95)

                    panel_texts.sort(key=lambda item: (round(item[0][1], 1), item[0][0]))
                    all_boxes = [item[0] for item in panel_texts]
                    panel_rows.append(
                        {
                            "panel_uid": panel_uid,
                            "source": "comix",
                            "book_id": book_id,
                            "page_id": page_id,
                            "split": split,
                            "image_path": rel_img_path,
                            "width": crop.size[0],
                            "height": crop.size[1],
                            "num_bubbles": len(panel_texts),
                            "all_text_boxes": all_boxes,
                        }
                    )
                    for b_idx, (bubble_box, score) in enumerate(panel_texts):
                        bubble_rows.append(
                            {
                                "bubble_uid": f"{panel_uid}_b{b_idx:02d}",
                                "panel_uid": panel_uid,
                                "source": "comix",
                                "book_id": book_id,
                                "page_id": page_id,
                                "split": split,
                                "bbox_norm": bubble_box,
                                "ocr_text": "",
                                "dialog_confidence": score,
                                "reading_order": b_idx,
                            }
                        )

    return panel_rows, bubble_rows


def write_processed_tables(
    output_dir: Path,
    panel_rows: list[dict[str, Any]],
    bubble_rows: list[dict[str, Any]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(panel_rows), output_dir / "panels.parquet")
    pq.write_table(pa.Table.from_pylist(bubble_rows), output_dir / "bubbles.parquet")


def print_summary(
    panel_rows: list[dict[str, Any]],
    bubble_rows: list[dict[str, Any]],
) -> None:
    panel_counts = Counter(r["split"] for r in panel_rows)
    bubble_counts = Counter(r["split"] for r in bubble_rows)
    pages_by_split: dict[str, set[str]] = {}
    for row in panel_rows:
        pages_by_split.setdefault(row["split"], set()).add(row["page_id"])
    print("\nPrepared dataset summary:")
    for split in sorted(panel_counts):
        print(
            f"  {split:12s} | pages={len(pages_by_split[split]):4d} "
            f"| panels={panel_counts[split]:5d} | bubbles={bubble_counts[split]:6d}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare unified CD-JEPA panels and bubbles.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument(
        "--manga-train-shards",
        nargs="+",
        default=["train-00000.parquet", "train-00001.parquet", "train-00002.parquet"],
    )
    parser.add_argument("--manga-eval-shard", type=str, default="train-00003.parquet")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    panels_dir = args.output_dir / "panels"
    panels_dir.mkdir(parents=True, exist_ok=True)

    manga_panels, manga_bubbles = process_manga_shards(
        manga_dir=args.raw_dir / "manga",
        panels_dir=panels_dir,
        train_shards=args.manga_train_shards,
        eval_shard=args.manga_eval_shard,
    )
    comix_panels, comix_bubbles = process_comix_tars(
        comix_dir=args.raw_dir / "comix",
        panels_dir=panels_dir,
    )

    all_panels = manga_panels + comix_panels
    all_bubbles = manga_bubbles + comix_bubbles
    write_processed_tables(args.output_dir, all_panels, all_bubbles)
    print_summary(all_panels, all_bubbles)


if __name__ == "__main__":
    main()
