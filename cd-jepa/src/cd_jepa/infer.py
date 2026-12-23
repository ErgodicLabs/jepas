import json
import textwrap
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from cd_jepa.build_eval import (
    SONAR_DECODER_ID,
    decode_sonar_vectors,
    rescale_embeddings_to_norm,
)
from cd_jepa.dataset import SIGLIP2_IMAGE_SIZE, image_to_siglip_tensor
from cd_jepa.encode_targets import SONAR_ENCODER_ID, encode_sonar_texts
from cd_jepa.evaluate import load_checkpoint_model
from cd_jepa.masking import mask_panel_boxes, pad_normalized_box

DEFAULT_TARGET_NORM = 0.215
DEFAULT_BOX_SPEC = "0.52,0.05,0.96,0.34"
FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
)


def parse_box_spec(spec: str) -> tuple[float, float, float, float]:
    parts = [float(p.strip()) for p in spec.split(",")]
    if len(parts) != 4:
        raise ValueError(f"Expected 4 comma-separated floats for box, got {spec!r}")
    x1, y1, x2, y2 = parts
    if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
        raise ValueError(f"Box coordinates must satisfy 0 <= x1 < x2 <= 1, got {parts}")
    return (x1, y1, x2, y2)


def load_bubble_font(font_size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in FONT_CANDIDATES:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=font_size)
    return ImageFont.load_default(size=font_size)


def overlay_text_bubble(
    image: Image.Image,
    box_norm: tuple[float, float, float, float],
    text: str,
    pad_frac: float = 0.08,
) -> Image.Image:
    out = image.copy()
    width, height = out.size
    px1, py1, px2, py2 = pad_normalized_box(box_norm, pad_frac=pad_frac)
    x1 = int(round(px1 * width))
    y1 = int(round(py1 * height))
    x2 = int(round(px2 * width))
    y2 = int(round(py2 * height))
    bw = max(16, x2 - x1)
    bh = max(16, y2 - y1)

    draw = ImageDraw.Draw(out)
    draw.rectangle((x1, y1, x2, y2), fill=(255, 255, 255), outline=(20, 20, 20), width=2)

    # Fit wrapped text cleanly inside the box at largest legible font size.
    inner_w = int(bw * 0.88)
    inner_h = int(bh * 0.84)
    chosen_font = load_bubble_font(max(12, int(bh * 0.14)))
    chosen_lines = [text]
    for frac in (0.28, 0.24, 0.20, 0.17, 0.14, 0.12, 0.10):
        fsize = max(12, int(bh * frac))
        font = load_bubble_font(fsize)
        approx_chars = max(8, int(inner_w / max(1.0, fsize * 0.58)))
        lines = textwrap.wrap(text, width=approx_chars) or [text]
        bbox = draw.multiline_textbbox((0, 0), "\n".join(lines), font=font, spacing=4)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        chosen_font = font
        chosen_lines = lines
        if tw <= inner_w and th <= inner_h:
            break

    block = "\n".join(chosen_lines)
    bbox = draw.multiline_textbbox((0, 0), block, font=chosen_font, spacing=4)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = x1 + max(4, (bw - tw) // 2)
    ty = y1 + max(4, (bh - th) // 2)
    draw.multiline_text(
        (tx, ty),
        block,
        fill=(10, 10, 10),
        font=chosen_font,
        spacing=4,
        align="center",
    )
    return out


def render_infer_grid(
    records: list[dict[str, Any]],
    raw_images: list[Image.Image],
    text_images: list[Image.Image | None],
    out_path: Path,
    panel_size: int = 280,
) -> None:
    has_text_col = any(im is not None for im in text_images)
    num_img_cols = 2 if has_text_col else 1
    text_col_w = 540
    pad = 14
    row_h = panel_size + pad
    canvas_w = pad + num_img_cols * (panel_size + pad) + text_col_w + pad
    canvas_h = 40 + len(records) * row_h + pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    header_font = load_bubble_font(15)
    body_font = load_bubble_font(13)

    draw.text((pad + 4, 10), "Original Scene + Query Box", fill=(235, 235, 245), font=header_font)
    if has_text_col:
        draw.text(
            (pad * 2 + panel_size + 4, 10),
            "Overlaid Text Probe",
            fill=(235, 235, 245),
            font=header_font,
        )
    text_x = pad + num_img_cols * (panel_size + pad)
    draw.text(
        (text_x + 4, 10),
        "Zero-Shot CD-JEPA SONAR Decodes",
        fill=(235, 235, 245),
        font=header_font,
    )

    for idx, rec in enumerate(records):
        y = 40 + idx * row_h
        raw_resized = raw_images[idx].resize((panel_size, panel_size), Image.Resampling.LANCZOS)
        raw_draw = ImageDraw.Draw(raw_resized)
        bx1, by1, bx2, by2 = rec["box_norm"]
        raw_draw.rectangle(
            (
                int(bx1 * panel_size),
                int(by1 * panel_size),
                int(bx2 * panel_size),
                int(by2 * panel_size),
            ),
            outline=(239, 68, 68),
            width=3,
        )
        canvas.paste(raw_resized, (pad, y))

        if has_text_col:
            t_im = text_images[idx]
            if t_im is not None:
                canvas.paste(
                    t_im.resize((panel_size, panel_size), Image.Resampling.LANCZOS),
                    (pad * 2 + panel_size, y),
                )

        lines: list[str] = [f"Scene: {rec['label']}"]
        lines.append("")
        lines.append("Pure Visual Pred (raw scene, no text):")
        lines.extend(textwrap.wrap(f'"{rec["pred_raw_decoded"]}"', width=62) or ['""'])
        lines.append("")
        lines.append("Pure Visual Pred (white bubble mask at box):")
        lines.extend(textwrap.wrap(f'"{rec["pred_masked_decoded"]}"', width=62) or ['""'])
        if rec.get("overlay_text"):
            lines.append("")
            lines.append("Overlaid Text (GT):")
            lines.extend(textwrap.wrap(f'"{rec["overlay_text"]}"', width=62) or ['""'])
            cos_str = f" (cos={rec['homo_cos']:.2f})" if rec.get("homo_cos") is not None else ""
            lines.append(f"Homomorphic Subtraction [E_V(text) - E_V(masked)]{cos_str}:")
            lines.extend(textwrap.wrap(f'"{rec["homo_decoded"]}"', width=62) or ['""'])

        draw.multiline_text(
            (text_x, y + 6),
            "\n".join(lines),
            fill=(232, 232, 238),
            font=body_font,
            spacing=4,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def run_infer(
    checkpoint_path: Path,
    image_paths: list[Path],
    boxes: list[tuple[float, float, float, float]],
    overlay_texts: list[str | None],
    output_grid: Path,
    output_json: Path | None = None,
    device_name: str = "auto",
    sonar_decoder_id: str = SONAR_DECODER_ID,
    sonar_encoder_id: str = SONAR_ENCODER_ID,
    target_norm: float = DEFAULT_TARGET_NORM,
    pad_frac: float = 0.08,
) -> list[dict[str, Any]]:
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)

    model = load_checkpoint_model(checkpoint_path, device)
    raw_images = [Image.open(p).convert("RGB") for p in image_paths]
    masked_images = [
        mask_panel_boxes(im, [box], pad_frac=pad_frac)
        for im, box in zip(raw_images, boxes, strict=True)
    ]
    text_images: list[Image.Image | None] = [
        overlay_text_bubble(im, box, txt, pad_frac=pad_frac) if txt else None
        for im, box, txt in zip(raw_images, boxes, overlay_texts, strict=True)
    ]

    pred_raw_vecs: list[torch.Tensor] = []
    pred_masked_vecs: list[torch.Tensor] = []
    homo_vecs: list[torch.Tensor | None] = []

    with torch.inference_mode():
        for im_raw, im_mask, im_txt, box in zip(
            raw_images, masked_images, text_images, boxes, strict=True
        ):
            t_raw = image_to_siglip_tensor(im_raw, SIGLIP2_IMAGE_SIZE).unsqueeze(0).to(device)
            t_mask = image_to_siglip_tensor(im_mask, SIGLIP2_IMAGE_SIZE).unsqueeze(0).to(device)
            t_box = torch.tensor([box], dtype=torch.float32, device=device)

            _, patches_raw = model.encode_panel(t_raw)
            e_mask, patches_mask = model.encode_panel(t_mask)
            p_raw = model.to_sonar_space(model.predict_dialogue(patches_raw, t_box)).cpu()[0]
            p_mask = model.to_sonar_space(model.predict_dialogue(patches_mask, t_box)).cpu()[0]
            pred_raw_vecs.append(p_raw)
            pred_masked_vecs.append(p_mask)

            if im_txt is not None:
                t_txt = image_to_siglip_tensor(im_txt, SIGLIP2_IMAGE_SIZE).unsqueeze(0).to(device)
                e_txt, _ = model.encode_panel(t_txt)
                delta = model.to_sonar_space(e_txt - e_mask).cpu()[0]
                homo_vecs.append(delta)
            else:
                homo_vecs.append(None)

    model.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()

    decode_batch_list: list[torch.Tensor] = [*pred_raw_vecs, *pred_masked_vecs]
    homo_positions: dict[int, int] = {}
    for idx, hv in enumerate(homo_vecs):
        if hv is not None:
            homo_positions[idx] = len(decode_batch_list)
            decode_batch_list.append(hv)

    stacked = rescale_embeddings_to_norm(torch.stack(decode_batch_list, dim=0), target_norm)
    decoded_all = decode_sonar_vectors(stacked, sonar_decoder_id, device=device)

    n = len(image_paths)
    pred_raw_dec = decoded_all[:n]
    pred_masked_dec = decoded_all[n : 2 * n]

    gt_sonar_by_idx: dict[int, torch.Tensor] = {}
    non_empty_indices = [i for i, txt in enumerate(overlay_texts) if txt]
    if non_empty_indices:
        gt_texts = [str(overlay_texts[i]) for i in non_empty_indices]
        gt_embs = encode_sonar_texts(
            texts=gt_texts,
            model_id=sonar_encoder_id,
            batch_size=32,
            device=device,
        )
        for idx, emb in zip(non_empty_indices, gt_embs, strict=True):
            gt_sonar_by_idx[idx] = emb

    records: list[dict[str, Any]] = []
    for idx, (img_path, box, txt) in enumerate(zip(image_paths, boxes, overlay_texts, strict=True)):
        rec: dict[str, Any] = {
            "image": str(img_path),
            "label": img_path.stem,
            "box_norm": list(box),
            "pred_raw_decoded": pred_raw_dec[idx],
            "pred_masked_decoded": pred_masked_dec[idx],
            "overlay_text": txt,
            "homo_decoded": None,
            "homo_cos": None,
            "pred_raw_cos": None,
            "pred_masked_cos": None,
        }
        if idx in homo_positions and homo_vecs[idx] is not None:
            rec["homo_decoded"] = decoded_all[homo_positions[idx]]
            gt_vec = gt_sonar_by_idx[idx]
            hv = homo_vecs[idx]
            assert hv is not None
            rec["homo_cos"] = float(
                F.cosine_similarity(hv.unsqueeze(0), gt_vec.unsqueeze(0)).item()
            )
            rec["pred_raw_cos"] = float(
                F.cosine_similarity(pred_raw_vecs[idx].unsqueeze(0), gt_vec.unsqueeze(0)).item()
            )
            rec["pred_masked_cos"] = float(
                F.cosine_similarity(pred_masked_vecs[idx].unsqueeze(0), gt_vec.unsqueeze(0)).item()
            )
        records.append(rec)
        print(f"[{rec['label']}]")
        print(f"  PRED (raw)   : {rec['pred_raw_decoded']!r}")
        print(f"  PRED (masked): {rec['pred_masked_decoded']!r}")
        if rec["overlay_text"]:
            print(f"  OVERLAY GT   : {rec['overlay_text']!r}")
            print(f"  HOMO DECODE  : {rec['homo_decoded']!r} (cos={rec['homo_cos']:.3f})")

    render_infer_grid(records, raw_images, text_images, output_grid)
    print(f"Saved inference grid -> {output_grid}")
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(records, indent=2) + "\n")
        print(f"Saved inference JSON -> {output_json}")
    return records
