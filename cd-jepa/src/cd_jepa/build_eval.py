import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from safetensors.torch import load_file
from transformers import M2M100ForConditionalGeneration, NllbTokenizer
from transformers.modeling_outputs import BaseModelOutput

from cd_jepa.masking import mask_panel_boxes

SONAR_DECODER_ID = "raxtemur/SONAR_200_text_decoder"
EVAL_SPLITS = ("manga_val", "manga_test", "comix_val", "comix_test")


def normalize_text_key(text: str) -> str:
    return " ".join(text.lower().split())


def sample_cloze_distractors(
    split_rows: list[tuple[int, str, str]],
    num_distractors: int,
    seed: int,
) -> dict[int, list[int]]:
    rng = random.Random(seed)
    all_indices = [item[0] for item in split_rows]
    page_by_idx = {item[0]: item[1] for item in split_rows}
    text_key_by_idx = {item[0]: normalize_text_key(item[2]) for item in split_rows}

    result: dict[int, list[int]] = {}
    for target_idx, target_page, target_text in split_rows:
        target_key = normalize_text_key(target_text)
        eligible = [
            cand_idx
            for cand_idx in all_indices
            if page_by_idx[cand_idx] != target_page and text_key_by_idx[cand_idx] != target_key
        ]
        if len(eligible) < num_distractors:
            raise ValueError(
                f"Need {num_distractors} distractors for bubble {target_idx}, "
                f"found only {len(eligible)}."
            )
        result[target_idx] = rng.sample(eligible, num_distractors)
    return result


def evaluate_cloze_retrieval(
    pred_vectors: torch.Tensor,
    target_bank: torch.Tensor,
    target_indices: list[int],
    distractor_lists: list[list[int]],
    metric: str = "cosine",
) -> dict[str, float]:
    if metric not in ("cosine", "l2"):
        raise ValueError(f"Unsupported retrieval metric: {metric!r} (expected 'cosine' or 'l2')")

    bank_f = target_bank.float()
    preds_f = pred_vectors.float()
    if metric == "cosine":
        bank_f = F.normalize(bank_f, dim=-1)
        preds_f = F.normalize(preds_f, dim=-1)

    r1_hits = 0
    r5_hits = 0
    mrr_sum = 0.0
    total = len(target_indices)

    for row_pos, (t_idx, distractors) in enumerate(
        zip(target_indices, distractor_lists, strict=True)
    ):
        cand_ids = [t_idx, *distractors]
        cand_vecs = bank_f[cand_ids]
        if metric == "cosine":
            scores = torch.mv(cand_vecs, preds_f[row_pos])
        else:
            # Negate squared L2 distance so higher score still means closer candidate.
            scores = -(cand_vecs - preds_f[row_pos]).square().sum(dim=-1)
        # Count strictly higher scores to get 1-based rank of candidate 0 (true target).
        rank = int((scores > scores[0]).sum().item()) + 1
        if rank == 1:
            r1_hits += 1
        if rank <= 5:
            r5_hits += 1
        mrr_sum += 1.0 / rank

    return {
        "recall_at_1": r1_hits / total,
        "recall_at_5": r5_hits / total,
        "mrr": mrr_sum / total,
        "count": float(total),
    }


def rescale_embeddings_to_norm(embeddings: torch.Tensor, target_norm: float) -> torch.Tensor:
    norms = embeddings.float().norm(dim=-1, keepdim=True).clamp(min=1e-8)
    return embeddings.float() * (target_norm / norms)


def decode_sonar_vectors(
    embeddings: torch.Tensor,
    model_id: str,
    device: torch.device,
    target_lang: str = "eng_Latn",
    target_norm: float | None = None,
    no_repeat_ngram_size: int = 3,
    repetition_penalty: float = 1.15,
) -> list[str]:
    tokenizer = NllbTokenizer.from_pretrained(model_id)
    model = M2M100ForConditionalGeneration.from_pretrained(model_id).to(device)
    model.eval()

    decode_vecs = (
        rescale_embeddings_to_norm(embeddings, target_norm)
        if target_norm is not None
        else embeddings.float()
    )
    forced_bos = tokenizer.convert_tokens_to_ids(target_lang)
    encoder_outputs = BaseModelOutput(last_hidden_state=decode_vecs.to(device).unsqueeze(1))
    with torch.inference_mode():
        generated = model.generate(
            encoder_outputs=encoder_outputs,
            forced_bos_token_id=forced_bos,
            max_length=96,
            num_beams=4,
            no_repeat_ngram_size=no_repeat_ngram_size,
            repetition_penalty=repetition_penalty,
        )
    return list(tokenizer.batch_decode(generated, skip_special_tokens=True))


def select_qualitative_bubbles(
    bubble_rows: list[dict[str, Any]],
    panel_by_uid: dict[str, dict[str, Any]],
    split: str,
    count: int,
) -> list[int]:
    single_ids: list[int] = []
    multi_ids: list[int] = []
    seen_panels: set[str] = set()
    for idx, row in enumerate(bubble_rows):
        if row["split"] != split:
            continue
        p_uid = row["panel_uid"]
        if p_uid in seen_panels:
            continue
        seen_panels.add(p_uid)
        if int(panel_by_uid[p_uid]["num_bubbles"]) == 1:
            single_ids.append(idx)
        else:
            multi_ids.append(idx)

    half = count // 2
    selected = single_ids[:half] + multi_ids[: count - half]
    if len(selected) < count:
        extras = [i for i in single_ids + multi_ids if i not in selected]
        selected.extend(extras[: count - len(selected)])
    return selected


def render_masking_spotcheck(
    processed_dir: Path,
    bubble_indices: list[int],
    bubble_rows: list[dict[str, Any]],
    panel_by_uid: dict[str, dict[str, Any]],
    decoded_texts: list[str],
    out_path: Path,
    panel_size: int = 256,
    pad_frac: float = 0.08,
) -> None:
    text_col_w = 460
    pad = 12
    row_h = panel_size + pad
    canvas_w = panel_size * 3 + text_col_w + pad * 5
    canvas_h = 36 + len(bubble_indices) * row_h + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)

    headers = [
        (pad, "Unmasked"),
        (pad * 2 + panel_size, "Single-Bubble Masked"),
        (pad * 3 + panel_size * 2, "All-Bubble Masked"),
        (pad * 4 + panel_size * 3, "OCR Text vs. SONAR Round-Trip"),
    ]
    for hx, title in headers:
        draw.text((hx + 4, 10), title, fill=(235, 235, 245))

    for row_i, (b_idx, decoded) in enumerate(zip(bubble_indices, decoded_texts, strict=True)):
        row = bubble_rows[b_idx]
        panel = panel_by_uid[row["panel_uid"]]
        img = Image.open(processed_dir / panel["image_path"]).convert("RGB")
        single_masked = mask_panel_boxes(img, [row["bbox_norm"]], pad_frac=pad_frac)
        all_masked = mask_panel_boxes(img, panel["all_text_boxes"], pad_frac=pad_frac)

        y = 36 + row_i * row_h
        for col_i, im in enumerate([img, single_masked, all_masked]):
            x = pad + col_i * (panel_size + pad)
            canvas.paste(im.resize((panel_size, panel_size), Image.Resampling.LANCZOS), (x, y))

        tx = pad * 4 + panel_size * 3
        ocr_str = str(row["ocr_text"])
        lines = [
            f"[{row['split']}] {row['bubble_uid']} (bubbles={panel['num_bubbles']})",
            "",
            "OCR:",
            *[ocr_str[i : i + 54] for i in range(0, min(len(ocr_str), 216), 54)],
            "",
            "SONAR decode:",
            *[decoded[i : i + 54] for i in range(0, min(len(decoded), 216), 54)],
        ]
        draw.multiline_text((tx, y + 6), "\n".join(lines), fill=(230, 230, 235), spacing=4)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build frozen CD-JEPA eval manifests, centroid baselines, and SONAR checks."
    )
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--sonar-decoder-id", type=str, default=SONAR_DECODER_ID)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pad-frac", type=float, default=0.08)
    return parser.parse_args()


def run_build_eval(
    processed_dir: Path,
    sonar_decoder_id: str = SONAR_DECODER_ID,
    seed: int = 42,
    pad_frac: float = 0.08,
) -> None:
    eval_dir = processed_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    panel_rows = pq.read_table(processed_dir / "panels.parquet").to_pylist()
    bubble_rows = pq.read_table(processed_dir / "bubbles.parquet").to_pylist()
    sonar_embs = load_file(str(processed_dir / "sonar_embeddings.safetensors"))["embeddings"]

    panel_by_uid = {row["panel_uid"]: row for row in panel_rows}
    panel_idx_by_uid = {row["panel_uid"]: idx for idx, row in enumerate(panel_rows)}

    train_indices = [idx for idx, row in enumerate(bubble_rows) if row["split"] == "manga_train"]
    train_centroid = sonar_embs[train_indices].mean(dim=0)

    baselines: dict[str, Any] = {
        "train_bubble_count": len(train_indices),
        "sonar_dim": int(sonar_embs.shape[1]),
        "train_embedding_std_mean": float(sonar_embs[train_indices].std(dim=0).mean().item()),
        "splits": {},
    }

    for split_i, split in enumerate(EVAL_SPLITS):
        split_items = [
            (idx, str(row["page_id"]), str(row["ocr_text"]))
            for idx, row in enumerate(bubble_rows)
            if row["split"] == split
        ]
        dist_10 = sample_cloze_distractors(split_items, num_distractors=9, seed=seed + split_i)
        dist_50 = sample_cloze_distractors(
            split_items, num_distractors=49, seed=seed + 100 + split_i
        )

        cloze_rows = [
            {
                "bubble_idx": b_idx,
                "panel_idx": panel_idx_by_uid[bubble_rows[b_idx]["panel_uid"]],
                "bubble_uid": bubble_rows[b_idx]["bubble_uid"],
                "panel_uid": bubble_rows[b_idx]["panel_uid"],
                "distractors_10": dist_10[b_idx],
                "distractors_50": dist_50[b_idx],
            }
            for b_idx, _, _ in split_items
        ]
        pq.write_table(pa.Table.from_pylist(cloze_rows), eval_dir / f"cloze_{split}.parquet")

        target_ids = [r["bubble_idx"] for r in cloze_rows]
        centroid_preds = train_centroid.unsqueeze(0).expand(len(target_ids), -1)
        m10 = evaluate_cloze_retrieval(
            centroid_preds,
            sonar_embs,
            target_ids,
            [r["distractors_10"] for r in cloze_rows],
        )
        m50 = evaluate_cloze_retrieval(
            centroid_preds,
            sonar_embs,
            target_ids,
            [r["distractors_50"] for r in cloze_rows],
        )
        baselines["splits"][split] = {
            "num_bubbles": len(target_ids),
            "centroid_1in10": m10,
            "centroid_1in50": m50,
        }
        print(
            f"[{split:10s}] n={len(target_ids):4d} | Centroid 1-in-10 R@1={m10['recall_at_1']:.3f} "
            f"R@5={m10['recall_at_5']:.3f} MRR={m10['mrr']:.3f} | "
            f"1-in-50 R@1={m50['recall_at_1']:.3f}"
        )

    (eval_dir / "baselines.json").write_text(json.dumps(baselines, indent=2) + "\n")

    qual_manga = select_qualitative_bubbles(bubble_rows, panel_by_uid, "manga_test", count=8)
    qual_comix = select_qualitative_bubbles(bubble_rows, panel_by_uid, "comix_test", count=8)
    qual_all = qual_manga + qual_comix
    (eval_dir / "qualitative_test.json").write_text(
        json.dumps({"manga_test": qual_manga, "comix_test": qual_comix}, indent=2) + "\n"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    decoded = decode_sonar_vectors(sonar_embs[qual_all], sonar_decoder_id, device=device)

    roundtrip_records = []
    print("\nSONAR round-trip verification (ground-truth E_SONAR(t) -> decoded text):")
    for b_idx, dec in zip(qual_all, decoded, strict=True):
        row = bubble_rows[b_idx]
        rec = {
            "split": row["split"],
            "bubble_uid": row["bubble_uid"],
            "ocr_text": row["ocr_text"],
            "sonar_decoded": dec,
        }
        roundtrip_records.append(rec)
        print(f"  [{row['split']}] OCR: {row['ocr_text']!r} -> DEC: {dec!r}")

    (eval_dir / "sonar_roundtrip.json").write_text(json.dumps(roundtrip_records, indent=2) + "\n")

    spot_indices = qual_manga[:4] + qual_comix[:4]
    spot_decoded = decoded[:4] + decoded[len(qual_manga) : len(qual_manga) + 4]
    spot_path = eval_dir / "masking_spotcheck.png"
    render_masking_spotcheck(
        processed_dir=processed_dir,
        bubble_indices=spot_indices,
        bubble_rows=bubble_rows,
        panel_by_uid=panel_by_uid,
        decoded_texts=spot_decoded,
        out_path=spot_path,
        pad_frac=pad_frac,
    )
    print(f"\nSaved visual spot-check sheet to {spot_path}")

    norms = np.linalg.norm(sonar_embs[train_indices].numpy(), axis=1)
    print(
        f"Train SONAR L2 norms: mean={norms.mean():.3f}, std={norms.std():.3f}, "
        f"min={norms.min():.3f}, max={norms.max():.3f}"
    )


def main() -> None:
    args = parse_args()
    run_build_eval(
        processed_dir=args.processed_dir,
        sonar_decoder_id=args.sonar_decoder_id,
        seed=args.seed,
        pad_frac=args.pad_frac,
    )


if __name__ == "__main__":
    main()
