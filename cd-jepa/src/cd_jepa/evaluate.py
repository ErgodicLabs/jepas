import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from tqdm import tqdm

from cd_jepa.build_eval import (
    EVAL_SPLITS,
    SONAR_DECODER_ID,
    decode_sonar_vectors,
    evaluate_cloze_retrieval,
    rescale_embeddings_to_norm,
)
from cd_jepa.dataset import ComicDialogueDataset
from cd_jepa.losses import effective_rank
from cd_jepa.masking import mask_panel_boxes
from cd_jepa.model import CDJepaConfig, CDJepaModel


def load_checkpoint_model(checkpoint_path: Path, device: torch.device) -> CDJepaModel:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = CDJepaConfig(**payload["model_config"])
    model = CDJepaModel(config=config)
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def pairwise_cosine_correlation(vec_a: torch.Tensor, vec_b: torch.Tensor) -> float:
    max_n = min(512, vec_a.shape[0])
    norm_a = F.normalize(vec_a[:max_n].float(), dim=-1)
    norm_b = F.normalize(vec_b[:max_n].float(), dim=-1)
    sim_a = norm_a @ norm_a.T
    sim_b = norm_b @ norm_b.T
    mask = ~torch.eye(max_n, dtype=torch.bool)
    flat_a = sim_a[mask]
    flat_b = sim_b[mask]
    centered_a = flat_a - flat_a.mean()
    centered_b = flat_b - flat_b.mean()
    denom = centered_a.norm() * centered_b.norm()
    if float(denom.item()) <= 1e-12:
        return 0.0
    return float((centered_a @ centered_b / denom).item())


def evaluate_split(
    model: CDJepaModel,
    processed_dir: Path,
    split: str,
    device: torch.device,
    batch_size: int = 64,
    num_workers: int = 4,
) -> tuple[dict[str, Any], dict[str, torch.Tensor], list[int]]:
    dataset = ComicDialogueDataset(processed_dir=processed_dir, split=split)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    cloze_rows = pq.read_table(processed_dir / "eval" / f"cloze_{split}.parquet").to_pylist()
    cloze_by_bubble = {int(r["bubble_idx"]): r for r in cloze_rows}

    delta_single_list: list[torch.Tensor] = []
    delta_all_list: list[torch.Tensor] = []
    pred_list: list[torch.Tensor] = []
    e_masked_list: list[torch.Tensor] = []
    v_unmasked_list: list[torch.Tensor] = []
    v_single_list: list[torch.Tensor] = []
    t_unmasked_list: list[torch.Tensor] = []
    t_masked_list: list[torch.Tensor] = []
    num_bubbles_list: list[torch.Tensor] = []
    target_list: list[torch.Tensor] = []
    panel_sum_list: list[torch.Tensor] = []
    siglip_ref_list: list[torch.Tensor] = []
    bubble_ids: list[int] = []

    model.eval()
    use_amp = device.type == "cuda"
    with torch.inference_mode():
        for batch in tqdm(loader, desc=f"Eval {split}", leave=False):
            img_u = batch["img_unmasked"].to(device, non_blocking=True)
            img_s = batch["img_single_masked"].to(device, non_blocking=True)
            img_a = batch["img_all_masked"].to(device, non_blocking=True)
            box = batch["box_norm"].to(device, non_blocking=True)

            bsz = img_u.shape[0]
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                stacked_embs, stacked_patches = model.encode_panel(
                    torch.cat([img_u, img_s, img_a], dim=0)
                )
                e_u = stacked_embs[:bsz]
                e_s = stacked_embs[bsz : 2 * bsz]
                e_a = stacked_embs[2 * bsz :]
                patches_a = stacked_patches[2 * bsz :]
                pred_std = model.predict_dialogue(patches_a, box)

            v_u, t_u = model.split_panel_emb(e_u)
            v_s, t_s = model.split_panel_emb(e_s)
            v_a, t_a = model.split_panel_emb(e_a)

            delta_single = model.to_sonar_space(t_u.float() - t_s.float()).cpu()
            delta_all = model.to_sonar_space(t_u.float() - t_a.float()).cpu()
            pred_sonar = model.to_sonar_space(pred_std.float()).cpu()

            delta_single_list.append(delta_single)
            delta_all_list.append(delta_all)
            pred_list.append(pred_sonar)
            e_masked_list.append(v_a.float().cpu())
            if model.is_direct_sum():
                v_unmasked_list.append(v_u.float().cpu())
                v_single_list.append(v_s.float().cpu())
                t_unmasked_list.append(model.to_sonar_space(t_u.float()).cpu())
                t_masked_list.append(model.to_sonar_space(t_a.float()).cpu())
                num_bubbles_list.append(batch["num_bubbles"].long())
            target_list.append(batch["target_sonar"].float())
            panel_sum_list.append(batch["panel_sonar_sum"].float())
            siglip_ref_list.append(batch["siglip_ref"].float())
            bubble_ids.extend(int(x) for x in batch["bubble_idx"].tolist())

    delta_single_all = torch.cat(delta_single_list, dim=0)
    delta_all_all = torch.cat(delta_all_list, dim=0)
    pred_all = torch.cat(pred_list, dim=0)
    e_masked_all = torch.cat(e_masked_list, dim=0)
    targets = torch.cat(target_list, dim=0)
    panel_sums = torch.cat(panel_sum_list, dim=0)
    siglip_refs = torch.cat(siglip_ref_list, dim=0)

    sonar_bank = load_file(str(processed_dir / "sonar_embeddings.safetensors"))["embeddings"]
    dist_10 = [cloze_by_bubble[b_id]["distractors_10"] for b_id in bubble_ids]
    dist_50 = [cloze_by_bubble[b_id]["distractors_50"] for b_id in bubble_ids]

    homo_cos = float(F.cosine_similarity(delta_single_all, targets, dim=-1).mean().item())
    homo_rel_l2 = float(
        ((delta_single_all - targets).norm(dim=-1) / targets.norm(dim=-1).clamp(min=1e-8))
        .mean()
        .item()
    )
    homo_all_cos = float(F.cosine_similarity(delta_all_all, panel_sums, dim=-1).mean().item())
    pred_cos = float(F.cosine_similarity(pred_all, targets, dim=-1).mean().item())
    pred_rel_l2 = float(
        ((pred_all - targets).norm(dim=-1) / targets.norm(dim=-1).clamp(min=1e-8)).mean().item()
    )

    metrics: dict[str, Any] = {
        "split": split,
        "num_bubbles": len(bubble_ids),
        "homomorphic_single": {
            "cosine": homo_cos,
            "rel_l2": homo_rel_l2,
            "cloze_1in10": evaluate_cloze_retrieval(
                delta_single_all, sonar_bank, bubble_ids, dist_10, metric="cosine"
            ),
            "cloze_1in50": evaluate_cloze_retrieval(
                delta_single_all, sonar_bank, bubble_ids, dist_50, metric="cosine"
            ),
            "cloze_1in10_l2": evaluate_cloze_retrieval(
                delta_single_all, sonar_bank, bubble_ids, dist_10, metric="l2"
            ),
            "cloze_1in50_l2": evaluate_cloze_retrieval(
                delta_single_all, sonar_bank, bubble_ids, dist_50, metric="l2"
            ),
        },
        "homomorphic_all": {
            "cosine": homo_all_cos,
        },
        "visual_pred": {
            "cosine": pred_cos,
            "rel_l2": pred_rel_l2,
            "cloze_1in10": evaluate_cloze_retrieval(
                pred_all, sonar_bank, bubble_ids, dist_10, metric="cosine"
            ),
            "cloze_1in50": evaluate_cloze_retrieval(
                pred_all, sonar_bank, bubble_ids, dist_50, metric="cosine"
            ),
            "cloze_1in10_l2": evaluate_cloze_retrieval(
                pred_all, sonar_bank, bubble_ids, dist_10, metric="l2"
            ),
            "cloze_1in50_l2": evaluate_cloze_retrieval(
                pred_all, sonar_bank, bubble_ids, dist_50, metric="l2"
            ),
        },
        "collapse": {
            "e_masked_std_mean": float(e_masked_all.std(dim=0).mean().item()),
            "e_masked_eff_rank": effective_rank(e_masked_all),
            "visual_anchor_corr": pairwise_cosine_correlation(e_masked_all, siglip_refs),
        },
    }
    vectors = {
        "delta_single": delta_single_all,
        "visual_pred": pred_all,
    }
    if model.is_direct_sum():
        v_unmasked_all = torch.cat(v_unmasked_list, dim=0)
        v_single_all = torch.cat(v_single_list, dim=0)
        t_unmasked_all = torch.cat(t_unmasked_list, dim=0)
        t_masked_all = torch.cat(t_masked_list, dim=0)
        num_bubbles_all = torch.cat(num_bubbles_list, dim=0)

        t_masked_ratio = float(
            (t_masked_all.norm(dim=-1).mean() / targets.norm(dim=-1).mean().clamp(min=1e-8)).item()
        )
        mf_all_cos = float(F.cosine_similarity(t_unmasked_all, panel_sums, dim=-1).mean().item())
        mf_all_rel_l2 = float(
            ((t_unmasked_all - panel_sums).norm(dim=-1) / panel_sums.norm(dim=-1).clamp(min=1e-8))
            .mean()
            .item()
        )
        v_inv_single = float(
            F.cosine_similarity(v_unmasked_all, v_single_all, dim=-1).mean().item()
        )
        v_inv_all = float(F.cosine_similarity(v_unmasked_all, e_masked_all, dim=-1).mean().item())
        v_u_anchor = pairwise_cosine_correlation(v_unmasked_all, siglip_refs)

        ortho_metrics: dict[str, Any] = {
            "t_masked_norm_ratio": t_masked_ratio,
            "mask_free_all_cosine": mf_all_cos,
            "mask_free_all_rel_l2": mf_all_rel_l2,
            "v_invariance_single_cos": v_inv_single,
            "v_invariance_all_cos": v_inv_all,
            "v_unmasked_anchor_corr": v_u_anchor,
        }
        single_indices = [i for i, nb in enumerate(num_bubbles_all.tolist()) if nb == 1]
        if single_indices:
            mf_s_vecs = t_unmasked_all[single_indices]
            mf_s_tgts = targets[single_indices]
            mf_s_bids = [bubble_ids[i] for i in single_indices]
            mf_s_d10 = [dist_10[i] for i in single_indices]
            mf_s_d50 = [dist_50[i] for i in single_indices]
            ortho_metrics["mask_free_single_bubble"] = {
                "count": len(single_indices),
                "cosine": float(F.cosine_similarity(mf_s_vecs, mf_s_tgts, dim=-1).mean().item()),
                "rel_l2": float(
                    ((mf_s_vecs - mf_s_tgts).norm(dim=-1) / mf_s_tgts.norm(dim=-1).clamp(min=1e-8))
                    .mean()
                    .item()
                ),
                "cloze_1in10": evaluate_cloze_retrieval(
                    mf_s_vecs, sonar_bank, mf_s_bids, mf_s_d10, metric="cosine"
                ),
                "cloze_1in50": evaluate_cloze_retrieval(
                    mf_s_vecs, sonar_bank, mf_s_bids, mf_s_d50, metric="cosine"
                ),
                "cloze_1in10_l2": evaluate_cloze_retrieval(
                    mf_s_vecs, sonar_bank, mf_s_bids, mf_s_d10, metric="l2"
                ),
                "cloze_1in50_l2": evaluate_cloze_retrieval(
                    mf_s_vecs, sonar_bank, mf_s_bids, mf_s_d50, metric="l2"
                ),
            }
        metrics["orthogonal_disentanglement"] = ortho_metrics
        vectors["mask_free_all"] = t_unmasked_all
    return metrics, vectors, bubble_ids


def top_k_retrieved_texts(
    query_vec: torch.Tensor,
    bank_vecs: torch.Tensor,
    bank_texts: list[str],
    k: int = 3,
) -> list[str]:
    norm_q = F.normalize(query_vec.float().unsqueeze(0), dim=-1)
    norm_b = F.normalize(bank_vecs.float(), dim=-1)
    sims = (norm_q @ norm_b.T).squeeze(0)
    top_indices = torch.topk(sims, k=min(k, len(bank_texts))).indices.tolist()
    return [bank_texts[i] for i in top_indices]


def render_eval_qualitative_grid(
    processed_dir: Path,
    records: list[dict[str, Any]],
    panel_by_uid: dict[str, dict[str, Any]],
    out_path: Path,
    panel_size: int = 240,
    pad_frac: float = 0.08,
) -> None:
    text_col_w = 560
    pad = 12
    row_h = panel_size + pad
    canvas_w = panel_size * 2 + text_col_w + pad * 4
    canvas_h = 36 + len(records) * row_h + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)

    draw.text((pad + 4, 10), "Unmasked Panel", fill=(235, 235, 245))
    draw.text((pad * 2 + panel_size + 4, 10), "All-Bubble Masked", fill=(235, 235, 245))
    draw.text(
        (pad * 3 + panel_size * 2 + 4, 10),
        "GT vs. Homomorphic Decode vs. Pure Visual JEPA Decode & Retrieval",
        fill=(235, 235, 245),
    )

    for row_i, rec in enumerate(records):
        panel = panel_by_uid[rec["panel_uid"]]
        img = Image.open(processed_dir / panel["image_path"]).convert("RGB")
        all_masked = mask_panel_boxes(img, panel["all_text_boxes"], pad_frac=pad_frac)

        y = 36 + row_i * row_h
        canvas.paste(img.resize((panel_size, panel_size), Image.Resampling.LANCZOS), (pad, y))
        canvas.paste(
            all_masked.resize((panel_size, panel_size), Image.Resampling.LANCZOS),
            (pad * 2 + panel_size, y),
        )

        tx = pad * 3 + panel_size * 2
        lines = [
            f"[{rec['split']}] {rec['bubble_uid']} "
            f"(homo_cos={rec['homo_cos']:.2f}, pred_cos={rec['pred_cos']:.2f})",
            f"GT: {rec['ocr_text'][:78]}",
            f"HOMO DEC: {rec['homo_decoded'][:72]}",
        ]
        if "mask_free_decoded" in rec:
            lines.append(f"NO-MASK ({rec['mask_free_cos']:.2f}): {rec['mask_free_decoded'][:64]}")
        lines.extend(
            [
                f"PRED DEC: {rec['pred_decoded'][:72]}",
                f"PRED NN1: {rec['pred_top3'][0][:72]}",
                f"PRED NN2: {rec['pred_top3'][1][:72]}",
            ]
        )
        draw.multiline_text((tx, y + 6), "\n".join(lines), fill=(230, 230, 235), spacing=5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def run_full_eval(
    checkpoint_path: Path,
    processed_dir: Path,
    output_dir: Path,
    splits: tuple[str, ...] = EVAL_SPLITS,
    sonar_decoder_id: str = SONAR_DECODER_ID,
    batch_size: int = 64,
    num_workers: int = 4,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_checkpoint_model(checkpoint_path, device=device)

    output_dir.mkdir(parents=True, exist_ok=True)
    panel_rows = pq.read_table(processed_dir / "panels.parquet").to_pylist()
    bubble_rows = pq.read_table(processed_dir / "bubbles.parquet").to_pylist()
    sonar_bank = load_file(str(processed_dir / "sonar_embeddings.safetensors"))["embeddings"]
    panel_by_uid = {row["panel_uid"]: row for row in panel_rows}

    all_metrics: dict[str, Any] = {
        "checkpoint": str(checkpoint_path),
        "model_config": asdict(model.config),
        "splits": {},
    }
    vectors_by_split: dict[str, dict[str, torch.Tensor]] = {}
    pos_by_split: dict[str, dict[int, int]] = {}

    for split in splits:
        split_metrics, split_vecs, bubble_ids = evaluate_split(
            model=model,
            processed_dir=processed_dir,
            split=split,
            device=device,
            batch_size=batch_size,
            num_workers=num_workers,
        )
        all_metrics["splits"][split] = split_metrics
        vectors_by_split[split] = split_vecs
        pos_by_split[split] = {b_id: i for i, b_id in enumerate(bubble_ids)}

        hs = split_metrics["homomorphic_single"]
        vp = split_metrics["visual_pred"]
        col = split_metrics["collapse"]
        print(
            f"[{split:10s}] "
            f"HOMO cos={hs['cosine']:.3f} R@1(10)={hs['cloze_1in10']['recall_at_1']:.3f} "
            f"L2@1(10)={hs['cloze_1in10_l2']['recall_at_1']:.3f} "
            f"R@1(50)={hs['cloze_1in50']['recall_at_1']:.3f} | "
            f"PRED cos={vp['cosine']:.3f} R@1(10)={vp['cloze_1in10']['recall_at_1']:.3f} "
            f"L2@1(10)={vp['cloze_1in10_l2']['recall_at_1']:.3f} "
            f"R@5(10)={vp['cloze_1in10']['recall_at_5']:.3f} "
            f"R@1(50)={vp['cloze_1in50']['recall_at_1']:.3f} | "
            f"eff_rank={col['e_masked_eff_rank']:.1f} vis_corr={col['visual_anchor_corr']:.3f}"
        )
        if "orthogonal_disentanglement" in split_metrics:
            od = split_metrics["orthogonal_disentanglement"]
            mfs = od.get("mask_free_single_bubble", {})
            mfs_r1 = mfs.get("cloze_1in10", {}).get("recall_at_1", 0.0)
            print(
                f"             ORTHO t_mask_ratio={od['t_masked_norm_ratio']:.3f} "
                f"mask_free_all_cos={od['mask_free_all_cosine']:.3f} "
                f"mask_free_1bub_R@1(10)={mfs_r1:.3f} "
                f"v_inv_all={od['v_invariance_all_cos']:.3f} "
                f"v_unmask_corr={od['v_unmasked_anchor_corr']:.3f}"
            )

    (output_dir / "eval_metrics.json").write_text(json.dumps(all_metrics, indent=2) + "\n")

    qual_path = processed_dir / "eval" / "qualitative_test.json"
    qual_spec = json.loads(qual_path.read_text())
    qual_items: list[tuple[str, int]] = []
    for split_name in ("manga_test", "comix_test"):
        if split_name in vectors_by_split:
            for b_id in qual_spec[split_name]:
                qual_items.append((split_name, int(b_id)))

    if qual_items:
        homo_vecs = torch.stack(
            [
                vectors_by_split[sp]["delta_single"][pos_by_split[sp][b_id]]
                for sp, b_id in qual_items
            ]
        )
        pred_vecs = torch.stack(
            [vectors_by_split[sp]["visual_pred"][pos_by_split[sp][b_id]] for sp, b_id in qual_items]
        )
        gt_vecs = torch.stack([sonar_bank[b_id] for _, b_id in qual_items])

        has_mask_free = all("mask_free_all" in vectors_by_split[sp] for sp, _ in qual_items)
        mf_vecs = (
            torch.stack(
                [
                    vectors_by_split[sp]["mask_free_all"][pos_by_split[sp][b_id]]
                    for sp, b_id in qual_items
                ]
            )
            if has_mask_free
            else None
        )

        # Free vision model from GPU before loading SONAR decoder for qualitative inspection.
        model.to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Match predicted/homomorphic vector norms to SONAR's native mean norm before decoding.
        mean_sonar_norm = float(sonar_bank.float().norm(dim=-1).mean().item())
        homo_vecs_decode = rescale_embeddings_to_norm(homo_vecs, mean_sonar_norm)
        pred_vecs_decode = rescale_embeddings_to_norm(pred_vecs, mean_sonar_norm)
        decode_chunks = [gt_vecs, homo_vecs_decode, pred_vecs_decode]
        if mf_vecs is not None:
            decode_chunks.append(rescale_embeddings_to_norm(mf_vecs, mean_sonar_norm))
        all_decode_in = torch.cat(decode_chunks, dim=0)
        all_decoded = decode_sonar_vectors(all_decode_in, sonar_decoder_id, device=device)
        n_q = len(qual_items)
        gt_decoded = all_decoded[:n_q]
        homo_decoded = all_decoded[n_q : 2 * n_q]
        pred_decoded = all_decoded[2 * n_q : 3 * n_q]
        mf_decoded = all_decoded[3 * n_q :] if mf_vecs is not None else None

        split_bank_cache: dict[str, tuple[torch.Tensor, list[str]]] = {}
        for sp in ("manga_test", "comix_test"):
            sp_ids = [idx for idx, r in enumerate(bubble_rows) if r["split"] == sp]
            split_bank_cache[sp] = (
                sonar_bank[sp_ids],
                [str(bubble_rows[idx]["ocr_text"]) for idx in sp_ids],
            )

        qual_records: list[dict[str, Any]] = []
        print("\nQualitative SONAR-decoded samples:")
        for idx, (sp, b_id) in enumerate(qual_items):
            row = bubble_rows[b_id]
            bank_vecs, bank_texts = split_bank_cache[sp]
            homo_cos = float(
                F.cosine_similarity(homo_vecs[idx : idx + 1], gt_vecs[idx : idx + 1]).item()
            )
            pred_cos = float(
                F.cosine_similarity(pred_vecs[idx : idx + 1], gt_vecs[idx : idx + 1]).item()
            )
            rec = {
                "split": sp,
                "bubble_idx": b_id,
                "bubble_uid": row["bubble_uid"],
                "panel_uid": row["panel_uid"],
                "ocr_text": row["ocr_text"],
                "gt_sonar_decoded": gt_decoded[idx],
                "homo_decoded": homo_decoded[idx],
                "pred_decoded": pred_decoded[idx],
                "homo_cos": homo_cos,
                "pred_cos": pred_cos,
                "homo_top3": top_k_retrieved_texts(homo_vecs[idx], bank_vecs, bank_texts, k=3),
                "pred_top3": top_k_retrieved_texts(pred_vecs[idx], bank_vecs, bank_texts, k=3),
            }
            if mf_vecs is not None and mf_decoded is not None:
                rec["mask_free_decoded"] = mf_decoded[idx]
                rec["mask_free_cos"] = float(
                    F.cosine_similarity(mf_vecs[idx : idx + 1], gt_vecs[idx : idx + 1]).item()
                )
            qual_records.append(rec)
            print(
                f"  [{sp}] GT: {rec['ocr_text']!r}\n"
                f"         HOMO ({homo_cos:.2f}): {rec['homo_decoded']!r}\n"
                f"         PRED ({pred_cos:.2f}): {rec['pred_decoded']!r} "
                f"| NN1: {rec['pred_top3'][0]!r}"
            )

        (output_dir / "eval_qualitative.json").write_text(json.dumps(qual_records, indent=2) + "\n")

        manga_recs = [r for r in qual_records if r["split"] == "manga_test"][:4]
        comix_recs = [r for r in qual_records if r["split"] == "comix_test"][:4]
        render_eval_qualitative_grid(
            processed_dir=processed_dir,
            records=manga_recs + comix_recs,
            panel_by_uid=panel_by_uid,
            out_path=output_dir / "eval_qualitative.png",
        )
        print(f"Saved qualitative evaluation grid to {output_dir / 'eval_qualitative.png'}")

    return all_metrics
