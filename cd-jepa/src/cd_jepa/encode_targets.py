import argparse
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch
from PIL import Image
from safetensors.torch import save_file
from tqdm import tqdm
from transformers import AutoModel, AutoProcessor, AutoTokenizer
from transformers.models.m2m_100.modeling_m2m_100 import M2M100Encoder

from cd_jepa.masking import mask_panel_boxes

SONAR_ENCODER_ID = "cointegrated/SONAR_200_text_encoder"
SIGLIP2_MODEL_ID = "google/siglip2-base-patch16-384"


def extract_feature_tensor(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "pooler_output") and isinstance(output.pooler_output, torch.Tensor):
        return output.pooler_output
    raise TypeError(f"Unexpected feature output type: {type(output)}")


def encode_sonar_texts(
    texts: list[str],
    model_id: str,
    batch_size: int,
    device: torch.device,
    src_lang: str = "eng_Latn",
) -> torch.Tensor:
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.src_lang = src_lang
    encoder = M2M100Encoder.from_pretrained(model_id).to(device)
    encoder.eval()

    chunks: list[torch.Tensor] = []
    for start in tqdm(range(0, len(texts), batch_size), desc="SONAR text encoding"):
        batch_texts = texts[start : start + batch_size]
        encoded = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,
        ).to(device)

        with torch.inference_mode():
            hidden = encoder(**encoded).last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            # SONAR defines sentence embeddings as unnormalized mean pooling over non-pad tokens.
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        chunks.append(pooled.float().cpu())

    return torch.cat(chunks, dim=0)


def encode_siglip_masked_panels(
    processed_dir: Path,
    panel_rows: list[dict[str, Any]],
    model_id: str,
    batch_size: int,
    pad_frac: float,
    device: torch.device,
) -> torch.Tensor:
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id, torch_dtype=torch.bfloat16).to(device)
    model.eval()

    chunks: list[torch.Tensor] = []
    for start in tqdm(range(0, len(panel_rows), batch_size), desc="SigLIP2 panel anchor"):
        batch_rows = panel_rows[start : start + batch_size]
        images = []
        for row in batch_rows:
            img = Image.open(processed_dir / row["image_path"]).convert("RGB")
            masked = mask_panel_boxes(img, row["all_text_boxes"], pad_frac=pad_frac)
            images.append(masked)

        inputs = processor(images=images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device=device, dtype=torch.bfloat16)

        with torch.inference_mode():
            feats = extract_feature_tensor(model.get_image_features(pixel_values=pixel_values))
        chunks.append(feats.float().cpu())

    return torch.cat(chunks, dim=0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Precompute frozen SONAR dialogue targets and SigLIP2 panel references."
    )
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--sonar-model-id", type=str, default=SONAR_ENCODER_ID)
    parser.add_argument("--siglip-model-id", type=str, default=SIGLIP2_MODEL_ID)
    parser.add_argument("--sonar-batch-size", type=int, default=128)
    parser.add_argument("--siglip-batch-size", type=int, default=64)
    parser.add_argument("--pad-frac", type=float, default=0.08)
    return parser.parse_args()


def run_encode_targets(
    processed_dir: Path,
    sonar_model_id: str = SONAR_ENCODER_ID,
    siglip_model_id: str = SIGLIP2_MODEL_ID,
    sonar_batch_size: int = 128,
    siglip_batch_size: int = 64,
    pad_frac: float = 0.08,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bubble_rows = pq.read_table(processed_dir / "bubbles.parquet").to_pylist()
    texts = [str(row["ocr_text"]) for row in bubble_rows]
    sonar_embs = encode_sonar_texts(
        texts=texts,
        model_id=sonar_model_id,
        batch_size=sonar_batch_size,
        device=device,
    )
    sonar_path = processed_dir / "sonar_embeddings.safetensors"
    save_file({"embeddings": sonar_embs}, str(sonar_path))
    print(f"Saved SONAR embeddings: {tuple(sonar_embs.shape)} -> {sonar_path}")

    panel_rows = pq.read_table(processed_dir / "panels.parquet").to_pylist()
    siglip_embs = encode_siglip_masked_panels(
        processed_dir=processed_dir,
        panel_rows=panel_rows,
        model_id=siglip_model_id,
        batch_size=siglip_batch_size,
        pad_frac=pad_frac,
        device=device,
    )
    siglip_path = processed_dir / "siglip_ref.safetensors"
    save_file({"embeddings": siglip_embs}, str(siglip_path))
    print(f"Saved SigLIP2 reference embeddings: {tuple(siglip_embs.shape)} -> {siglip_path}")


def main() -> None:
    args = parse_args()
    run_encode_targets(
        processed_dir=args.processed_dir,
        sonar_model_id=args.sonar_model_id,
        siglip_model_id=args.siglip_model_id,
        sonar_batch_size=args.sonar_batch_size,
        siglip_batch_size=args.siglip_batch_size,
        pad_frac=args.pad_frac,
    )


if __name__ == "__main__":
    main()
