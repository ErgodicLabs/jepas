"""Frozen image encoders, each giving one vector per image in its native (unnormalized) space."""

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel


class FrozenEncoder:
    """SigLIP-family models (SigLIP 2, MedSigLIP) use their pooled image head, the same vector
    their text tower is aligned to. Other models (DINOv2) use their pooled class token."""

    def __init__(self, model_id: str, device: str):
        self.model_id = model_id
        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id, dtype=torch.float32).to(device)
        self.model.eval()
        self.siglip = hasattr(self.model, "get_image_features")

    @torch.no_grad()
    def encode(self, images: list[np.ndarray], batch_size: int = 64) -> np.ndarray:
        out = []
        for start in range(0, len(images), batch_size):
            batch = [Image.fromarray(x).convert("RGB") for x in images[start : start + batch_size]]
            pixels = self.processor(images=batch, return_tensors="pt")["pixel_values"]
            pixels = pixels.to(self.device)
            if self.siglip:
                # recent transformers wrap the image embedding in pooler_output
                features = self.model.get_image_features(pixel_values=pixels).pooler_output
            else:
                features = self.model(pixel_values=pixels).pooler_output
            out.append(features.float().cpu().numpy())
        return np.concatenate(out)


def short_name(model_id: str) -> str:
    return model_id.split("/")[-1]
