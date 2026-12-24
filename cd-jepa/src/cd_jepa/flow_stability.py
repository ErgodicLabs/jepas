import random
from collections import deque
from pathlib import Path
from statistics import median

import pyarrow.parquet as pq
import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader, Subset

from cd_jepa.flow_model import FlowPageContextModel
from cd_jepa.page_context import PageContextDialogueDataset

PROBE_MODE = "bidirectional_infill"
PROBE_FOLLOWUP = 10


class LossSpikes:
    def __init__(self, window: int = 32) -> None:
        self.history: deque[float] = deque(maxlen=window)

    def observe(self, loss: float) -> tuple[float | None, bool]:
        excess, spike = None, False
        if len(self.history) == self.history.maxlen:
            center = median(self.history)
            mad = median(abs(x - center) for x in self.history)
            excess = loss - center
            spike = excess > max(0.05, 5 * 1.4826 * mad)
        self.history.append(loss)
        return excess, spike


def cloze_hits(predictions: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
    scores = (normalize(predictions.float())[:, None] * candidates).sum(dim=-1)
    return ~(scores[:, 1:] > scores[:, :1]).any(dim=-1)


class FlowRetrievalProbe:
    def __init__(
        self,
        processed_dir: Path,
        model: FlowPageContextModel,
        patches: torch.Tensor,
        sonar_bank: torch.Tensor,
        size: int,
    ) -> None:
        self.model = model
        device = patches.device
        self.device = device
        dataset = PageContextDialogueDataset(
            processed_dir=processed_dir,
            split="manga_val",
            mode=PROBE_MODE,
            sonar_scale=model.config.sonar_scale,
            skip_image=True,
        )
        indices = sorted(random.Random(0).sample(range(len(dataset)), min(size, len(dataset))))
        loader = DataLoader(
            Subset(dataset, indices), batch_size=32, generator=torch.Generator().manual_seed(0)
        )
        rows = pq.read_table(processed_dir / "eval" / "cloze_manga_val.parquet").to_pylist()
        distractors = {int(row["bubble_idx"]): row["distractors_50"] for row in rows}
        keys = (
            "box_norm",
            "ctx_panel_embs",
            "ctx_panel_rel_pos",
            "ctx_panel_state",
            "ctx_panel_valid",
            "sib_sonar_embs",
            "sib_boxes",
            "sib_rel_order",
            "sib_valid",
        )
        self.batches: list[tuple[dict[str, torch.Tensor], torch.Tensor]] = []
        self.count = len(indices)
        for batch in loader:
            inputs = {key: batch[key].to(device) for key in keys}
            inputs["patch_tokens"] = patches[batch["panel_idx"].to(device)]
            ids = [[idx, *distractors[idx]] for idx in batch["bubble_idx"].tolist()]
            candidates = normalize(
                sonar_bank[torch.tensor(ids, dtype=torch.long)].float(), dim=-1
            ).to(device)
            self.batches.append((inputs, candidates))

    @torch.no_grad()
    def recall(self) -> float:
        was_training = self.model.training
        self.model.eval()
        hits = torch.zeros((), dtype=torch.long, device=self.device)
        try:
            for inputs, candidates in self.batches:
                with torch.amp.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.device.type == "cuda",
                ):
                    _, predicted = self.model.encode_context(**inputs)
                native = self.model.context_predictor.to_sonar_space(predicted.float())
                hits += cloze_hits(native, candidates).sum()
        finally:
            self.model.train(was_training)
        return float(hits.item()) / self.count
