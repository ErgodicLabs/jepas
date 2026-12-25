import pytest
import torch

from cd_jepa.losses import effective_rank


def test_effective_rank_inside_bf16_autocast() -> None:
    embeddings = torch.randn(8, 16)
    expected = effective_rank(embeddings)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        assert effective_rank(embeddings) == pytest.approx(expected)
