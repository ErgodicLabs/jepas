import torch
import torch.nn.functional as F

from manga_dialogue_jepa.cloze import cloze_metrics, sample_distractors
from manga_dialogue_jepa.prepare import keep_text, split_of


def test_distractors_exclude_same_text() -> None:
    texts = ["Huh?", "huh?", "Wow!", "Run!", "Stop", "Again", "Who?"]
    d = sample_distractors(texts, 3, seed=0)
    for i, row in enumerate(d):
        assert len(set(row.tolist())) == 3
        assert all(texts[j].lower() != texts[i].lower() for j in row)


def test_perfect_predictions_rank_first() -> None:
    targets = F.normalize(torch.randn(20, 8), dim=-1)
    d = sample_distractors([str(i) for i in range(20)], 9, seed=0)
    assert cloze_metrics(targets, targets, d) == {"r1": 1.0, "r5": 1.0, "mrr": 1.0}


def test_split_is_deterministic() -> None:
    assert split_of("page-a") == split_of("page-a")
    assert {split_of(f"p{i}") for i in range(200)} == {"train", "val", "test"}


def test_keep_text_filters() -> None:
    assert keep_text("Hello", 0.9)
    assert not keep_text("Hi", 0.9)
    assert not keep_text("Hello", 0.4)
    assert not keep_text(None, 0.9)
