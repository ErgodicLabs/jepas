"""Train the pure-cosine dialogue JEPA, select on val, and evaluate once on test."""

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from manga_dialogue_jepa.cloze import cloze_metrics, sample_distractors
from manga_dialogue_jepa.model import DialoguePredictor

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
CLOZE_K = (9, 49)


class Split:
    def __init__(self, data: Path, name: str, limit: int | None, device: torch.device) -> None:
        bubbles = [json.loads(line) for line in open(data / "bubbles.jsonl")]
        rows = [i for i, b in enumerate(bubbles) if b["split"] == name][:limit]
        self.texts: list[str] = [bubbles[i]["text"] for i in rows]
        self.page_ids: list[str] = [bubbles[i]["page_id"] for i in rows]
        self.panel_index = torch.tensor([bubbles[i]["panel_index"] for i in rows], device=device)
        self.boxes = torch.from_numpy(np.load(data / "boxes.npy")[rows]).to(device)
        self.targets = torch.from_numpy(np.load(data / "embeddings.npy")[rows]).to(device)

    def __len__(self) -> int:
        return len(self.texts)


def to_pixels(panels: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    x = panels[index].permute(0, 3, 1, 2).float() / 255.0
    return (x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)


@torch.no_grad()
def predict(
    model: DialoguePredictor, panels: torch.Tensor, split: Split, batch: int
) -> torch.Tensor:
    model.eval()
    out = []
    for s in range(0, len(split), batch):
        sl = slice(s, s + batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model(to_pixels(panels, split.panel_index[sl]), split.boxes[sl]))
    model.train()
    return torch.cat(out)


def evaluate(
    predictions: torch.Tensor, split: Split, distractors: dict[int, np.ndarray]
) -> dict[str, float]:
    result = {"cos": (predictions * split.targets).sum(-1).mean().item()}
    for k, d in distractors.items():
        for name, value in cloze_metrics(predictions, split.targets, d).items():
            result[f"k{k}_{name}"] = value
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--frozen-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--encoder-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--limit", type=int, default=None, help="cap bubbles per split (smoke tests)"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")

    panels = torch.from_numpy(np.load(args.data / "panels.npy")).to(device)
    train, val, test = (Split(args.data, s, args.limit, device) for s in ("train", "val", "test"))
    distractors = {
        name: {k: sample_distractors(split.texts, k, seed=1000 + k) for k in CLOZE_K}
        for name, split in (("val", val), ("test", test))
    }

    centroid = F.normalize(train.targets.mean(0), dim=-1)
    baselines = {
        name: evaluate(centroid.expand(len(split), -1), split, distractors[name])
        for name, split in (("val", val), ("test", test))
    }
    print(
        json.dumps({"sizes": [len(train), len(val), len(test)], "centroid": baselines}), flush=True
    )

    model = DialoguePredictor().to(device)
    head_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": head_params, "lr": args.lr},
            {"params": list(model.encoder.parameters()), "lr": 0.0},
        ],
        weight_decay=args.weight_decay,
    )
    steps_per_epoch = math.ceil(len(train) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs

    warmup: int = args.warmup_steps

    def lr_scale(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * progress))

    log: list[dict[str, Any]] = []
    best = -1.0
    step = 0
    for epoch in range(args.epochs):
        frozen = epoch < args.frozen_epochs
        model.encoder.requires_grad_(not frozen)
        t0, losses = time.time(), []
        for idx in torch.split(torch.randperm(len(train), device=device), args.batch_size):
            scale = lr_scale(step)
            optimizer.param_groups[0]["lr"] = args.lr * scale
            optimizer.param_groups[1]["lr"] = 0.0 if frozen else args.encoder_lr * scale
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(to_pixels(panels, train.panel_index[idx]), train.boxes[idx])
            loss = (1 - (pred * train.targets[idx]).sum(-1)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            step += 1
        val_metrics = evaluate(predict(model, panels, val, 256), val, distractors["val"])
        entry = {
            "epoch": epoch,
            "frozen": frozen,
            "train_loss": float(np.mean(losses)),
            "seconds": round(time.time() - t0, 1),
            "val": val_metrics,
        }
        log.append(entry)
        print(json.dumps(entry), flush=True)
        if val_metrics["k49_mrr"] > best:
            best = val_metrics["k49_mrr"]
            torch.save(model.state_dict(), args.out / "best.pt")

    model.load_state_dict(torch.load(args.out / "best.pt", weights_only=True))
    best_epoch = max(log, key=lambda e: e["val"]["k49_mrr"])["epoch"]
    test_pred = predict(model, panels, test, 256)
    test_metrics = evaluate(test_pred, test, distractors["test"])

    bank = test.targets
    top3 = (test_pred @ bank.T).topk(3, dim=-1).indices.cpu().tolist()
    examples = [
        {
            "page_id": test.page_ids[i],
            "truth": test.texts[i],
            "nearest": [test.texts[j] for j in top3[i]],
        }
        for i in range(0, len(test), max(1, len(test) // 30))
    ]
    summary = {
        "args": {k: str(v) for k, v in vars(args).items()},
        "sizes": {"train": len(train), "val": len(val), "test": len(test)},
        "best_epoch": best_epoch,
        "chance": {f"k{k}_r1": 1 / (k + 1) for k in CLOZE_K}
        | {f"k{k}_r5": 5 / (k + 1) for k in CLOZE_K},
        "centroid": baselines,
        "test": test_metrics,
        "epochs": log,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.out / "examples.json").write_text(json.dumps(examples, indent=2))
    print(json.dumps({"best_epoch": best_epoch, "test": test_metrics}), flush=True)


if __name__ == "__main__":
    main()
