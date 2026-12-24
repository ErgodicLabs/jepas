import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from PIL import Image
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    PreTrainedTokenizerFast,
    Qwen3Config,
    Qwen3ForCausalLM,
    SiglipConfig,
    SiglipModel,
)

from cd_jepa.cli import generate_cli, handle_train_joint
from cd_jepa.model import CDJepaConfig, CDJepaModel
from cd_jepa.page_model import PageContextPredictor, PagePredictorConfig
from cd_jepa.train import TrainConfig, save_checkpoint
from cd_jepa.train_joint import JointTrainConfig, run_eval_joint, run_train_joint

SPLITS = ("manga_train", "manga_val", "comix_val", "manga_test", "comix_test")
SONAR_DIM = 16
VISUAL_DIM = 8
HIDDEN = 32


def write_data(root: Path) -> None:
    panels, bubbles = [], []
    for split in SPLITS:
        for i in range(4):
            uid = f"{split}_page_p{i:02d}"
            Image.new("RGB", (64, 64), (40 * i, 90, 120)).save(root / f"{uid}.png")
            box = [0.1, 0.1, 0.5, 0.4]
            panels.append(
                {
                    "panel_uid": uid,
                    "split": split,
                    "page_id": f"{split}_page",
                    "image_path": f"{uid}.png",
                    "all_text_boxes": [box],
                    "num_bubbles": 1,
                }
            )
            bubbles.append(
                {
                    "bubble_uid": f"{uid}_b00",
                    "panel_uid": uid,
                    "split": split,
                    "bbox_norm": box,
                    "ocr_text": "a hand grenade",
                }
            )
    pq.write_table(pa.Table.from_pylist(panels), root / "panels.parquet")
    pq.write_table(pa.Table.from_pylist(bubbles), root / "bubbles.parquet")
    save_file(
        {"embeddings": torch.randn(len(bubbles), SONAR_DIM)},
        str(root / "sonar_embeddings.safetensors"),
    )
    save_file(
        {"embeddings": torch.randn(len(panels), HIDDEN)}, str(root / "siglip_ref.safetensors")
    )
    (root / "eval").mkdir()
    for split in SPLITS[1:]:
        ids = [i for i, b in enumerate(bubbles) if b["split"] == split]
        rows = [
            {
                "bubble_idx": i,
                "distractors_10": [j for j in ids if j != i],
                "distractors_50": [j for j in ids if j != i],
            }
            for i in ids
        ]
        pq.write_table(pa.Table.from_pylist(rows), root / "eval" / f"cloze_{split}.parquet")
    qualitative = {
        sp: [i for i, b in enumerate(bubbles) if b["split"] == sp]
        for sp in ("manga_test", "comix_test")
    }
    (root / "eval" / "qualitative_test.json").write_text(json.dumps(qualitative))


def write_models(root: Path) -> tuple[Path, Path, str]:
    vision = {
        "hidden_size": HIDDEN,
        "intermediate_size": HIDDEN,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "image_size": 384,
        "patch_size": 64,
    }
    siglip_dir = root / "siglip"
    text = {**vision, "vocab_size": 16}
    SiglipModel(SiglipConfig(vision_config=vision, text_config=text)).save_pretrained(siglip_dir)

    llm_dir = root / "llm"
    words = ["<pad>", "<eos>", "<unk>", "a", "hand", "grenade", "Write", "the", ":"]
    tok = Tokenizer(WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tok, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>"
    ).save_pretrained(llm_dir)
    Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=len(words),
            hidden_size=32,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=8,
            pad_token_id=0,
            eos_token_id=1,
        )
    ).save_pretrained(llm_dir)

    encoder = CDJepaModel(
        CDJepaConfig(
            vision_model_id=str(siglip_dir),
            sonar_dim=SONAR_DIM,
            visual_dim=VISUAL_DIM,
            dual_pool=True,
            predictor_dim=16,
            predictor_layers=1,
            predictor_heads=4,
            sonar_scale=1.0,
        )
    )
    encoder_path = root / "encoder.pt"
    save_checkpoint(encoder_path, encoder, 1, {}, TrainConfig(processed_dir=root, output_dir=root))

    pred_cfg = PagePredictorConfig(
        vision_dim=HIDDEN,
        sonar_dim=SONAR_DIM,
        panel_emb_dim=VISUAL_DIM + SONAR_DIM,
        predictor_dim=16,
        predictor_layers=1,
        predictor_heads=4,
    )
    predictor_path = root / "predictor.pt"
    torch.save(
        {
            "predictor_config": pred_cfg.__dict__,
            "predictor_state_dict": PageContextPredictor(pred_cfg).state_dict(),
        },
        predictor_path,
    )
    return encoder_path, predictor_path, str(llm_dir)


@pytest.mark.parametrize(
    ("unfreeze_layers", "jepa_weight", "use_predictor"),
    [(0, 1.0, False), (0, 1.0, True), (1, 1.0, True), (1, 0.0, True)],
)
def test_train_and_eval_joint(
    tmp_path: Path, unfreeze_layers: int, jepa_weight: float, use_predictor: bool
) -> None:
    write_data(tmp_path)
    encoder_path, predictor_path, llm_id = write_models(tmp_path)
    cfg = JointTrainConfig(
        processed_dir=tmp_path,
        backbone_checkpoint=encoder_path,
        output_dir=tmp_path / "run",
        predictor_checkpoint=predictor_path if use_predictor else None,
        train_predictor=unfreeze_layers > 0,
        unfreeze_layers=unfreeze_layers,
        jepa_weight=jepa_weight,
        jepa_batch_size=2,
        llm_model_id=llm_id,
        epochs=1,
        batch_size=2,
        grad_accum=2,
        num_workers=0,
        lr_encoder=1e-3,
        lora_rank=2,
    )
    best = run_train_joint(cfg)

    before = torch.load(encoder_path, map_location="cpu", weights_only=False)["model_state_dict"]
    after = torch.load(
        tmp_path / "run" / "last_encoder.pt", map_location="cpu", weights_only=False
    )["model_state_dict"]
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    frozen_block = "vision_model.encoder.layers.0."
    open_block = "vision_model.encoder.layers.1."
    assert not any(k.startswith(frozen_block) for k in changed)
    assert any(k.startswith(open_block) for k in changed) == (unfreeze_layers > 0)
    # The retrieval head only moves when the encoder's own loss is on.
    assert any(k.startswith("panel_proj.") for k in changed) == (
        unfreeze_layers > 0 and jepa_weight > 0
    )

    metrics = run_eval_joint(best, tmp_path, tmp_path / "eval_out", num_workers=0, batch_size=2)
    assert set(metrics["ppl"]) == set(SPLITS[1:])
    assert set(metrics["retrieval"]) == set(SPLITS[1:])
    assert (tmp_path / "eval_out" / "eval_joint_page_strip.png").exists()


def test_train_joint_frozen_cache_and_projector_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_data(tmp_path)
    encoder_path, predictor_path, llm_id = write_models(tmp_path)
    from cd_jepa import train_joint as tj
    from cd_jepa.page_context import run_build_page_context, run_cache_panel_patches

    run_build_page_context(
        encoder_path, tmp_path, batch_size=4, num_workers=0, context_subdir="page_context_ortho"
    )
    patch_cache = run_cache_panel_patches(
        encoder_path,
        tmp_path,
        patch_pool=2,
        batch_size=4,
        num_workers=0,
        context_subdir="page_context_ortho",
    )
    cfg = JointTrainConfig(
        processed_dir=tmp_path,
        backbone_checkpoint=encoder_path,
        output_dir=tmp_path / "run_r0",
        predictor_checkpoint=predictor_path,
        context_subdir="page_context_ortho",
        patch_cache=patch_cache,
        unfreeze_layers=0,
        llm_model_id=llm_id,
        epochs=2,
        batch_size=2,
        grad_accum=2,
        num_workers=0,
        lora_rank=0,
    )
    best = run_train_joint(cfg)
    payload = torch.load(best, map_location="cpu", weights_only=False)
    assert payload["trainable_state"]["lora"] == {}
    assert not (tmp_path / "run_r0" / "page_context").exists()

    def fake_sonar(texts: list[str], **_kwargs: object) -> torch.Tensor:
        g = torch.Generator().manual_seed(0)
        return torch.randn((len(texts), SONAR_DIM), generator=g)

    monkeypatch.setattr(tj, "encode_sonar_texts", fake_sonar)
    metrics = run_eval_joint(
        best,
        tmp_path,
        tmp_path / "eval_r0",
        num_workers=0,
        batch_size=2,
        context_subdir="page_context_ortho",
        patch_cache=patch_cache,
        gen_eval_count=2,
    )
    assert set(metrics["ppl"]) == set(SPLITS[1:])
    assert not (tmp_path / "eval_r0" / "eval_page_context").exists()
    assert (tmp_path / "eval_r0" / "eval_joint_page_strip.png").exists()
    assert "homo_roundtrip_cos" in metrics["ppl"]["manga_val"]["bidirectional_infill"]


def test_cli_parses_train_joint() -> None:
    args = generate_cli().parse_args(
        [
            "train-joint",
            "--run-name",
            "v8",
            "--backbone-checkpoint",
            "v7.pt",
            "--unfreeze-layers",
            "4",
            "--train-predictor",
            "--compile-model",
            "--context-subdir",
            "page_context_ortho",
            "--lora-rank",
            "0",
        ]
    )
    assert args.func is handle_train_joint
    assert args.unfreeze_layers == 4
    assert args.train_predictor is True
    assert args.compile_model is True
    assert args.context_subdir == "page_context_ortho"
    assert args.lora_rank == 0
    assert args.grad_checkpoint is False
    assert args.lr_encoder == 1e-6
    assert args.jepa_batch_size == 32
    assert args.pred_loss_mode == "queue_infonce"
