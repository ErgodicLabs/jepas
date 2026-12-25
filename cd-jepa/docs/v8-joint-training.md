# CD-JEPA v8: Joint encoder and LLM training (planned; no results yet)

Question: does letting the dialogue loss update the v7 encoder improve the Qwen3-4B readout, and what does it cost in retrieval?

## Setup

- Encoder: v7 `v1_ortho_dual_pool/best.pt` (dual pool, 1,792-dim panel embeddings).
- Predictor: v7 `v4_page_ortho_3shard/best.pt`. Its 1,024-dim dialogue guess becomes one extra prefix token.
- Decoder: the v6 projector and LoRA (`r = 16`) over `Qwen/Qwen3-4B-Instruct-2507`, trained from scratch.
- Data: the 3-shard `cd-jepa/data/processed` set that both v7 checkpoints were trained on. v6 numbers used `processed_v3` and are not comparable; run A is the control.
- Encoder updates: the last `--unfreeze-layers` ViT blocks and the final norm, at `lr = 1e-6`.
- Encoder loss (`--jepa-weight`): the v7 loss with the weights stored in the encoder checkpoint, on a separate batch of `--jepa-batch-size` bubbles per step, plus a cosine loss on the predictor's guess when `--train-predictor` is set.
- Neighbouring-panel embeddings are cached per run and rebuilt after each epoch that changes the encoder, so within an epoch they lag the encoder.

## Runs

| Run | Encoder | Predictor token | Encoder loss |
|---|---|---|---|
| A `v8a_frozen` | frozen | no | n/a |
| B `v8b_frozen_pred` | frozen | yes, frozen | n/a |
| C `v8c_joint` | last 4 blocks | yes, trained | on |
| D `v8d_joint_nojepa` | last 4 blocks | yes, trained | off |

B against A measures the predictor token, C against B joint training, and D against C the encoder loss.

```sh
export RUNTRACK_URL=http://127.0.0.1:8765
ENC=cd-jepa/runs/v1_ortho_dual_pool/best.pt
PRED=cd-jepa/runs/v4_page_ortho_3shard/best.pt
COMMON="--backbone-checkpoint $ENC --processed-dir cd-jepa/data/processed"

uv run cdjepa train-joint --run-name v8a_frozen $COMMON
uv run cdjepa train-joint --run-name v8b_frozen_pred $COMMON --predictor-checkpoint $PRED
uv run cdjepa train-joint --run-name v8c_joint $COMMON --predictor-checkpoint $PRED \
  --unfreeze-layers 4 --train-predictor
uv run cdjepa train-joint --run-name v8d_joint_nojepa $COMMON --predictor-checkpoint $PRED \
  --unfreeze-layers 4 --train-predictor --jepa-weight 0

for run in v8a_frozen v8b_frozen_pred v8c_joint v8d_joint_nojepa; do
  uv run cdjepa eval joint --checkpoint cd-jepa/runs/$run/best.pt
done
```

Defaults: 4 epochs, batch 32, gradient accumulation 4, seed 42. Memory use at these settings has not been measured; lower `--jepa-batch-size` or `--batch-size`, or add `--grad-checkpoint`, if it runs out.

## Evaluation

`eval joint` reports, on `manga_val`, `manga_test`, `comix_val` and `comix_test`, perplexity in the four context modes and the encoder's retrieval metrics. `best.pt` is chosen by `manga_val` perplexity.

Not included: the stock Qwen3-VL-4B baseline, generated-text scoring in SONAR space, and resuming an interrupted run.
