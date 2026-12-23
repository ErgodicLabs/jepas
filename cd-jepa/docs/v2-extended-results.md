# CD-JEPA v2 Extended InfoNCE Results (7 Cumulative Epochs)

Results from continuing the winning `infonce` (`w_pred_reg = 0.2`) regime for 4 additional joint epochs (`v2_infonce_extended`, initialized from `v1_infonce/best.pt` for 7 cumulative epochs on the 3-shard `manga_train` split: 1 frozen `SigLIP2-384` warmup + 6 joint unfrozen epochs).

**Summary:**
* **Homomorphic subtraction (`E_V(I_unmasked) - E_V(I_{\{i\}}) ≈ E_SONAR(t_i)`) climbed sharply on every split:** `manga_test` 1-in-10 R@1 rose from **87.1% → 91.7%** (1-in-50 R@1 **72.8% → 82.8%**), and zero-shot held-out color Western comics (`comix_test`, 3 unseen books) rose from **83.1% → 90.0%** (1-in-50 R@1 **58.8% → 73.3%**).
* **In-domain visual dialogue prediction (`P_phi`) improved further (`manga_test` 1-in-10 R@1 `29.5% → 32.4%`, R@5 `82.9% → 84.6%`, 1-in-50 R@1 `8.9% → 10.8%`), while zero-shot `comix_test` prediction plateaued (`26.5% → 24.4%`, R@5 `77.4% → 77.8%`)** as training InfoNCE fell to `2.081` on the 3 manga shards—confirming that scaling up the training set and masking duplicate in-batch negatives are the next primary levers.
* **No visual collapse:** `e_masked` effective rank rose to **96.2** (`manga_test`) and **110.1** (`comix_test`), with strong visual anchor correlation (**0.717** / **0.612**).

---

## Reproduction Commands

From the repository root:

```sh
uv run cdjepa train \
  --run-name v2_infonce_extended \
  --init-from cd-jepa/runs/v1_infonce/best.pt \
  --warmup-epochs 0 --epochs 4 --batch-size 32 \
  --lr-head 1.5e-4 --lr-backbone 5e-6 \
  --pred-reg infonce --w-pred-reg 0.2

uv run cdjepa eval run --checkpoint cd-jepa/runs/v2_infonce_extended/best.pt

uv run cdjepa eval plot \
  --metrics-jsonl cd-jepa/runs/v1_baseline/metrics.jsonl \
                  cd-jepa/runs/v1_infonce/metrics.jsonl \
                  cd-jepa/runs/v2_infonce_extended/metrics.jsonl \
  --eval-metrics cd-jepa/runs/v2_infonce_extended/eval_metrics.json \
  --base-eval cd-jepa/runs/v0_untrained/eval_metrics.json \
  --output-dir cd-jepa/assets --prefix v2

uv run cdjepa eval compare \
  --runs "none (3ep)=cd-jepa/runs/v1_baseline_joint/eval_metrics.json" \
         "sigreg (3ep)=cd-jepa/runs/v1_sigreg_pred/eval_metrics.json" \
         "infonce (3ep)=cd-jepa/runs/v1_infonce/eval_metrics.json" \
         "infonce (7ep)=cd-jepa/runs/v2_infonce_extended/eval_metrics.json" \
  --output cd-jepa/assets/v2_extended_comparison.png
```

---

## Training Curves and Multi-Regime Comparison

![CD-JEPA v2 7-epoch training curves and validation progression](../assets/v2_training_curves.png)

![CD-JEPA v2 final 4-split evaluation bar chart](../assets/v2_final_eval_bars.png)

![CD-JEPA 4-way comparison across ablation arms and extended InfoNCE training](../assets/v2_extended_comparison.png)

---

## Epoch-by-Epoch Validation Progression (`v2_infonce_extended`)

| Global Epoch | Train `total` | Train `homo_single` | Train `pred_reg` (InfoNCE) | `manga_val` HOMO R@1 (1-in-10 / 1-in-50) | `manga_val` PRED R@1 / R@5 | `comix_val` HOMO R@1 | `comix_val` PRED R@1 / R@5 |
| :---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: |
| 3 (`v1_infonce`) | 3.002 | 0.762 | 2.815 | 0.890 / 0.763 | 0.316 / 0.838 | 0.833 | 0.266 / 0.772 |
| 4 (`v2` ep 1) | 2.901 | 0.740 | 2.675 | 0.925 / 0.840 | 0.308 / 0.838 | 0.884 | **0.276** / 0.770 |
| 5 (`v2` ep 2) | 2.763 | 0.709 | 2.512 | 0.934 / 0.856 | 0.322 / 0.829 | **0.909** | 0.258 / 0.767 |
| 6 (`v2` ep 3) | 2.653 | 0.691 | 2.306 | 0.939 / 0.867 | **0.344** / **0.858** | 0.901 | **0.276** / 0.754 |
| 7 (`v2` ep 4) | **2.571** | **0.682** | **2.081** | **0.943** / **0.871** | 0.343 / 0.847 | **0.909** | 0.261 / 0.762 |

---

## Final 4-Split Evaluation (`v2_infonce_extended/best.pt`)

### 1. Homomorphic Subtraction (`E_V(I_unmasked) - E_V(I_{\{i\}}) ≈ E_SONAR(t_i)`)

| Split | Bubbles | 1-in-10 R@1 | 1-in-10 R@5 | 1-in-50 R@1 | 1-in-50 R@5 | Single Cos | Multi Cos |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `manga_val` | 4,518 | **0.943** | 0.995 | **0.871** | 0.964 | 0.673 | 0.757 |
| `manga_test` | 4,125 | **0.917** | 0.987 | **0.828** | 0.938 | 0.653 | 0.760 |
| `comix_val` (zero-shot) | 395 | **0.909** | 1.000 | **0.754** | 0.954 | 0.483 | 0.558 |
| `comix_test` (zero-shot) | 922 | **0.900** | 0.997 | **0.733** | 0.949 | 0.537 | 0.617 |

### 2. Pure Visual JEPA Prediction (`P_phi(S_all_masked, z_i) ≈ E_SONAR(t_i)`, No Text Seen)

| Split | Bubbles | 1-in-10 R@1 | 1-in-10 R@5 | 1-in-10 MRR | 1-in-50 R@1 | 1-in-50 R@5 | Cosine |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `manga_val` | 4,518 | **0.343** | **0.847** | 0.547 | **0.118** | 0.385 | 0.462 |
| `manga_test` | 4,125 | **0.324** | **0.846** | 0.535 | **0.108** | 0.360 | 0.459 |
| `comix_val` (zero-shot) | 395 | **0.261** | **0.762** | 0.479 | **0.089** | 0.322 | 0.283 |
| `comix_test` (zero-shot) | 922 | **0.244** | **0.778** | 0.460 | **0.059** | 0.270 | 0.329 |

### 3. Collapse and Visual Retention Diagnostics (`E_V(I_all_masked)`)

| Split | `e_masked` Per-Dim Std ($\sigma_{\text{SONAR}}$) | Effective Rank | Visual Anchor Correlation |
| :--- | ---: | ---: | ---: |
| `manga_val` | 0.888 | 85.3 | 0.661 |
| `manga_test` | 1.532 | 96.2 | 0.717 |
| `comix_val` (zero-shot) | 0.267 | 85.4 | 0.524 |
| `comix_test` (zero-shot) | 0.358 | 110.1 | 0.612 |

---

## Qualitative Norm-Matched SONAR Decodes (`v2_infonce_extended`)

![CD-JEPA v2 InfoNCE extended qualitative evaluation grid](../assets/v2_infonce_eval_qualitative.png)

---

## Next Stage (v3 Scaled Run)

To break through the 3-shard predictor plateau while resolving the batch-level diagnostics identified during the v1 ablation review, the v3 training pipeline introduces four upgrades:

1. **4.3× training data scale-up:** Train on all 13 `manga-magi-pages` training shards (`train-00000`–`train-00002`, `train-00004`–`train-00013`) while keeping `train-00003.parquet` (`manga_val`/`manga_test`) and all 5 `comix` books (`comix_val`/`comix_test`) frozen for apples-to-apples evaluation.
2. **Duplicate-aware InfoNCE:** Mask off-diagonal batch pairs sharing identical normalized dialogue text (lowercase, punctuation-stripped) to $-\infty$ in `inbatch_infonce_loss` so colliding lines are not treated as false negatives.
3. **Rich window-averaged step logging:** Log 50-step rolling averages, exact pre-clip gradient norms, positive vs. hardest-negative cosine scores, masked-negative counts, and worst-spike batch bubble IDs in `step_losses.jsonl`.
4. **Overlapping text-box masking fix:** Mask every detected text box overlapping a panel crop by $\ge 30\%$ containment during `cdjepa data prepare`, eliminating readable edge-text leakage from unassigned or adjacent boxes.
