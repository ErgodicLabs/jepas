# CD-JEPA v1 Baseline Results

Results from the first end-to-end homomorphic CD-JEPA run (`v1_baseline` 1-epoch warmup with frozen `google/siglip2-base-patch16-384`, followed by `v1_baseline_joint` 2-epoch joint fine-tuning with unfrozen `SigLIP2-384`), trained solely on `manga_train` (26,397 dialogue bubbles) and evaluated zero-shot on held-out manga (`manga_val`, `manga_test`) and 5 complete held-out public-domain color Western comic books (`comix_val`, `comix_test`).

## Training Commands

From the repository root:

```sh
uv run cdjepa train \
  --run-name v1_baseline \
  --epochs 1 --warmup-epochs 1 --batch-size 32 --pred-reg none

uv run cdjepa train \
  --run-name v1_baseline_joint \
  --init-from cd-jepa/runs/v1_baseline/best.pt \
  --epochs 2 --warmup-epochs 0 --batch-size 32 --pred-reg none

uv run cdjepa eval run --checkpoint cd-jepa/runs/v1_baseline_joint/best.pt

uv run cdjepa eval plot \
  --metrics-jsonl cd-jepa/runs/v1_baseline/metrics.jsonl cd-jepa/runs/v1_baseline_joint/metrics.jsonl \
  --eval-metrics cd-jepa/runs/v1_baseline_joint/eval_metrics.json \
  --base-eval cd-jepa/runs/v0_untrained/eval_metrics.json \
  --output-dir cd-jepa/assets --prefix v1
```

## Training Curves and Eval Progression

Epoch 0 measures the untrained base `CDJepaModel` (`SigLIP2-384` + randomly initialized projection head and predictor: `manga_val` homomorphic 1-in-10 R@1 = `0.096`, `comix_val` = `0.073`, `e_masked` effective rank = `417.2` / `155.7`, visual anchor correlation = `0.952` / `0.937`), followed by Epoch 1 (frozen `SigLIP2-384` warmup) and Epochs 2–3 (joint unfrozen fine-tuning):

![CD-JEPA v1 training loss curves and validation progression](../assets/v1_training_curves.png)

Final 4-split comparison across in-domain held-out manga (`manga_val`, `manga_test`) and zero-shot held-out color Western comic books (`comix_val`, `comix_test`):

![CD-JEPA v1 final 4-split evaluation bar chart](../assets/v1_final_eval_bars.png)

Loss weights: `w_homo = 1.0`, `w_sigreg = 0.5`, `w_vis = 2.0`, `w_pred = 1.0`, `pred_reg = none`, standardized SONAR scale `sigma_SONAR = 0.005893`, `lr_head = 3e-4`, `lr_backbone = 1e-5`, `bfloat16`.

## Quantitative Results

### 1. Homomorphic Additive Identity (`E_V(I_unmasked) - E_V(I_{\{i\}}) ≈ E_SONAR(t_i)`)

| Split | Bubbles | 1-in-10 R@1 | 1-in-10 R@5 | 1-in-50 R@1 | 1-in-50 R@5 | Single-Bubble Cos | Multi-Bubble Cos |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `manga_val` | 4,518 | **0.899** | 0.993 | **0.777** | 0.940 | 0.657 | 0.743 |
| `manga_test` | 4,125 | **0.879** | 0.986 | **0.743** | 0.909 | 0.641 | 0.750 |
| `comix_val` (2 books, zero-shot) | 395 | **0.825** | 0.997 | **0.570** | 0.876 | 0.468 | 0.539 |
| `comix_test` (3 books, zero-shot) | 922 | **0.830** | 0.996 | **0.602** | 0.892 | 0.523 | 0.601 |
| *Centroid baseline* | — | *~0.100* | *~0.495* | *~0.020* | *~0.103* | — | — |

### 2. Pure Visual JEPA Prediction (`P_phi(S_all_masked, z_i) ≈ E_SONAR(t_i)`, No Text Visible)

| Split | Bubbles | 1-in-10 R@1 | 1-in-10 R@5 | 1-in-10 MRR | 1-in-50 R@1 | Cosine |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `manga_val` | 4,518 | **0.142** | **0.608** | **0.350** | **0.036** | 0.523 |
| `manga_test` | 4,125 | **0.138** | **0.597** | **0.343** | **0.032** | 0.519 |
| `comix_val` (zero-shot) | 395 | **0.116** | **0.572** | **0.323** | 0.020 | 0.353 |
| `comix_test` (zero-shot) | 922 | **0.124** | **0.591** | **0.330** | 0.022 | 0.402 |
| *Centroid baseline* | — | *~0.100* | *~0.495* | *~0.291* | *~0.020* | — |

### 3. Collapse and Visual Retention Diagnostics (`E_V(I_all_masked)`)

| Split | `e_masked` Per-Dim Std (in `sigma_SONAR` units) | Effective Rank | Visual Anchor Correlation (vs. Frozen `SigLIP2`) |
| :--- | ---: | ---: | ---: |
| `manga_val` | 0.763 | 78.8 | 0.638 |
| `manga_test` | 1.364 | 79.6 | 0.729 |
| `comix_val` | 0.437 | 79.0 | 0.532 |
| `comix_test` | 0.470 | 102.4 | 0.616 |

`E_V(I_all_masked)` maintains high effective rank (79–102) and strong pairwise visual similarity correlation (0.53–0.73) with frozen `SigLIP2`, confirming the model did not collapse to an OCR-only shortcut.

## Qualitative SONAR-Decoded Examples (Zero Decoder Training)

Vectors produced by homomorphic subtraction (`E_V(I_unmasked) - E_V(I_{\{i\}})`) and pure visual prediction (`P_phi(S_all_masked, z_i)`) decoded directly with frozen `raxtemur/SONAR_200_text_decoder`:

![CD-JEPA v1 baseline qualitative evaluation grid](../assets/v1_baseline_eval_qualitative.png)

### Key Findings and Next Steps

1. **The additive homomorphic identity works and generalizes zero-shot across comic styles.** Trained only on black-and-white manga, subtracting masked from unmasked panel embeddings hits **87.9% 1-in-10 R@1** on held-out manga and **83.0% 1-in-10 R@1** (60.2% 1-in-50 R@1) on 3 completely unseen color Western comic books—decoding phrases such as `"Please take a look at this."` (`cos = 0.78`) and `"A weapon!"` (`cos = 0.60` for `"A HAND GRENADE!"`) directly through the frozen SONAR decoder.
2. **Pure MSE visual prediction exhibits expected mean-hedging.** `P_phi` beats the centroid baseline across all four splits (e.g., `manga_test` R@5 = `59.7%` vs. `49.9%`), but pure MSE shrinks predicted vector norms toward the mean dialogue embedding, causing `SONAR_200_text_decoder` to emit repetitive generic phrases (`"I'm not. I'm not."`).
3. **Planned next ablation:** Train with `--pred-reg infonce` (and `--pred-reg sigreg`) plus norm-matched decoding / `no_repeat_ngram_size=3` in `decode_sonar_vectors` to test whether anti-averaging regularization sharpens pure visual dialogue prediction and decoding.
