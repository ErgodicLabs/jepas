# CD-JEPA Anti-Averaging Regularization Ablation Study

This report evaluates three predictor training regimes for **CD-JEPA (Comic Dialogue JEPA)** starting from the same Epoch 1 warmup checkpoint (`v1_baseline/best.pt`) and fine-tuning jointly for 2 epochs under identical optimization settings:

1. **`none` (`v1_baseline_joint`):** Pure Mean Squared Error (MSE) on predicted dialogue embeddings.
2. **`sigreg` (`v1_sigreg_pred`, `w_pred_reg = 0.5`):** MSE plus Sketched Isotropic Gaussian Regularization (SIGReg) applied to predicted dialogue embeddings.
3. **`infonce` (`v1_infonce`, `w_pred_reg = 0.2`):** MSE plus symmetric in-batch Information Noise-Contrastive Estimation (InfoNCE) between predicted and ground-truth dialogue embeddings.

**Bottom line:** Adding in-batch **InfoNCE** (`w_pred_reg = 0.2`) more than doubles pure visual dialogue prediction 1-in-10 Recall@1 on both held-out manga (**29.5%** vs. **13.8%** for `none` and **18.5%** for `sigreg`) and zero-shot held-out color Western comic books (**26.5%** vs. **12.4%** and **20.6%**), while raising 1-in-10 Recall@5 to **82.9%** (manga) and **77.4%** (CoMix) and preserving homomorphic subtraction (**87.1%** / **83.1%**) and visual representation rank.

---

## Definitions: Architecture, Losses, and Metrics

### Architecture and Representation Spaces

* **JEPA (Joint-Embedding Predictive Architecture):** A representation-learning framework that predicts abstract target embeddings from context in latent space instead of reconstructing raw pixels or text tokens.
* **SONAR Space ($\mathbb{R}^{1024}$):** Meta's frozen multilingual sentence embedding space, implemented via `cointegrated/SONAR_200_text_encoder` and matched `raxtemur/SONAR_200_text_decoder`. Both stay frozen during training so predicted embeddings decode directly into English without training a decoder. On `manga_train` (26,397 bubbles), ground-truth SONAR vectors have mean L2 norm `0.215` and mean per-dimension standard deviation $\sigma_{\text{SONAR}} = 0.005893$.
* **Standardized SONAR Units ($\tilde{v} = v / \sigma_{\text{SONAR}}$):** All training losses operate on embeddings divided by $\sigma_{\text{SONAR}}$ so coordinates are $O(1)$ for MSE, SIGReg, and AdamW. Model outputs are multiplied back by $\sigma_{\text{SONAR}}$ before SONAR decoding.
* **Vision Encoder ($E_V$):** Trainable `google/siglip2-base-patch16-384` (`384×384` input, 576 spatial patches) plus a 2-layer MLP projection head outputting pooled panel embeddings in $\mathbb{R}^{1024}$ (`e_masked`, `e_unmasked`) and projected visual patch tokens $S_{\text{all masked}} \in \mathbb{R}^{576 \times 1024}$.
* **Bubble Conditioning Token ($z_i$):** A 2-layer MLP encoding target speech bubble $i$'s normalized panel-relative bounding box `[x1, y1, x2, y2]` into a query vector $z_i \in \mathbb{R}^{1024}$.
* **JEPA Predictor ($P_\phi$):** A 4-layer cross-attention Transformer (width 512, 8 heads) in which query token $z_i$ attends over masked visual patch tokens $S_{\text{all masked}}$ to predict $\hat{e}_i = P_\phi(S_{\text{all masked}}, z_i) \in \mathbb{R}^{1024}$ without seeing any dialogue text.
* **Masking Views ($I_{\setminus \{i\}}$ and $I_{\text{all masked}}$):** Selected speech-bubble bounding boxes are padded by 8% on each side and filled with solid white. `I_{\{i\}}` masks only target bubble $i$; `I_all_masked` masks every speech bubble on the panel.

### Training Objective and Loss Terms

Total training loss per batch:

$$\mathcal{L} = w_{\text{homo}}\big(\mathcal{L}_{\text{homo,single}} + \mathcal{L}_{\text{homo,all}}\big) + w_{\text{sigreg}}\,\mathcal{L}_{\text{SIGReg}}(e_{\text{masked}}) + w_{\text{vis}}\,\mathcal{L}_{\text{vis}} + w_{\text{pred}}\,\mathcal{L}_{\text{pred}} + w_{\text{pred\_reg}}\,\mathcal{L}_{\text{pred\_reg}}$$

All runs share `w_homo = 1.0`, `w_sigreg = 0.5`, `w_vis = 2.0`, `w_pred = 1.0`, and vary only `(pred_reg, w_pred_reg)`:

1. **Single-Bubble Homomorphic Loss ($\mathcal{L}_{\text{homo,single}}$, `homo_single`):**
   $$\mathcal{L}_{\text{homo,single}} = \text{MSE}\Big(\tilde{E}_V(I_{\setminus \{i\}}) + \tilde{E}_{\text{SONAR}}(t_i),\; \tilde{E}_V(I_{\text{unmasked}})\Big)$$
   Enforces exact additive alignment for a single masked speech bubble so subtracting the masked embedding from the unmasked embedding recovers the hidden line's SONAR vector.
2. **All-Bubble Homomorphic Loss ($\mathcal{L}_{\text{homo,all}}$, `homo_all`):**
   $$\mathcal{L}_{\text{homo,all}} = \text{MSE}\Big(\tilde{E}_V(I_{\text{all masked}}) + \sum_{j=1}^k \tilde{E}_{\text{SONAR}}(t_j),\; \tilde{E}_V(I_{\text{unmasked}})\Big)$$
   Enforces multi-bubble additive composability across all $k$ bubbles in a panel.
3. **SIGReg Collapse-Prevention Loss on Masked Panels ($\mathcal{L}_{\text{SIGReg}}$, `sigreg`):**
   *Sketched Isotropic Gaussian Regularization* (from LeJEPA). Projects a batch of standardized masked panel embeddings $\tilde{E}_V(I_{\text{all masked}})$ onto 256 random unit directions and applies the Epps-Pulley characteristic-function test across 17 knots on $[0, 3]$ against $\mathcal{N}(0, 1)$ (target characteristic function $e^{-t^2/2}$). Prevents $E_V$ from collapsing into a pure-OCR shortcut where $E_V(I_{\text{masked}}) \equiv c$ (a constant) and $E_V(I_{\text{unmasked}}) = c + \sum_j E_{\text{SONAR}}(t_j)$.
4. **Relational Visual Anchor Loss ($\mathcal{L}_{\text{vis}}$, `vis_anchor`):**
   $$\mathcal{L}_{\text{vis}} = \text{MSE}\Big(\text{CosSim}\big(E_V(I_{\text{all masked}})\big),\; \text{CosSim}\big(f_{\text{ref}}(I_{\text{all masked}})\big)\Big)$$
   Matches the batch pairwise cosine similarity matrix of masked panel embeddings to cached frozen pretrained `SigLIP2-384` features $f_{\text{ref}}$, keeping visually similar panels close and dissimilar panels apart.
5. **Visual Dialogue Prediction MSE ($\mathcal{L}_{\text{pred}}$, `pred`):**
   $$\mathcal{L}_{\text{pred}} = \text{MSE}\Big(\tilde{P}_\phi(S_{\text{all masked}}, z_i),\; \tilde{E}_{\text{SONAR}}(t_i)\Big)$$
   Anchors predicted dialogue embeddings to SONAR's Euclidean geometry. Under pure MSE, however, the Bayes-optimal predictor under visual ambiguity outputs the conditional mean $\mathbb{E}[E_{\text{SONAR}}(t_i) \mid I_{\text{all masked}}, z_i]$—causing predictions to cluster near a generic average dialogue vector ("mean-hedging").
6. **Anti-Averaging Predictor Regularizer ($\mathcal{L}_{\text{pred\_reg}}$, `pred_reg` — ablated):**
   * **`none` (`w_pred_reg = 0.0`):** No additional regularizer; pure MSE baseline.
   * **`sigreg` (`w_pred_reg = 0.5`):** Applies SIGReg directly to the batch of predicted dialogue vectors $\tilde{P}_\phi(S_{\text{all masked}}, z_i)$, pushing predictions to spread isotropically across dimensions instead of collapsing toward the mean.
   * **`infonce` (`w_pred_reg = 0.2`, temperature $\tau = 0.07$):** *Symmetric In-Batch Information Noise-Contrastive Estimation*. Given $B = 32$ predicted vectors $p_1, \dots, p_B$ and ground-truth SONAR vectors $t_1, \dots, t_B$, computes scaled cosine logits $s_{i,j} = \cos(p_i, t_j) / \tau$ and averages $B$-way cross-entropy in both directions (prediction-to-text and text-to-prediction). Random-chance loss is $\ln(B) = \ln(32) \approx 3.466$ nats. A generic average prediction scores poorly against the $B - 1$ negatives in the batch, forcing the predictor to use panel-specific visual cues.

### Evaluation Metrics and Decoding

* **1-in-$K$ Dialogue Cloze ($K \in \{10, 50\}$):** A multiple-choice retrieval test. For each evaluated bubble $i$, a candidate set is formed from the true dialogue vector $E_{\text{SONAR}}(t_i)$ plus $K - 1$ deterministic decoys sampled from the same evaluation split (`seed = 42`), strictly excluding bubbles on the same comic page and exact duplicate text strings. Candidates are ranked by cosine similarity to either the homomorphic difference $\Delta_i = E_V(I_{\text{unmasked}}) - E_V(I_{\setminus \{i\}})$ or the pure visual prediction $\hat{e}_i = P_\phi(S_{\text{all masked}}, z_i)$.
* **Recall@1 (R@1) and Recall@5 (R@5):** Fraction of bubbles where the ground-truth dialogue ranks #1 or within the top 5 out of $K$ candidates. Random chance is `0.100` R@1 / `0.500` R@5 for 1-in-10, and `0.020` R@1 / `0.100` R@5 for 1-in-50.
* **MRR (Mean Reciprocal Rank):** Mean of $1 / \text{rank}_i$ across all evaluated bubbles.
* **Centroid Baseline:** Always outputs the single constant training-set mean SONAR vector $\bar{e}_{\text{train}}$ for every panel, verifying that Cloze retrieval scores cannot be inflated by predicting generic average dialogue (`~0.091–0.107` 1-in-10 R@1, `~0.018–0.020` 1-in-50 R@1).
* **Effective Rank (`e_masked_eff_rank`):** Exponential of the Shannon entropy of the normalized singular values of mean-centered $E_V(I_{\text{all masked}})$, measuring how many active dimensions masked visual representations span (higher indicates no collapse).
* **Visual Anchor Correlation (`visual_anchor_corr`):** Pearson correlation between off-diagonal pairwise cosine similarities of $E_V(I_{\text{all masked}})$ and frozen `SigLIP2-384` features $f_{\text{ref}}$ on the evaluation split, measuring retention of visual semantics.
* **Norm-Matched SONAR Decoding:** Rescales $\Delta_i$ and $\hat{e}_i$ to the training SONAR mean L2 norm (`0.215`) before decoding with `raxtemur/SONAR_200_text_decoder` using `no_repeat_ngram_size = 3` and `repetition_penalty = 1.15`, removing repetition loops caused by low-norm vectors without training any decoder weights.

---

## Experimental Setup and Reproduction Commands

All three arms were initialized from the identical shared Epoch 1 warmup checkpoint (`v1_baseline/best.pt`, trained on `manga_train` with frozen `SigLIP2-384`) and trained for **2 joint epochs** with unfrozen `SigLIP2-384` (`batch_size = 32`, `lr_head = 3e-4`, `lr_backbone = 1e-5`, cosine decay, `weight_decay = 1e-2`, `grad_clip = 1.0`, `seed = 42`, `bfloat16`). Evaluation runs on held-out manga (`manga_val`: 4,518 bubbles; `manga_test`: 4,125 bubbles) and 5 completely unseen public-domain color Western comic books (`comix_val`: 2 books, 395 bubbles; `comix_test`: 3 books, 922 bubbles).

From the repository root:

```sh
# Shared Epoch 1 warmup (frozen SigLIP2-384)
uv run cdjepa train \
  --run-name v1_baseline \
  --epochs 1 --warmup-epochs 1 --batch-size 32 --pred-reg none

# Arm 1: Pure MSE baseline (none)
uv run cdjepa train \
  --run-name v1_baseline_joint \
  --init-from cd-jepa/runs/v1_baseline/best.pt \
  --epochs 2 --warmup-epochs 0 --batch-size 32 --pred-reg none

# Arm 2: SIGReg on visual predictions
uv run cdjepa train \
  --run-name v1_sigreg_pred \
  --init-from cd-jepa/runs/v1_baseline/best.pt \
  --epochs 2 --warmup-epochs 0 --batch-size 32 --pred-reg sigreg --w-pred-reg 0.5

# Arm 3: In-batch InfoNCE on visual predictions
uv run cdjepa train \
  --run-name v1_infonce \
  --init-from cd-jepa/runs/v1_baseline/best.pt \
  --epochs 2 --warmup-epochs 0 --batch-size 32 --pred-reg infonce --w-pred-reg 0.2

# Full 4-split evaluation and ablation figures
uv run cdjepa eval run --checkpoint cd-jepa/runs/v1_baseline_joint/best.pt
uv run cdjepa eval run --checkpoint cd-jepa/runs/v1_sigreg_pred/best.pt
uv run cdjepa eval run --checkpoint cd-jepa/runs/v1_infonce/best.pt

uv run cdjepa eval ablation-curves \
  --warmup-metrics cd-jepa/runs/v1_baseline/metrics.jsonl \
  --arms "none=cd-jepa/runs/v1_baseline_joint" "sigreg (w=0.5)=cd-jepa/runs/v1_sigreg_pred" "infonce (w=0.2)=cd-jepa/runs/v1_infonce" \
  --base-eval cd-jepa/runs/v0_untrained/eval_metrics.json \
  --output cd-jepa/assets/v1_ablation_loss_curves.png

uv run cdjepa eval compare \
  --runs "none (MSE)=cd-jepa/runs/v1_baseline_joint/eval_metrics.json" "sigreg (w=0.5)=cd-jepa/runs/v1_sigreg_pred/eval_metrics.json" "infonce (w=0.2)=cd-jepa/runs/v1_infonce/eval_metrics.json" \
  --output cd-jepa/assets/v1_ablation_comparison.png
```

---

## Training Loss Curves and Validation Progression

![CD-JEPA anti-averaging ablation loss curves and validation retrieval progression](../assets/v1_ablation_loss_curves.png)

### Epoch-Level Training Losses (Standardized SONAR Units)

| Regime | Epoch | Backbone | `total` | `homo_single` | `homo_all` | `pred` (MSE) | `pred_reg` | `sigreg` (`e_masked`) | `vis_anchor` |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared Warmup | 1 | Frozen | 3.514 | 1.080 | 3.683 | 1.003 | — | 0.225 | 0.0086 |
| `none` | 2 | Unfrozen | 2.734 | 0.853 | 2.489 | 0.983 | 0.000 | 0.142 | 0.0046 |
| `none` | 3 | Unfrozen | 2.381 | 0.755 | 1.951 | **0.967** | 0.000 | 0.111 | 0.0028 |
| `sigreg (w=0.5)` | 2 | Unfrozen | 2.869 | 0.853 | 2.493 | 0.996 | 0.237 | 0.145 | 0.0045 |
| `sigreg (w=0.5)` | 3 | Unfrozen | 2.509 | 0.756 | 1.956 | 0.979 | 0.226 | 0.112 | 0.0027 |
| `infonce (w=0.2)` | 2 | Unfrozen | 3.399 | 0.854 | 2.490 | 1.023 | 3.105 | 0.148 | 0.0045 |
| `infonce (w=0.2)` | 3 | Unfrozen | 3.002 | 0.762 | 1.979 | 1.006 | **2.815** | 0.116 | 0.0028 |

Three patterns stand out directly from the loss curves:

1. **Core homomorphic and visual-anchor losses converge identically across all three arms.** At Epoch 3, `homo_single` (`0.755`–`0.762`), `homo_all` (`1.951`–`1.979`), `sigreg` (`0.111`–`0.116`), and `vis_anchor` (`0.0027`–`0.0028`) are virtually indistinguishable, showing that anti-averaging regularization on the predictor does not interfere with the vision encoder's additive geometry.
2. **Lower raw predictor MSE does not imply better dialogue prediction.** `none` achieves the lowest `pred` MSE (`0.967`) by hedging toward the batch mean, while `infonce` has slightly higher MSE (`1.006`) because it makes sharper, panel-specific directional commitments—yet `infonce` beats `none` by **+17.4 pp** on `manga_val` 1-in-10 R@1 (**0.316** vs. **0.142**) and **+23.0 pp** on R@5 (**0.838** vs. **0.608**).
3. **In-batch InfoNCE drops cleanly below random chance.** Over 1,600 joint steps, `infonce` `pred_reg` falls from `3.51` (above $\ln(32) \approx 3.466$ chance) down to `2.86` nats—corresponding to a lower bound of $\ge 0.60$ nats of mutual information between masked visual context and hidden dialogue.

---

## Held-Out 4-Split Quantitative Comparison

![CD-JEPA anti-averaging ablation held-out test comparison](../assets/v1_ablation_comparison.png)

### 1. Pure Visual JEPA Prediction (`P_phi(S_all_masked, z_i) ≈ E_SONAR(t_i)`, No Text Seen)

| Split | Regime | 1-in-10 R@1 | 1-in-10 R@5 | 1-in-10 MRR | 1-in-50 R@1 | 1-in-50 R@5 | Cosine |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `manga_val` (4,518) | Centroid baseline | 0.101 | 0.497 | 0.293 | 0.020 | 0.098 | — |
| | `v0_untrained` (Epoch 0) | 0.096 | 0.492 | 0.286 | 0.017 | 0.094 | 0.018 |
| | `none` (MSE only) | 0.142 | 0.608 | 0.350 | 0.036 | 0.145 | 0.523 |
| | `sigreg` (`w=0.5`) | 0.202 | 0.729 | 0.419 | 0.056 | 0.217 | 0.513 |
| | **`infonce` (`w=0.2`)** | **0.316** | **0.838** | **0.525** | **0.103** | **0.351** | 0.481 |
| `manga_test` (4,125) | Centroid baseline | 0.097 | 0.499 | 0.291 | 0.020 | 0.104 | — |
| | `none` (MSE only) | 0.138 | 0.597 | 0.343 | 0.032 | 0.144 | 0.519 |
| | `sigreg` (`w=0.5`) | 0.185 | 0.714 | 0.404 | 0.046 | 0.193 | 0.508 |
| | **`infonce` (`w=0.2`)** | **0.295** | **0.829** | **0.510** | **0.089** | **0.320** | 0.478 |
| `comix_val` (395, zero-shot) | Centroid baseline | 0.091 | 0.486 | 0.286 | 0.020 | 0.106 | — |
| | `v0_untrained` (Epoch 0) | 0.111 | 0.489 | 0.296 | 0.015 | 0.081 | 0.014 |
| | `none` (MSE only) | 0.116 | 0.572 | 0.323 | 0.020 | 0.132 | 0.353 |
| | `sigreg` (`w=0.5`) | 0.241 | 0.744 | 0.460 | 0.061 | 0.271 | 0.330 |
| | **`infonce` (`w=0.2`)** | **0.266** | **0.772** | **0.485** | **0.086** | **0.314** | 0.307 |
| `comix_test` (922, zero-shot) | Centroid baseline | 0.107 | 0.498 | 0.294 | 0.018 | 0.105 | — |
| | `none` (MSE only) | 0.124 | 0.591 | 0.330 | 0.022 | 0.127 | 0.402 |
| | `sigreg` (`w=0.5`) | 0.206 | 0.728 | 0.422 | 0.039 | 0.216 | 0.380 |
| | **`infonce` (`w=0.2`)** | **0.265** | **0.774** | **0.475** | **0.056** | **0.273** | 0.355 |

### 2. Homomorphic Additive Identity (`E_V(I_unmasked) - E_V(I_{\{i\}}) ≈ E_SONAR(t_i)`)

| Split | Regime | 1-in-10 R@1 | 1-in-10 R@5 | 1-in-50 R@1 | 1-in-50 R@5 | Single Cos | Multi Cos |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `manga_val` | `none` | 0.899 | 0.993 | 0.777 | 0.940 | 0.657 | 0.743 |
| | `sigreg` | 0.895 | 0.993 | 0.769 | 0.936 | 0.657 | 0.744 |
| | `infonce` | 0.890 | 0.994 | 0.763 | 0.934 | 0.654 | 0.741 |
| `manga_test` | `none` | 0.879 | 0.986 | 0.743 | 0.909 | 0.641 | 0.750 |
| | `sigreg` | 0.873 | 0.986 | 0.733 | 0.908 | 0.642 | 0.750 |
| | `infonce` | 0.871 | 0.988 | 0.728 | 0.904 | 0.638 | 0.748 |
| `comix_val` (zero-shot) | `none` | 0.825 | 0.997 | 0.570 | 0.876 | 0.468 | 0.539 |
| | `sigreg` | 0.830 | 1.000 | 0.554 | 0.891 | 0.468 | 0.540 |
| | `infonce` | 0.833 | 0.997 | 0.552 | 0.889 | 0.465 | 0.539 |
| `comix_test` (zero-shot) | `none` | 0.830 | 0.996 | 0.602 | 0.892 | 0.523 | 0.601 |
| | `sigreg` | 0.822 | 0.995 | 0.578 | 0.894 | 0.520 | 0.600 |
| | `infonce` | 0.831 | 0.997 | 0.588 | 0.888 | 0.520 | 0.600 |

### 3. Collapse and Visual Retention Diagnostics (`E_V(I_all_masked)`)

| Split | Regime | `e_masked` Per-Dim Std ($\sigma_{\text{SONAR}}$) | Effective Rank | Visual Anchor Correlation |
| :--- | :--- | ---: | ---: | ---: |
| `manga_test` | `none` | 1.364 | 79.6 | 0.729 |
| | `sigreg` | 1.391 | 76.1 | 0.701 |
| | `infonce` | 1.341 | 75.5 | 0.695 |
| `comix_test` (zero-shot) | `none` | 0.470 | 102.4 | 0.616 |
| | `sigreg` | 0.331 | 100.7 | 0.615 |
| | `infonce` | 0.340 | 105.4 | 0.612 |

---

## Qualitative Norm-Matched SONAR Decodes (`infonce`)

With `infonce` anti-averaging regularization plus norm-matched decoding (`target_norm = 0.215`, `no_repeat_ngram_size = 3`, `repetition_penalty = 1.15`), frozen `SONAR_200_text_decoder` outputs eliminate the repetition loops seen in the pure MSE baseline and produce scene-specific dialogue purely from masked artwork (for example `"Whoa!"` on an explosion panel and `"I'm going to kill you!"` / `"I can't fight this!"` on confrontation panels):

![CD-JEPA v1 InfoNCE qualitative evaluation grid](../assets/v1_infonce_eval_qualitative.png)

---

## Key Conclusions

1. **Consistent ranking across every split:** `infonce` > `sigreg` > `none` on pure visual dialogue prediction across both in-domain held-out manga and zero-shot color Western comic books.
2. **Why `infonce` outperforms `sigreg` on prediction:** `sigreg` enforces isotropic spread across predictions without explicitly pairing each prediction against the wrong dialogues in the batch, yielding a solid but moderate boost (`13.8%` → `18.5%` on `manga_test`). `infonce` directly maximizes mutual information between panel visuals and target dialogue, pushing `manga_test` 1-in-10 R@1 to **29.5%** (nearly **3×** chance), R@5 to **82.9%**, and 1-in-50 R@1 to **8.9%** (**4.4×** chance).
3. **Zero-shot cross-domain transfer holds:** Despite training exclusively on black-and-white manga, the `infonce` predictor transfers to 3 completely unseen color Western comic books (`comix_test`), reaching **26.5%** 1-in-10 R@1 and **77.4%** R@5 without seeing a single letter of text.
4. **No trade-off with collapse or homomorphic subtraction:** Effective rank (`75.5` manga / `105.4` CoMix), visual anchor correlation (`0.695` / `0.612`), and homomorphic subtraction (`87.1%` / `83.1%` 1-in-10 R@1) remain intact.
5. **Next step:** Adopt `pred_reg = infonce` (`w_pred_reg = 0.2`) as the default training regime and extend joint training beyond 3 total epochs.
