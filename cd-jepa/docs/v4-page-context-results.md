# CD-JEPA v4: Page-Level Masked Dialogue Prediction Results

This report evaluates **CD-JEPA v4** (`v4_page_context`), which extends the visual dialogue predictor from an isolated single panel to **full comic-page context with arbitrary panel and sibling-bubble masking**.

All evaluations run on the exact same frozen held-out validation and test splits used in v1, v2, and v3 (`manga_val`, `manga_test`, zero-shot `comix_val`, and zero-shot `comix_test`) so every metric is directly comparable to [CD-JEPA v3 Scaled Results](./v3-scaled-results.md).

---

## 1. Motivation and Architecture

In v1–v3, the visual predictor $P_\phi$ only saw the masked target panel's patch tokens and the query bubble's bounding box. Even on 13 shards (v3), single-panel visual prediction reached `38.2%` 1-in-10 Cloze R@1 on `manga_test` (`14.4%` 1-in-50) because an isolated panel rarely reveals the preceding setup, off-panel speaker, or conversational turn.

**v4 (`PageContextPredictor`) makes three targeted upgrades while keeping v3's homomorphic vision encoder $E_V$ frozen:**

1. **Frozen v3 Homomorphic Vision Encoder ($E_V$):** Preserves v3's homomorphic subtraction accuracy (`95.3%` `manga_test` / `97.0%` zero-shot `comix_test` 1-in-10 R@1) unchanged and guarantees zero embedding drift against cached page-level panel embeddings (`cd-jepa/data/processed_v3/page_context/`).
2. **6-Layer Page-Context Transformer Predictor ($d = 512$, 8 heads):** Given the masked target panel's visual patch tokens $S_{\text{target}}$ and the target bubble query box $z_i$, the predictor also attends over:
   * **Surrounding panels on the same page** (up to 16 panels in reading order), each represented by its cached v3 pooled embedding — either **unmasked** $E_V(I_p)$ (carrying both art and dialogue semantics via v3's homomorphic space) or **masked** $E_V(I_{p,\text{masked}})$ (purely visual), tagged with its page-relative 2D bounding box, reading-order offset $\Delta \text{panel}$, and a learned visible-vs-masked state embedding.
   * **Visible sibling speech bubbles on the target panel** (excluding the target bubble), represented by their frozen SONAR embeddings $E_{\text{SONAR}}(t_j)$ plus panel-relative box coordinates and reading-order offset.
3. **Mixed Arbitrary-Masking Curriculum + 4,096-Entry Duplicate-Aware InfoNCE Queue:**
   * Each training step samples one of four page-masking regimes (`20%` target-only `blind_single`, `25%` visual-only `silent_page`, `20%` `causal_context`, `35%` `bidirectional_mixed` where arbitrary subsets of surrounding panels—before or after the target—are revealed or masked independently).
   * Optimizes $\mathcal{L} = 0.5\,\mathcal{L}_{\text{MSE}} + 0.5\,\mathcal{L}_{\text{InfoNCE}}$ in standardized SONAR space (`batch_size = 128`, `lr = 3e-4`, AdamW with cosine decay, 8 epochs over all `114,014` training bubbles, `890` steps/epoch) using a FIFO queue of `4,096` recent target embeddings (`DuplicateAwareInfoNCEQueue`) that masks out both exact in-batch and queued duplicate normalized dialogue strings.

---

## 2. Reproducing v4

From the repository root, starting from the trained v3 checkpoint (`cd-jepa/runs/v3_scaled_infonce_ep2_3/best.pt`) and prepared `processed_v3` dataset:

```sh
uv run cdjepa data build-page-context \
  --checkpoint cd-jepa/runs/v3_scaled_infonce_ep2_3/best.pt \
  --processed-dir cd-jepa/data/processed_v3

uv run cdjepa train-page \
  --run-name v4_page_context \
  --backbone-checkpoint cd-jepa/runs/v3_scaled_infonce_ep2_3/best.pt \
  --processed-dir cd-jepa/data/processed_v3 \
  --epochs 8 --batch-size 128 --lr 3e-4 \
  --w-mse 0.5 --w-infonce 0.5 --queue-size 4096

uv run cdjepa eval page \
  --checkpoint cd-jepa/runs/v4_page_context/best.pt \
  --processed-dir cd-jepa/data/processed_v3

uv run cdjepa eval plot-page \
  --metrics-jsonl cd-jepa/runs/v4_page_context/metrics.jsonl \
  --eval-metrics cd-jepa/runs/v4_page_context/eval_page_metrics.json \
  --v3-eval-metrics cd-jepa/runs/v3_scaled_infonce_ep2_3/eval_metrics.json \
  --baselines cd-jepa/data/processed_v3/eval/baselines.json \
  --output-dir cd-jepa/assets --prefix v4
```

---

## 3. Evaluation Modes

Every held-out split is evaluated under four deterministic masking regimes:

* **`blind_single`:** Only the masked target panel and query box are provided (no surrounding panels, no sibling bubbles). Isolates the gain from the deeper 6-layer predictor and 4,096-entry InfoNCE queue relative to v3.
* **`silent_page`:** All surrounding panels on the page are provided using their **masked** visual embeddings only (zero dialogue text exposed anywhere on the page). Tests pure visual page-level context.
* **`causal_context`:** Preceding panels on the page are unmasked (embedding art + prior dialogue), following panels are masked (visual only), and earlier sibling bubbles on the target panel are revealed. Tests causal reading-order prediction.
* **`bidirectional_infill`:** All surrounding panels on the page (before and after the target) are unmasked and all non-target sibling bubbles on the target panel are revealed. Tests full-page dialogue infilling.

---

## 4. Training Progression

Validation selection score (mean of `manga_val` 1-in-10 R@1 across `silent_page`, `causal_context`, and `bidirectional_infill`) peaked at **Epoch 5** (`0.5559`), after which training InfoNCE continued falling (`4.51 -> 4.20`) while validation retrieval plateaued slightly. All test results below use the Epoch 5 `best.pt` checkpoint.

| Epoch | Train Total | Train MSE | Train InfoNCE | Pos Cos | `manga_val` Blind / Silent / Causal / Bidir (1-in-10 R@1) | `comix_val` Blind / Silent / Causal / Bidir (1-in-10 R@1) |
|---:|---:|---:|---:|---:|---|---|
| 1 | 3.299 | 1.224 | 5.373 | 0.289 | 49.8% / 49.7% / 50.6% / 51.0% | 25.3% / 25.3% / 25.8% / 26.3% |
| 2 | 3.071 | 1.207 | 4.936 | 0.301 | 51.3% / 51.5% / 53.2% / 53.9% | 29.1% / 29.1% / 29.9% / 30.6% |
| 3 | 2.988 | 1.200 | 4.776 | 0.305 | 52.1% / 52.3% / 54.4% / 55.3% | 26.3% / 28.6% / 29.6% / 30.1% |
| 4 | 2.919 | 1.196 | 4.642 | 0.309 | 52.7% / 53.1% / 56.7% / 57.3% | 24.6% / 24.3% / 29.4% / 29.1% |
| **5 (best)** | **2.851** | **1.191** | **4.511** | **0.312** | **53.6% / 53.6% / 56.9% / 58.3%** | **25.1% / 25.8% / 27.6% / 29.1%** |
| 6 | 2.785 | 1.186 | 4.383 | 0.317 | 53.1% / 53.4% / 56.2% / 58.0% | 24.6% / 25.3% / 28.1% / 29.4% |
| 7 | 2.728 | 1.182 | 4.274 | 0.322 | 52.3% / 52.9% / 56.3% / 57.7% | 26.1% / 27.1% / 28.6% / 30.4% |
| 8 | 2.692 | 1.179 | 4.204 | 0.325 | 52.1% / 52.6% / 55.2% / 57.1% | 26.3% / 26.6% / 28.4% / 29.6% |

![v4 Page-Context Training Curves](../assets/v4_page_training_curves.png)

---

## 5. Final 4-Split x 4-Mode Evaluation (`best.pt`)

### Held-Out In-Domain Manga (`manga_test`, 4,125 bubbles; `manga_val`, 4,518 bubbles)

| Split | Model / Context Mode | 1-in-10 R@1 (Cos) | 1-in-10 R@5 (Cos) | 1-in-10 MRR | 1-in-50 R@1 (Cos) | 1-in-50 R@5 (Cos) | 1-in-10 R@1 ($L_2$) | Mean Cos |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `manga_test` | Centroid baseline | 10.0% | 50.0% | 0.293 | 2.0% | 10.0% | 10.0% | — |
| `manga_test` | v3 single-panel predictor | 38.2% | 88.8% | 0.581 | 14.4% | 44.3% | **23.5%** | **0.475** |
| `manga_test` | v4 `blind_single` | 53.2% | 93.9% | 0.700 | 24.9% | 59.8% | 21.7% | 0.255 |
| `manga_test` | v4 `silent_page` | 53.2% | 93.9% | 0.701 | 24.9% | 60.5% | 21.7% | 0.256 |
| `manga_test` | v4 `causal_context` | 56.2% | 95.0% | 0.723 | 27.8% | 63.2% | 22.1% | 0.263 |
| `manga_test` | v4 `bidirectional_infill` | **58.1%** | **95.3%** | **0.735** | **28.5%** | **64.5%** | 22.5% | 0.265 |
| `manga_val` | v3 single-panel predictor | 39.5% | 87.8% | 0.592 | 15.9% | 46.1% | **24.0%** | **0.480** |
| `manga_val` | v4 `blind_single` | 53.6% | 94.3% | 0.703 | 27.0% | 61.0% | 22.4% | 0.259 |
| `manga_val` | v4 `silent_page` | 53.6% | 94.1% | 0.704 | 27.3% | 61.2% | 22.6% | 0.261 |
| `manga_val` | v4 `causal_context` | 56.9% | 95.2% | 0.727 | 30.2% | 64.9% | 23.2% | 0.267 |
| `manga_val` | v4 `bidirectional_infill` | **58.3%** | **95.2%** | **0.737** | **31.2%** | **66.2%** | 23.4% | 0.270 |

### Zero-Shot Held-Out Western Comic Books (`comix_test`, 3 unseen color books / 922 bubbles; `comix_val`, 2 books / 395 bubbles)

| Split | Model / Context Mode | 1-in-10 R@1 (Cos) | 1-in-10 R@5 (Cos) | 1-in-10 MRR | 1-in-50 R@1 (Cos) | 1-in-50 R@5 (Cos) | 1-in-10 R@1 ($L_2$) | Mean Cos |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `comix_test` | Centroid baseline | 10.0% | 50.0% | 0.293 | 2.0% | 10.0% | 10.0% | — |
| `comix_test` | v3 single-panel predictor | 26.7% | **80.8%** | 0.478 | 6.8% | 26.8% | 11.7% | **0.335** |
| `comix_test` | v4 `blind_single` | 28.2% | 77.4% | 0.491 | 10.1% | 31.3% | 12.4% | 0.166 |
| `comix_test` | v4 `silent_page` | 29.3% | 78.1% | 0.497 | 10.4% | 33.6% | 12.6% | 0.169 |
| `comix_test` | v4 `causal_context` | 31.2% | 78.3% | 0.515 | 11.8% | 35.4% | 12.9% | 0.179 |
| `comix_test` | v4 `bidirectional_infill` | **32.5%** | 79.7% | **0.524** | **12.6%** | **35.9%** | **13.0%** | 0.181 |
| `comix_val` | v3 single-panel predictor | 27.6% | **79.0%** | 0.487 | **9.9%** | 29.6% | **13.4%** | **0.282** |
| `comix_val` | v4 `blind_single` | 25.1% | 73.4% | 0.462 | 7.3% | 26.1% | 11.4% | 0.162 |
| `comix_val` | v4 `silent_page` | 25.8% | 72.7% | 0.461 | 7.3% | 26.6% | 11.4% | 0.165 |
| `comix_val` | v4 `causal_context` | 27.6% | 77.5% | 0.480 | 8.6% | 29.9% | 11.9% | 0.176 |
| `comix_val` | v4 `bidirectional_infill` | **29.1%** | 77.0% | **0.492** | 8.9% | **30.9%** | 11.6% | 0.179 |

![v4 Page-Context 4-Mode Evaluation Bars](../assets/v4_page_eval_bars.png)

---

## 6. Qualitative SONAR Decodes Across Masking Modes

All target panels below have every speech bubble masked out (only the red query bounding box is drawn on the artwork); no ground-truth text is pictured inside any panel.

![v4 Page-Context Qualitative Grid](../assets/v4_page_eval_qualitative.png)

Notable zero-shot Western comic examples from `comix_test`:
* **Explosion panel (`comix_c01934_p003_p06_b00`, GT: `"A HAND GRENADE!"`):** `blind_single` produces an off-topic legal sentence (`"In the case of an accident, the following shall be taken into consideration:"`), while `silent_page` immediately locks onto `"Fire at the Depot!"` and both `causal_context` and `bidirectional_infill` sharpen it to `"Blast from the Deck!"`.
* **Fleeing suspect (`comix_c01934_p004_p01_b00`, GT: `"SOMEBODY DIDN'T WANT THAT MAP TO BE SEEN! HE TOOK A DESPERATE CHANCE TRYING MURDER AT POLICE HEADQUARTERS!"`):** `causal_context` and `bidirectional_infill` recover office/police/arrest/fleeing semantics (`"...ran away ... call the police"`, `"...arrest, and he ran out of the room"`).
* **Domain prior leakage (`comix_c01934_p003_p03_b00`):** On a noir detective closeup discussing murders and robberies, the predictor correctly predicts murder-investigation dialogue across all modes, but inserts a manga training-corpus name (`"Kira"`), reflecting the manga-only training distribution.

---

## 7. Key Takeaways

1. **Predictor capacity + 4,096-entry duplicate-aware InfoNCE queue is a massive jump by itself:** Even with zero page context (`blind_single`), `manga_test` 1-in-10 Cloze R@1 jumps from `38.2%` (v3) to `53.2%` (**+15.0 pp**) and 1-in-50 R@1 jumps from `14.4%` to `24.9%` (**+10.5 pp**, `12.5x` chance).
2. **Monotonic gains from page context on every split:** Adding surrounding unmasked panels and sibling speech bubbles consistently lifts retrieval across both in-domain manga and zero-shot color Western comics:
   * `manga_test`: `53.2%` (`blind_single`) -> `56.2%` (`causal_context`, `+3.0 pp`) -> **`58.1%`** (`bidirectional_infill`, `+4.9 pp` over `blind_single`, **`+19.9 pp` over v3**; 1-in-50 R@1 reaches **`28.5%`**, nearly `2x` v3 and `14.3x` chance).
   * Zero-shot `comix_test`: `28.2%` (`blind_single`) -> `29.3%` (`silent_page`, `+1.1 pp`) -> `31.2%` (`causal_context`, `+3.0 pp`) -> **`32.5%`** (`bidirectional_infill`, `+4.3 pp` over `blind_single`, `+5.8 pp` over v3; 1-in-50 R@1 reaches **`12.6%`**, `1.85x` v3).
3. **Why `silent_page` adds less than `causal_context` / `bidirectional_infill`:** Neighboring panels are represented as a single pooled 1024-dim vector from frozen `E_V`. For masked neighbors (`silent_page`), one pooled vector compresses fine facial expressions and props, giving modest gains (`+0.0` to `+1.1 pp`). For unmasked neighbors (`causal_context`, `bidirectional_infill`), v3's homomorphic embedding carries the neighbor's dialogue directly inside the same SONAR space—giving `+3.0` to `+4.9 pp` additional lift.
4. **Cosine retrieval sharpness vs. Euclidean magnitude (`L2`) trade-off:** Weighting 4,096-queue InfoNCE equally with MSE (`w_infonce = 0.5, w_mse = 0.5`) pushes predictions away from the shared SONAR corpus centroid—sharpening directional ranking (`+20 pp` cosine R@1) while lowering raw mean cosine (`0.475 -> 0.265`) and keeping strict Euclidean $L_2$ Cloze flat (`22.5%` vs. `23.5%` on `manga_test`, `13.0%` vs. `11.7%` on `comix_test`). Calibration of output norm or higher MSE weight in a brief fine-tuning stage would improve strict $L_2$ if Euclidean decoding is prioritized.
