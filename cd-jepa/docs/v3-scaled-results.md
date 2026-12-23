# CD-JEPA v3 Scaled Results (13 Shards, Duplicate-Aware InfoNCE, Cosine & L2 Cloze)

Results from scaling `manga_train` **4.32×**—from 3 shards (26,397 bubbles, 12,766 panels) to **all 13 `manga-magi-pages` training shards** (**114,014 bubbles, 55,332 panels**)—while keeping `train-00003.parquet` (`manga_val`: 4,518 bubbles; `manga_test`: 4,125 bubbles) and all 5 public-domain color Western comic books (`comix_val`: 395 bubbles; `comix_test`: 922 bubbles) **100% frozen** for apples-to-apples evaluation.

Training ran for 3 epochs over all 13 shards (`v3_scaled_infonce` Epoch 1 + `v3_scaled_infonce_ep2_3` Epochs 2–3, cumulative Epochs 8–10 initialized from `v2_infonce_extended/best.pt`) with:
* **`batch_size = 64`** (63 in-batch negatives per sample, 2× v1/v2),
* **Duplicate-aware InfoNCE** (masking off-diagonal pairs sharing identical normalized dialogue text to $-\infty$),
* **Overlapping text-box masking fix** (masking any detected text box with $\ge 30\%$ containment inside a panel crop), and
* **Window-averaged 50-step diagnostics** (`grad_norm`, `infonce_pos_cos`, `infonce_hard_neg_cos`, `infonce_masked_negs`, worst-spike batch IDs).

**Headline gains (`v2` 3 shards → `v3` 13 shards):**
* **Homomorphic subtraction (`E_V(I_unmasked) - E_V(I_{\{i\}}) ≈ E_SONAR(t_i)`):**
  * `manga_test` 1-in-10 R@1: `91.7%` → **95.3%** (1-in-50 R@1: `82.8%` → **91.0%**; strict Euclidean **$L_2$ 1-in-10 R@1 = 78.7%**, 1-in-50 $L_2$ = **67.0%**).
  * Zero-shot unseen color Western comic books (`comix_test`, 3 books): 1-in-10 R@1 `90.0%` → **97.0%** (**+7.0 pp**), 1-in-50 R@1 `73.3%` → **90.5%** (**+17.2 pp**; strict Euclidean **$L_2$ 1-in-10 R@1 = 58.2%**).
* **Pure visual JEPA prediction (`P_phi(S_all_masked, z_i)`, zero text seen):**
  * `manga_test` 1-in-10 R@1: `32.4%` → **38.2%** (**+5.8 pp**, nearly 4× chance), R@5: `84.6%` → **88.8%**, 1-in-50 R@1: `10.8%` → **14.4%** (**7.2× chance**).
  * Zero-shot `comix_test` 1-in-10 R@1: `24.4%` → **26.7%** (**+2.3 pp**), R@5: `77.8%` → **80.8%**.
* **Visual representation health improved with scale:** `manga_test` visual anchor correlation rose from `0.717` → **0.754** with `e_masked` effective rank **85.0** (`89.7` on `comix_test`).

---

## Reproduction Commands

From the repository root:

```sh
hf download masterofaudio2077/manga-magi-pages \
  data/train-00004.parquet data/train-00005.parquet data/train-00006.parquet \
  data/train-00007.parquet data/train-00008.parquet data/train-00009.parquet \
  data/train-00010.parquet data/train-00011.parquet data/train-00012.parquet \
  data/train-00013.parquet \
  --repo-type dataset --revision 7484037842ac78638d447b6878021312fe953657 \
  --local-dir cd-jepa/data/raw/manga

uv run cdjepa data prepare \
  --output-dir cd-jepa/data/processed_v3 \
  --manga-train-shards auto \
  --manga-eval-shard train-00003.parquet \
  --reuse-comix-ocr-from cd-jepa/data/processed/bubbles.parquet

uv run cdjepa data encode --processed-dir cd-jepa/data/processed_v3 \
  --sonar-batch-size 256 --siglip-batch-size 128

uv run cdjepa eval build --processed-dir cd-jepa/data/processed_v3

uv run cdjepa train \
  --run-name v3_scaled_infonce \
  --processed-dir cd-jepa/data/processed_v3 \
  --init-from cd-jepa/runs/v2_infonce_extended/best.pt \
  --warmup-epochs 0 --epochs 1 --batch-size 64 \
  --lr-head 1.5e-4 --lr-backbone 8e-6 --pred-reg infonce --w-pred-reg 0.2

uv run cdjepa train \
  --run-name v3_scaled_infonce_ep2_3 \
  --processed-dir cd-jepa/data/processed_v3 \
  --init-from cd-jepa/runs/v3_scaled_infonce/best.pt \
  --warmup-epochs 0 --epochs 2 --batch-size 64 \
  --lr-head 1.0e-4 --lr-backbone 5e-6 --pred-reg infonce --w-pred-reg 0.2

uv run cdjepa eval run \
  --checkpoint cd-jepa/runs/v3_scaled_infonce_ep2_3/best.pt \
  --processed-dir cd-jepa/data/processed_v3
```

---

## 10-Epoch Progression and Scaling Comparison

![CD-JEPA v3 10-epoch training curves and validation progression](../assets/v3_training_curves.png)

![CD-JEPA v1 to v3 scaling comparison across held-out manga and zero-shot CoMix](../assets/v3_scaling_comparison.png)

![CD-JEPA v3 final 4-split evaluation bar chart](../assets/v3_final_eval_bars.png)

---

## Final 4-Split Quantitative Results (`v3_scaled_infonce_ep2_3/best.pt`)

### 1. Homomorphic Subtraction (`E_V(I_unmasked) - E_V(I_{\{i\}}) ≈ E_SONAR(t_i)`)

| Split | Bubbles | Cosine 1-in-10 R@1 | **L2 1-in-10 R@1** | Cosine 1-in-50 R@1 | **L2 1-in-50 R@1** | Single Cos | Multi Cos | Rel L2 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `manga_val` | 4,518 | **0.970** | **0.811** | **0.938** | **0.692** | 0.717 | 0.790 | 0.673 |
| `manga_test` | 4,125 | **0.953** | **0.787** | **0.910** | **0.670** | 0.701 | 0.793 | 0.692 |
| `comix_val` (zero-shot) | 395 | **0.977** | **0.516** | **0.899** | **0.276** | 0.520 | 0.594 | 0.855 |
| `comix_test` (zero-shot) | 922 | **0.970** | **0.582** | **0.905** | **0.399** | 0.583 | 0.656 | 0.810 |

### 2. Pure Visual JEPA Prediction (`P_phi(S_all_masked, z_i) ≈ E_SONAR(t_i)`, No Text Seen)

| Split | Bubbles | Cosine 1-in-10 R@1 | **L2 1-in-10 R@1** | Cosine 1-in-10 R@5 | Cosine 1-in-50 R@1 | Cosine |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `manga_val` | 4,518 | **0.395** | 0.240 | **0.878** | **0.159** | 0.480 |
| `manga_test` | 4,125 | **0.382** | 0.235 | **0.888** | **0.144** | 0.475 |
| `comix_val` (zero-shot) | 395 | **0.276** | 0.134 | **0.790** | **0.099** | 0.282 |
| `comix_test` (zero-shot) | 922 | **0.267** | 0.117 | **0.808** | **0.068** | 0.335 |

### 3. Collapse and Visual Retention Diagnostics (`E_V(I_all_masked)`)

| Split | `e_masked` Per-Dim Std ($\sigma_{\text{SONAR}}$) | Effective Rank | Visual Anchor Correlation |
| :--- | ---: | ---: | ---: |
| `manga_val` | 0.925 | 70.6 | 0.700 |
| `manga_test` | 1.638 | 85.0 | **0.754** |
| `comix_val` (zero-shot) | 0.207 | 76.0 | 0.443 |
| `comix_test` (zero-shot) | 0.334 | 89.7 | 0.586 |

---

## Qualitative Norm-Matched SONAR Decodes (`v3_scaled_infonce_ep2_3`)

![CD-JEPA v3 qualitative evaluation grid](../assets/v3_scaled_eval_qualitative.png)

---

## Key Takeaways

1. **Data scale unlocked massive zero-shot homomorphic gains:** Scaling `manga_train` from 3 to 13 shards pushed zero-shot unseen color Western comic book homomorphic retrieval (`comix_test`) to **97.0%** 1-in-10 R@1 and **90.5%** 1-in-50 R@1 (+17.2 pp over v2), while improving `manga_test` visual anchor correlation to **0.754**.
2. **Cosine vs. strict Euclidean $L_2$ Cloze confirms both magnitude fidelity and out-of-domain scale attenuation:** On in-domain manga, strict $L_2$ homomorphic 1-in-10 R@1 reaches **78.7–81.1%** (67.0–69.2% 1-in-50), confirming both direction and Euclidean magnitude align with frozen SONAR. On zero-shot color Western comics, direction is nearly saturated (`97.0%` cosine R@1) while $L_2$ R@1 is lower (`58.2%`), directly quantifying out-of-domain magnitude attenuation (`rel_l2 = 0.810` vs. `0.692` on manga).
3. **Single-panel visual prediction climbed cleanly to `38.2%` R@1 / `88.8%` R@5 (`manga_test`) and `26.7%` R@1 / `80.8%` R@5 (`comix_test`),** motivating **v4 Page-Level Masked CD-JEPA** (`PageContextPredictor` + 4,096-entry duplicate-aware InfoNCE queue) to supply multi-panel narrative context across arbitrary masked and unmasked panels on the same comic page.
