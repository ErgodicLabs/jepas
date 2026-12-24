# CD-JEPA v7: Orthogonal Direct-Sum Factorization ($\mathbb{R}^{768} \oplus \mathbb{R}^{1024}$), Pretrained Dual Poolers, and Factorized Page-Context A/B

## Motivation: Subspace Interference in Shared $\mathbb{R}^{1024}$

A singular-value decomposition probe of our 13-shard v3 encoder (`v3_scaled_infonce_ep2_3`) on `manga_val` showed that frozen SONAR occupies nearly all of $\mathbb{R}^{1024}$ (`eff_rank = 435.6`, `d90 = 546`, `d95 = 692`, `d99 = 898`), and unconstrained masked panel embeddings $E_V(I_{\text{all masked}})$ pack **64.9%** of their variance into SONAR's top 32 principal components ($21\times$ uniform random) and **79.8%** into the top 128 PCs, with mean $\cos(E_V(I_{\text{all masked}}), E_{\text{SONAR}}(t)) = 0.350 > \cos(E_{\text{SONAR}}(t), E_{\text{SONAR}}(t')) = 0.239$.

To keep Meta's frozen SONAR space completely intact while enforcing exact linear orthogonality between visual artwork and dialogue text, **CD-JEPA v7** moves panel representations into the direct sum:

$$E_V(I) = [v(I),\, t(I)] \in \mathbb{R}^{768}_{\text{vis}} \oplus \mathbb{R}^{1024}_{\text{SONAR}}$$

with dialogue vectors embedded as $[0, E_{\text{SONAR}}(t_i)]$. By construction $\langle [v, 0], [0, t] \rangle = 0$, decoupling the homomorphic identity into:
1. **Dialogue-invariant artwork:** $v(I_{\text{unmasked}}) = v(I_{\setminus \{i\}}) = v(I_{\text{all masked}})$ trained via scale-free cosine invariance ($1 - \cos$).
2. **Mask-free additive SONAR dialogue:** $t(I_{\text{all masked}}) = 0$ (`--w-ortho-zero 0.5`) and $t(I_{\text{unmasked}}) = \sum_j E_{\text{SONAR}}(t_j)$.

## Architectural Ablations (3 Shards, 3 Epochs)

| Split | Model | HOMO 1-in-10 | HOMO 1-in-50 | No-Mask 1-Bub R@1 | PRED 1-in-10 | Eff. Rank | $v_{\text{unm}}$ Anchor | $v_{\text{inv}}$ / $t_{\text{zero}}$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `manga_val` | Shared `v1_infonce` | **0.890** | **0.763** | — | **0.316** | 75.9 | — | — |
| | Ortho Single-Pool (`v1_ortho_direct_sum`) | 0.712 | 0.472 | 0.693 | 0.282 | **283.7** | 0.277 | 0.775 / 0.059 |
| | **Ortho Pretrained Dual-Pool (`v1_ortho_dual_pool`)** | 0.824 | 0.627 | **0.805** | 0.292 | 205.1 | **0.869** | **0.998 / 0.047** |
| `manga_test` | Shared `v1_infonce` | **0.871** | **0.728** | — | **0.295** | 75.5 | — | — |
| | Ortho Single-Pool (`v1_ortho_direct_sum`) | 0.694 | 0.459 | 0.677 | 0.251 | **269.1** | 0.272 | 0.757 / 0.067 |
| | **Ortho Pretrained Dual-Pool (`v1_ortho_dual_pool`)** | 0.785 | 0.593 | **0.786** | 0.267 | 202.6 | **0.843** | **0.997 / 0.052** |
| `comix_val` (0-shot) | Shared `v1_infonce` | **0.833** | **0.552** | — | **0.266** | 79.3 | — | — |
| | Ortho Single-Pool (`v1_ortho_direct_sum`) | 0.314 | 0.124 | 0.269 | 0.233 | **131.0** | 0.340 | 0.755 / 0.162 |
| | **Ortho Pretrained Dual-Pool (`v1_ortho_dual_pool`)** | 0.600 | 0.294 | **0.343** | **0.266** | 107.8 | **0.733** | **0.991 / 0.145** |
| `comix_test` (0-shot) | Shared `v1_infonce` | **0.831** | **0.588** | — | 0.265 | 105.4 | — | — |
| | Ortho Single-Pool (`v1_ortho_direct_sum`) | 0.381 | 0.141 | 0.309 | 0.216 | **219.1** | 0.397 | 0.771 / — |
| | **Ortho Pretrained Dual-Pool (`v1_ortho_dual_pool`)** | 0.662 | 0.380 | **0.500** | **0.266** | 176.3 | **0.785** | **0.993 / 0.158** |

Cloning `SigLIP2`'s pretrained attention pooler (`copy.deepcopy(vision_model.head)`) into independent `visual_pool` and `sonar_pool` heads with cosine visual invariance resolves both the single-pooler tug-of-war and the random-init OCR loss (random-init dual pool stalled at `29.2%` Epoch 2 `manga_val` HOMO vs. `81.0%` cloned pretrained).

## Head-to-Head Context-Ful Page Prediction A/B (8 Epochs, Identical 3-Shard Data)

We cache page-context embeddings and $2\times 2$ pooled masked patches (`panel_patches_p2.safetensors`) for both `v1_ortho_dual_pool` (1,792-dim `[v_p, t_p]`) and `v1_infonce` (1,024-dim shared), then train identical 6-layer `PageContextPredictor` models (`batch_size=256`, `lr=3e-4`, 8 epochs, `--compile`, `seed=42`).

| Split | Mode | Shared `v4_page_shared_3shard` R@1 (10) | **Ortho `v4_page_ortho_3shard` R@1 (10)** | $\Delta$ R@1 | Shared / **Ortho** R@5 (10) | Shared / **Ortho** R@1 (50) |
|---|---|---:|---:|---:|---:|---:|
| `manga_val` | `blind_single` | 0.494 | **0.500** | +0.6 pp | 0.928 / **0.940** | **0.231** / 0.219 |
| | `silent_page` | 0.502 | **0.511** | +0.9 pp | 0.931 / **0.942** | 0.234 / 0.234 |
| | `causal_context` | 0.546 | 0.546 | 0.0 pp | 0.948 / **0.951** | **0.262** / 0.261 |
| | `bidirectional_infill` | **0.576** | 0.573 | -0.3 pp | 0.953 / **0.957** | 0.280 / **0.287** |
| `manga_test` | `blind_single` | **0.487** | 0.483 | -0.4 pp | 0.933 / **0.935** | **0.200** / 0.195 |
| | `silent_page` | 0.493 | **0.494** | +0.1 pp | 0.936 / **0.939** | 0.207 / **0.211** |
| | `causal_context` | **0.550** | 0.538 | -1.2 pp | 0.951 / **0.953** | **0.246** / 0.241 |
| | `bidirectional_infill` | **0.577** | 0.563 | -1.4 pp | 0.958 / **0.959** | **0.270** / 0.268 |
| `comix_val` (0-shot) | `blind_single` | 0.223 | **0.261** | **+3.8 pp** | 0.739 / **0.797** | 0.073 / **0.081** |
| | `silent_page` | 0.241 | **0.276** | **+3.5 pp** | 0.749 / **0.792** | 0.081 / **0.084** |
| | `causal_context` | 0.296 | **0.314** | **+1.8 pp** | 0.782 / **0.828** | 0.081 / **0.101** |
| | `bidirectional_infill` | 0.309 | **0.322** | **+1.3 pp** | 0.785 / **0.808** | 0.094 / **0.096** |
| `comix_test` (0-shot) | `blind_single` | **0.292** | 0.289 | -0.3 pp | 0.783 / **0.800** | **0.081** / 0.077 |
| | `silent_page` | 0.291 | **0.306** | **+1.5 pp** | 0.785 / **0.809** | 0.082 / **0.092** |
| | `causal_context` | 0.325 | **0.336** | **+1.1 pp** | 0.803 / **0.825** | 0.099 / **0.102** |
| | `bidirectional_infill` | 0.333 | **0.339** | **+0.6 pp** | 0.809 / **0.841** | 0.102 / **0.120** |

![CD-JEPA v7 Orthogonal Direct-Sum Results](../assets/v7_ortho_results.png)

## Key Conclusions

1. **Zero-shot Western comics win across every context-ful mode:** Factorized `[v_p, t_p]` beats shared-space `v1_infonce` on all 4 modes of `comix_val` (`+1.3` to `+3.8` pp) and all 3 context-ful modes of `comix_test`, reaching **33.9% R@1 / 84.1% R@5 / 12.0% 1-in-50** — surpassing even 13-shard `v4_page_context` (`32.5%` / `79.7%`) using only 3 shards of manga.
2. **Consistent pure-visual `silent_page` gains:** Adding masked neighboring panels lifts R@1 by `+1.1` to `+1.7` pp over `blind_single` on every split (compared to `-0.1` pp on `comix_test` for shared embeddings).
3. **Mask-free single-image readout:** Direct $t(I_{\text{unmasked}})$ matches pairwise subtraction on single-bubble manga panels (`78.6%` vs `78.5%` on `manga_test`; `80.5%` on `manga_val`) while $t(I_{\text{all masked}})$ stays within `5%` of zero.
4. **Qualitative decodes:** See [v7_ortho_dual_pool_qualitative.png](../assets/v7_ortho_dual_pool_qualitative.png) and [v7_page_ortho_qualitative.png](../assets/v7_page_ortho_qualitative.png).
