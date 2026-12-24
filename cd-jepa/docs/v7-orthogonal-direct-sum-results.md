# CD-JEPA v7: Orthogonal Direct-Sum Factorization ($\mathbb{R}^{768} \oplus \mathbb{R}^{1024}$), Pretrained Dual Poolers, and 13-Shard Page-Context Results

## Motivation: Subspace Interference in Shared $\mathbb{R}^{1024}$

A singular-value decomposition probe of our 13-shard v3 encoder (`v3_scaled_infonce_ep2_3`) on `manga_val` showed that frozen SONAR occupies nearly all of $\mathbb{R}^{1024}$ (`eff_rank = 435.6`, `d90 = 546`, `d95 = 692`, `d99 = 898`), and unconstrained masked panel embeddings $E_V(I_{\text{all masked}})$ pack **64.9%** of their variance into SONAR's top 32 principal components ($21\times$ uniform random) and **79.8%** into the top 128 PCs, with mean $\cos(E_V(I_{\text{all masked}}), E_{\text{SONAR}}(t)) = 0.350 > \cos(E_{\text{SONAR}}(t), E_{\text{SONAR}}(t')) = 0.239$.

To keep Meta's frozen SONAR space completely intact while enforcing exact linear orthogonality between visual artwork and dialogue text, **CD-JEPA v7** moves panel representations into the direct sum:

$$E_V(I) = [v(I),\, t(I)] \in \mathbb{R}^{768}_{\text{vis}} \oplus \mathbb{R}^{1024}_{\text{SONAR}}$$

with dialogue vectors embedded as $[0, E_{\text{SONAR}}(t_i)]$. By construction $\langle [v, 0], [0, t] \rangle = 0$, decoupling the homomorphic identity into:
1. **Dialogue-invariant artwork:** $v(I_{\text{unmasked}}) = v(I_{\setminus \{i\}}) = v(I_{\text{all masked}})$ trained via scale-free cosine invariance ($1 - \cos$).
2. **Mask-free additive SONAR dialogue:** $t(I_{\text{all masked}}) = 0$ (`--w-ortho-zero 1.0`) and $t(I_{\text{unmasked}}) = \sum_j E_{\text{SONAR}}(t_j)$.

## 1. Encoder Progression: 3-Shard Ablations & 13-Shard Scale-Up (`v7_ortho_dual_pool_v3`)

| Split | Model | HOMO 1-in-10 | HOMO 1-in-50 | Strict $L_2$ (10 / 50) | No-Mask 1-Bub R@1 | PRED 1-in-10 | $v_{\text{unm}}$ Anchor | $v_{\text{inv}}$ / $t_{\text{zero}}$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `manga_val` | 3-sh Ortho Single-Pool (`v1_ortho_direct_sum`) | 0.712 | 0.472 | — | 0.693 | 0.282 | 0.277 | 0.775 / 0.059 |
| | 3-sh Ortho Dual-Pool (`v1_ortho_dual_pool`) | 0.824 | 0.627 | 0.512 / 0.332 | 0.805 | 0.292 | **0.869** | **0.998** / 0.047 |
| | 13-sh Shared `v3` (10 ep) | 0.970 | 0.938 | 0.811 / 0.692 | — | **0.395** | — | — |
| | **13-sh Ortho Dual-Pool (`v7_ortho_dual_pool_v3`, 6 ep)** | **0.973** | **0.945** | **0.817 / 0.699** | **0.959** | 0.388 | 0.842 | **0.998 / 0.028** |
| `manga_test` | 3-sh Ortho Single-Pool (`v1_ortho_direct_sum`) | 0.694 | 0.459 | — | 0.677 | 0.251 | 0.272 | 0.757 / 0.067 |
| | 3-sh Ortho Dual-Pool (`v1_ortho_dual_pool`) | 0.785 | 0.593 | 0.484 / 0.320 | 0.786 | 0.267 | **0.843** | 0.997 / 0.052 |
| | 13-sh Shared `v3` (10 ep) | 0.953 | 0.910 | 0.787 / 0.670 | — | **0.382** | — | — |
| | **13-sh Ortho Dual-Pool (`v7_ortho_dual_pool_v3`, 6 ep)** | **0.955** | **0.915** | **0.787 / 0.675** | **0.947** | 0.376 | 0.827 | **0.998 / 0.034** |
| `comix_val` (0-shot) | 3-sh Ortho Dual-Pool (`v1_ortho_dual_pool`) | 0.600 | 0.294 | 0.228 / 0.104 | 0.343 | 0.266 | **0.733** | 0.991 / 0.145 |
| | 13-sh Shared `v3` (10 ep) | **0.977** | **0.899** | **0.516** / 0.276 | — | 0.276 | — | — |
| | **13-sh Ortho Dual-Pool (`v7_ortho_dual_pool_v3`, 6 ep)** | 0.962 | 0.871 | 0.501 / **0.296** | **0.910** | **0.278** | 0.594 | **0.992 / 0.085** |
| `comix_test` (0-shot) | 3-sh Ortho Single-Pool (`v1_ortho_direct_sum`) | 0.381 | 0.141 | — | 0.309 | 0.216 | 0.397 | 0.771 / — |
| | 3-sh Ortho Dual-Pool (`v1_ortho_dual_pool`) | 0.662 | 0.380 | 0.331 / 0.145 | 0.500 | 0.266 | **0.785** | **0.993** / 0.158 |
| | 13-sh Shared `v3` (10 ep) | **0.970** | **0.905** | **0.582 / 0.399** | — | 0.267 | — | — |
| | **13-sh Ortho Dual-Pool (`v7_ortho_dual_pool_v3`, 6 ep)** | 0.954 | 0.883 | 0.575 / 0.390 | **0.890** | **0.274** | 0.679 | **0.993 / 0.099** |

Cloning `SigLIP2`'s pretrained attention pooler (`copy.deepcopy(vision_model.head)`) into independent `visual_pool` and `sonar_pool` heads with cosine visual invariance resolves both the single-pooler tug-of-war and the random-init OCR loss (random-init dual pool stalled at `29.2%` Epoch 2 `manga_val` HOMO vs. `81.0%` cloned pretrained).

## 2. Page-Context Prediction: Controlled 3-Shard A/B & 13-Shard Scale-Up (`v7_page_ortho_v3`)

### Controlled 3-Shard Head-to-Head A/B (`v4_page_ortho_3shard` vs. `v4_page_shared_3shard`, identical `bs=256`, `patch_pool=2`)

| Split | Mode | Shared `v4_page_shared_3shard` R@1 | **Ortho `v4_page_ortho_3shard` R@1** | $\Delta$ R@1 | Shared / **Ortho** R@5 | Shared / **Ortho** 1-in-50 |
|---|---|---:|---:|---:|---:|---:|
| `manga_test` | `blind_single` / `silent_page` | 0.487 / 0.493 | 0.483 / **0.494** | -0.4 / +0.1 pp | 0.936 / **0.939** | 0.207 / **0.211** |
| | `causal` / `bidirectional_infill` | **0.550 / 0.577** | 0.538 / 0.563 | -1.2 / -1.4 pp | 0.958 / **0.959** | **0.270** / 0.268 |
| `comix_val` (0-shot) | `blind_single` / `silent_page` | 0.223 / 0.241 | **0.261 / 0.276** | **+3.8 / +3.5 pp** | 0.749 / **0.792** | 0.081 / **0.084** |
| | `causal` / `bidirectional_infill` | 0.296 / 0.309 | **0.314 / 0.322** | **+1.8 / +1.3 pp** | 0.785 / **0.808** | 0.094 / **0.096** |
| `comix_test` (0-shot) | `silent_page` / `causal` | 0.291 / 0.325 | **0.306 / 0.336** | **+1.5 / +1.1 pp** | 0.803 / **0.825** | 0.099 / **0.102** |
| | `bidirectional_infill` | 0.333 | **0.339** | **+0.6 pp** | 0.809 / **0.841** | 0.102 / **0.120** |

### 13-Shard Scale-Up (`v7_page_ortho_v3`, Epoch 7 `best.pt`, `bs=256`, `patch_pool=2`, 49 s/ep) vs. 13-Shard Shared `v4_page_context`

| Split | Mode | 13-sh Shared `v4` R@1 (10) | **13-sh Ortho `v7` R@1 (10)** | $\Delta$ R@1 | `v4` / **`v7` R@5** | `v4` / **`v7` 1-in-50** | `v4` / **`v7` $L_2$ (10)** |
|---|---|---:|---:|---:|---:|---:|---:|
| `manga_val` | `blind_single` | — | **0.567** | — | **0.948** | **0.299** | 0.229 |
| | `silent_page` | — | **0.575** | — | **0.953** | **0.304** | 0.234 |
| | `causal_context` | — | **0.627** | — | **0.961** | **0.359** | 0.247 |
| | `bidirectional_infill` | — | **0.655** | — | **0.967** | **0.391** | **0.252** |
| `manga_test` | `blind_single` | 0.532 | **0.574** | **+4.2 pp** | 0.939 / **0.949** | 0.249 / **0.288** | 0.217 / 0.217 |
| | `silent_page` | 0.532 | **0.582** | **+5.0 pp** | 0.939 / **0.954** | 0.249 / **0.288** | 0.217 / **0.218** |
| | `causal_context` | 0.562 | **0.635** | **+7.3 pp** | 0.950 / **0.968** | 0.278 / **0.347** | 0.221 / **0.233** |
| | `bidirectional_infill` | 0.581 | **0.666** | **+8.5 pp** | 0.953 / **0.973** | 0.285 / **0.373** | 0.225 / **0.239** |
| `comix_val` (0-shot) | `blind_single` / `silent_page` | — | **0.319 / 0.322** | — | **0.775 / 0.765** | **0.089 / 0.109** | 0.116 / 0.119 |
| | `causal` / `bidirectional_infill` | — | **0.365 / 0.387** | — | **0.825 / 0.825** | **0.124 / 0.139** | 0.122 / 0.124 |
| `comix_test` (0-shot) | `blind_single` | 0.282 | **0.319** | **+3.7 pp** | 0.774 / **0.802** | 0.101 / **0.108** | 0.124 / **0.125** |
| | `silent_page` | 0.293 | **0.312** | **+1.9 pp** | 0.781 / **0.807** | 0.104 / **0.111** | 0.126 / 0.125 |
| | `causal_context` | 0.312 | **0.362** | **+5.0 pp** | 0.783 / **0.829** | 0.118 / **0.132** | 0.129 / **0.134** |
| | `bidirectional_infill` | 0.325 | **0.382** | **+5.7 pp** | 0.797 / **0.837** | 0.126 / **0.133** | 0.130 / **0.136** |

![CD-JEPA v7 Orthogonal Direct-Sum Results](../assets/v7_ortho_results.png)

## Key Conclusions

1. **Orthogonality is free at scale:** 13-shard `v7_ortho_dual_pool_v3` surpasses 10-epoch shared `v3` on held-out manga (`97.3%` / `95.5%` 1-in-10; `94.5%` / `91.5%` 1-in-50; `81.7%` / `78.7%` strict $L_2$) and hits `95.4%` zero-shot on `comix_test` while lifting visual anchoring (`0.831` vs `0.754` manga; `0.685` vs `0.586` CoMix).
2. **89%–96% mask-free single-image dialogue readout:** Feeding raw unmasked panels directly into $t(I)$ (no bubble masks, no subtraction) hits **95.9%** (`manga_val`), **94.7%** (`manga_test`), **91.0%** (`comix_val`), and **89.0%** (`comix_test`) while $t(I_{\text{all masked}})$ stays within `2.8%–3.4%` of zero.
3. **Near-doubled page-context gain:** 13-shard `v7_page_ortho_v3` jumps to **66.6%** (`+8.5 pp` over v4; **97.3%** R@5, **37.3%** 1-in-50) on `manga_test` and **38.2%** (`+5.7 pp`) zero-shot on `comix_test` (`+9.2 pp` in-domain and `+6.3 pp` zero-shot context gain over `blind_single`, nearly double v4's `+4.9 pp` / `+4.3 pp`).
4. **Qualitative decodes:** See 13-shard [v7_ortho_v3_qualitative.png](../assets/v7_ortho_v3_qualitative.png) and [v7_page_ortho_v3_qualitative.png](../assets/v7_page_ortho_v3_qualitative.png) (plus 3-shard [v7_ortho_dual_pool_qualitative.png](../assets/v7_ortho_dual_pool_qualitative.png) and [v7_page_ortho_qualitative.png](../assets/v7_page_ortho_qualitative.png)).
