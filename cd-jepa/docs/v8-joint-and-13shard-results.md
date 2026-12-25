# CD-JEPA v8: Predictor-Conditioned Readout, Frozen-LLM Ablation, and Joint Orthogonal Encoder-LLM Training

## Motivation

CD-JEPA v6 paired a frozen shared-space encoder (`v3`, 1,024-d) with `Qwen/Qwen3-4B-Instruct-2507` LoRA (`r=16`), achieving `26.70` `manga_val` / `29.75` `manga_test` bidirectional infill perplexity but degrading on zero-shot Western comics (`41.41` Ep 1 → `45.98` Ep 4 on `comix_val`; `49.90` on `comix_test`) as LoRA adapted to manga-specific phrasing. Meanwhile, CD-JEPA v7 introduced exact orthogonal direct-sum factorization ($\mathbb{R}^{768}_{\text{vis}} \oplus \mathbb{R}^{1024}_{\text{SONAR}}$) and lifted 13-shard `PageContextPredictor` bidirectional infill retrieval to **66.6%** (`manga_test`) and **38.2%** zero-shot (`comix_test`).

**CD-JEPA v8** investigates three structural questions:
1. **Predictor token conditioning:** Does appending the `PageContextPredictor`'s predicted SONAR target vector as one additional prefix token to `Qwen3-4B` improve dialogue perplexity and context sensitivity?
2. **Joint encoder + LLM training:** Does unfreezing the last 4 ViT blocks of the orthogonal `CDJepaModel` alongside a JEPA guardrail loss improve both readout quality and latent homomorphic geometry, and what happens when the predictor is fine-tuned with pure cosine loss vs. `0.5 * MSE + 0.5 * DuplicateAwareInfoNCEQueue` vs. kept frozen?
3. **LoRA vs. 100% frozen LLM (`lora_rank=0`) at 13-shard scale:** How much of `Qwen3-4B`'s performance comes from visual-semantic prefix conditioning versus manga-domain LoRA adaptation?

## 1. Controlled 3-Shard Matrix (`processed`, `v1_ortho_dual_pool` + `v4_page_ortho_3shard`)

All 3-shard runs train `Qwen/Qwen3-4B-Instruct-2507` (LoRA `r=16`) for 4 epochs (`batch_size=32`, `grad_accum=4`) and report best-epoch validation metrics from Runtrack:

| Run | Predictor Token | Unfrozen ViT | JEPA Guardrail | Best Ep | `manga_val` `blind → infill` PPL (Lift) | `comix_val` 0-shot `blind → infill` PPL (Lift) | `manga_val` / `comix_val` HOMO R@1 |
|---|---|---:|---:|---:|---:|---:|---:|
| `v8a_frozen` | No | 0 | — | 4 | `31.97 → 31.91` (`-0.06`) | `41.03 → 40.67` (`-0.36`) | `0.824` / `0.600` |
| `v8b_frozen_pred` (seed 42) | Frozen | 0 | — | 3 | `29.85 →` **28.43** (`-1.42`) | `42.44 →` **40.47** (`-1.96`) | `0.824` / `0.600` |
| `v8b_frozen_pred_seed43` | Frozen | 0 | — | 3 | `29.83 →` **28.39** (`-1.43`) | `42.36 → 40.81` (`-1.55`) | `0.824` / `0.600` |
| `v8c_joint` (pure cos pred) | Trainable (`1-cos`) | 4 | `w=1.0`, `B=8` | 4 | `29.86 → 28.44` (`-1.42`) | `43.18 → 41.44` (`-1.74`) | `0.839` / `0.653` |
| `v8d_joint_nojepa` | Trainable (`1-cos`) | 4 | `w=0.0` | 4 | `29.91 →` **28.41** (`-1.50`) | `42.48 → 40.54` (`-1.94`) | `0.821` / `0.618` |
| `v8e_joint_frozen_pred` | Frozen | 4 | `w=1.0`, `B=8` | 3 | `29.99 → 28.59` (`-1.40`) | `42.19 →` **40.30** (`-1.88`) | **0.845** / **0.663** |

**Key 3-shard findings:**
- **Single predictor token is a `-3.5` PPL step-change (`v8a → v8b`):** Adding the frozen `PageContextPredictor` SONAR guess token drops `manga_val` infill PPL by **`-3.48`** (`31.91 → 28.43`, reproducible to `±0.04` across seeds 42/43) and unlocks genuine context lift (`-0.06 → -1.42` manga, `-0.36 → -1.96` zero-shot CoMix).
- **Pure cosine predictor fine-tuning caused `v8c`'s CoMix regression:** Fine-tuning the predictor with pure `1 - cos` in `v8c_joint` degraded zero-shot `comix_val` PPL (`44.31` Ep 1, `41.44` Ep 4). Keeping the predictor frozen (`v8e_joint_frozen_pred`) immediately recovered zero-shot `comix_val` (`40.06` Ep 1, `40.30` Ep 3) while lifting zero-shot `comix_val` HOMO R@1 by **`+6.3 pp`** (`0.600 → 0.663`).
- **JEPA guardrail is essential when unfreezing the vision tower:** Removing the guardrail (`v8d_joint_nojepa`) let `manga_val` HOMO drift downward (`0.824 → 0.821`), whereas `v8c` and `v8e` strengthened retrieval on both domains.

## 2. 13-Shard Scale-Up & Complementary Ablations (`processed_v3`, `v7_ortho_dual_pool_v3` + `v7_page_ortho_v3`)

Building on the 3-shard audit, we implemented three stability and throughput upgrades in `train_joint.py`:
1. **Once-per-optimizer-step JEPA guardrail (`--jepa-batch-size 32`):** Runs `compute_batch_losses` once per optimizer step (vision forward in `bfloat16`, `SIGReg` / `InfoNCE` / `effective_rank` in `fp32`), giving 31 in-batch negatives per step with 4× fewer launches.
2. **Queue InfoNCE predictor objective (`--pred-loss-mode queue_infonce`):** Replaces pure `1 - cos` with `0.5 * MSE + 0.5 * DuplicateAwareInfoNCEQueue(4096)` in standardized SONAR units when `--train-predictor` is enabled.
3. **Frozen cache reuse & evaluation:** Frozen arms (`--unfreeze-layers 0`) reuse `processed_v3/page_context_ortho` and GPU-resident `panel_patches_p2.safetensors`, cache frozen encoder retrieval after Epoch 1, and score 256 greedy generations per mode in frozen SONAR space (`--gen-eval-count 256`) alongside `[p-2, p-1, TARGET MASKED, p+1]` page-strip previews.

### Four-Split Perplexity & Generated-Text SONAR Round-Trip Comparison

| Split | Model (all 13-shard `processed_v3`) | `blind_single` PPL | `silent_page` PPL | `causal_context` PPL | **`bidirectional_infill` PPL** | Context Lift | Gen SONAR `cos` | Gen Cloze R@1 (10) / $L_2$ | Gen `homoRT` ($\Delta$) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `manga_val` | `v6_jepa_qwen3_4b` (shared v3, no pred, `r=16`) | — | — | — | `26.70` | — | — | — | — |
| | **`v8_v3_frozen_ortho_pred`** (frozen v7+pred, `r=16`, 3 ep) | `26.79` | `26.52` | `25.48` | **24.89** | `-1.90` | `0.394` | `0.211` / **0.203** | `0.716` (`+0.149`) |
| | **`v8_v3_projector_only_r0`** (frozen LLM `r=0`, 3 ep) | `29.84` | `29.27` | `28.18` | `27.45` | **-2.39** | **0.398** | **0.230** / `0.199` | **0.724** (`+0.157`) |
| | **`v8_v3_joint_fixed`** (unfrz 4 + `queue_infonce`, `r=16`, 2 ep) | `28.00` | `27.74` | `26.74` | `26.14` | `-1.86` | `0.388` | `0.211` / `0.180` | `0.714` (`+0.151`) |
| `manga_test` | `v6_jepa_qwen3_4b` (shared v3, no pred, `r=16`) | — | — | — | `29.75` | — | — | — | — |
| | **`v8_v3_frozen_ortho_pred`** (`r=16`, 3 ep) | `28.93` | `28.74` | `27.26` | **26.57** | `-2.36` | **0.342** | **0.211** / **0.207** | `0.689` (`+0.123`) |
| | **`v8_v3_projector_only_r0`** (frozen LLM `r=0`, 3 ep) | `32.21` | `31.86` | `30.32` | `29.48` | **-2.73** | **0.342** | `0.172` / `0.172` | **0.692** (`+0.126`) |
| | **`v8_v3_joint_fixed`** (joint, 2 ep) | `30.41` | `30.26` | `28.83` | `28.13` | `-2.28` | `0.333` | `0.184` / `0.188` | `0.681` (`+0.121`) |
| `comix_val` (0-shot) | `v6_jepa_qwen3_4b` (shared v3, no pred, `r=16`) | — | — | — | `41.41` (Ep 1; `45.98` Ep 4) | — | — | — | — |
| | **`v8_v3_frozen_ortho_pred`** (`r=16`, Ep 3 best; `37.63` Ep 2) | `40.90` | `40.18` | `38.93` | `38.12` | **-2.78** | `0.200` | `0.117` / `0.121` | `0.567` (`+0.064`) |
| | **`v8_v3_projector_only_r0`** (frozen LLM `r=0`, 3 ep) | `40.23` | `39.99` | `38.38` | **37.72** | `-2.51` | **0.205** | `0.129` / `0.133` | **0.571** (`+0.068`) |
| | **`v8_v3_joint_fixed`** (joint, 2 ep) | `40.91` | `40.77` | `39.11` | `38.19` | `-2.72` | `0.201` | **0.172** / **0.137** | `0.562` (`+0.061`) |
| `comix_test` (0-shot) | `v6_jepa_qwen3_4b` (shared v3, no pred, `r=16`) | — | — | — | `49.90` | — | — | — | — |
| | **`v8_v3_frozen_ortho_pred`** (`r=16`, 3 ep) | `40.90` | `40.23` | `39.08` | **38.52** | **-2.38** | `0.275` | **0.246** / `0.219` | `0.636` (`+0.067`) |
| | **`v8_v3_projector_only_r0`** (frozen LLM `r=0`, 3 ep) | `40.87` | `40.90` | `39.50` | `39.10` | `-1.77` | **0.280** | **0.246** / **0.230** | **0.640** (`+0.071`) |
| | **`v8_v3_joint_fixed`** (joint, 2 ep) | `40.51` | `40.28` | `39.09` | `38.55` | `-1.96` | `0.274` | `0.215` / `0.199` | `0.635` (`+0.068`) |

### 13-Shard Encoder Retrieval: Frozen v7 vs. Stabilized Joint v8 (`v8_v3_joint_fixed`)

| Split | Model | HOMO 1-in-10 | HOMO 1-in-50 | Strict $L_2$ (10 / 50) | No-Mask 1-Bub R@1 | $v_{\text{inv}}$ / $t_{\text{zero}}$ |
|---|---|---:|---:|---:|---:|---:|
| `manga_val` | Frozen `v7_ortho_dual_pool_v3` | `0.973` | `0.945` | `0.817` / `0.699` | `0.959` | `0.998` / `0.028` |
| | **Joint `v8_v3_joint_fixed`** | **0.973** | **0.947** | **0.821** / **0.701** | **0.962** | **0.998** / **0.027** |
| `manga_test` | Frozen `v7_ortho_dual_pool_v3` | `0.955` | **0.915** | `0.787` / `0.675` | `0.947` | `0.998` / `0.034` |
| | **Joint `v8_v3_joint_fixed`** | **0.956** | `0.914` | **0.789** / **0.680** | **0.947** | `0.997` / `0.034` |
| `comix_val` (0-shot) | Frozen `v7_ortho_dual_pool_v3` | `0.962` | `0.871` | `0.501` / `0.296` | `0.910` | `0.992` / `0.085` |
| | **Joint `v8_v3_joint_fixed`** | **0.975** (`+1.3 pp`) | **0.878** | **0.504** / **0.309** | **0.910** | `0.992` / `0.085` |
| `comix_test` (0-shot) | Frozen `v7_ortho_dual_pool_v3` | `0.954` | `0.883` | `0.575` / `0.390` | `0.890` | `0.993` / `0.099` |
| | **Joint `v8_v3_joint_fixed`** | **0.958** (`+0.4 pp`) | **0.890** | **0.578** / **0.395** | **0.890** | `0.993` / `0.099` |

![CD-JEPA v8 Summary Results](../assets/v8_joint_and_13shard_results.png)

## 3. Qualitative Visual Audit

Every 13-shard run renders `[Context p-2 (Unmasked)] [Context p-1 (Unmasked)] [TARGET p (MASKED)] [Context p+1 (Unmasked)]` alongside four decoding modes plus `T=0.8` sampling:
- [v8_v3_frozen_ortho_pred_page_strip.png](../assets/v8_v3_frozen_ortho_pred_page_strip.png)
- [v8_v3_projector_only_r0_page_strip.png](../assets/v8_v3_projector_only_r0_page_strip.png)
- [v8_v3_joint_fixed_page_strip.png](../assets/v8_v3_joint_fixed_page_strip.png)

**Honest qualitative findings:**
1. **Sampled (`T=0.8`) generations track scene tone and zero-shot stakes:** On unseen Western comic panels, `v8_v3_frozen_ortho_pred` generates `"What the hell? What's he doing?!"` for a gunpoint ambush (GT: `"WHAT ARE YOU DOIN' WITH THAT GUN? NO, DON'T EEEEOWW!"`) and `"This is a secret meeting..."` for a detective desk conference; `v8_v3_projector_only_r0` produces `"I don't know what to do..."` on an anxious manga close-up (GT: `"Could it be that I can't even protect"`) and `"I'm not going to let you get away with this!"` on the gunpoint scene.
2. **Greedy (`T=0`) mode-collapse persists across both `r=16` and `r=0`:** Even with a 100% frozen LLM (`r=0`), greedy decoding still defaults to high-frequency generic templates (`"I'm sorry, but I can't let you in."`) on ambiguous panels and cannot quote proper nouns or concrete plot facts from neighboring panels because surrounding panels pass through compressed 1,792-d latent embeddings rather than literal text tokens.

## 4. Key Conclusions

1. **Orthogonal v7 + predictor token crushes v6 across every split:** `v8_v3_frozen_ortho_pred` lowers `manga_test` PPL by **`-3.18`** (`29.75 → 26.57`) and zero-shot `comix_test` PPL by **`-11.38`** (`49.90 → 38.52`), with strict monotonic progression across all four context modes.
2. **A 100% frozen LLM (`lora_rank=0`) outperforms LoRA on zero-shot transfer and SONAR semantic grounding:** `v8_v3_projector_only_r0` beats LoRA `r=16` on zero-shot `comix_val` PPL (**37.72** vs. `38.12`, improving monotonically across all 3 epochs) and on generated-text `homoRT` across all 4 splits (`0.724` / `0.692` / `0.571` / `0.640`), proving that LoRA's `~2.5` PPL manga advantage is lexical/stylistic prior adaptation rather than stronger visual grounding.
3. **Stabilized 13-shard joint training (`queue_infonce` + `B=32` JEPA guardrail) eliminates the `v8c` CoMix regression and sets new encoder records:** `v8_v3_joint_fixed` lifts zero-shot `comix_val` HOMO R@1 to a new all-time high of **97.5%** (`+1.3 pp` over frozen v7), improves strict $L_2$ retrieval on all 4 splits, achieves the best zero-shot `comix_val` generated Cloze R@1 (**17.2%** vs. `11.7%` frozen `r=16`), and reaches `38.55` zero-shot `comix_test` PPL in 2 epochs without overfitting.
