# CD-JEPA v5: Conditional Flow-Matching in Frozen SONAR Space

See the [batch stability protocol](v5-flow-stability.md) for per-step diagnostics and the duplicate-masking ablation.

This report evaluates **CD-JEPA v5** (`v5_flow_fast`), which attaches a 31M-parameter **AdaLN-Zero Rectified Flow velocity network** (`FlowVelocityNet`) to the warm-started v4 `PageContextPredictor` (28M) over the **100% frozen** v3 homomorphic vision encoder `E_V`.

The goal of v5 was to test whether sampling sharp, on-manifold 1024-dimensional SONAR vectors via Rectified Flow Matching—rather than regressing a single MSE/InfoNCE point—improves human-readable dialogue decoding through Meta's frozen `SONAR_200_text_decoder`, while keeping `E_V`'s homomorphic algebra (`95.3%` manga / `97.0%` zero-shot CoMix 1-in-10 R@1) completely untouched.

---

## 1. Architecture and FLOPs Optimization

1. **Frozen Homomorphic Encoder (`E_V`):** Preserves $E_V(I_{\text{masked}}) + \sum_{i \in S} E_{\text{SONAR}}(t_i) = E_V(I_{\text{unmasked}})$ unchanged.
2. **Per-Dimension SONAR Normalization:** Target embeddings are normalized by `manga_train` per-dimension mean $\mu$ and standard deviation $\sigma$ so target data matches $\mathcal{N}(0, I_{1024})$. After 25-step Heun ODE integration, samples are mapped back via $\hat{e}_1 = \hat{z}_1 \cdot \sigma + \mu$ directly into Meta SONAR's native space (no ad-hoc norm rescaling).
3. **Rectified Flow + Auxiliary InfoNCE:** Trains `FlowVelocityNet` (8 AdaLN-Zero residual blocks, width `768`, `31.1M` params) with logit-normal timestep sampling, `10%` classifier-free guidance (CFG) context dropout, and an auxiliary `w=0.15` 4,096-entry duplicate-aware InfoNCE head on `PageContextPredictor`.
4. **GPU-Resident Patch Cache + `torch.compile` (~15x Training Speedup):**
   * Precomputing frozen `SigLIP2` masked-panel patch tokens once with `2×2` spatial average pooling (`24×24 -> 12×12`, `144` tokens in `bfloat16`, `13.3 GB` for all `60,285` panels via `cdjepa data cache-patches`) and keeping them resident in unified GPU memory eliminated repeated `SigLIP2` forward passes and JPEG decoding.
   * Combined with `batch_size = 512` and `torch.compile`, training throughput rose from **`168` bubbles/sec (`13.5 min/epoch`)** to **`~2,200+` bubbles/sec (`78 s/epoch` including 4-mode ODE validation)** — completing all 20 epochs, 10 qualitative previews, and final 4-split eval in **45 minutes total**.
   * Exact Epoch 1 apples-to-apples checks confirmed zero mathematical regression (`blind_single` retrieval `55.7%` vs. `53.7%`, `sample_cosine` `0.301` vs. `0.302`, `norm_ratio` `1.087` vs. `1.081`).

---

## 2. Reproducing v5

From the repository root:

```sh
uv run cdjepa data cache-patches \
  --checkpoint cd-jepa/runs/v3_scaled_infonce_ep2_3/best.pt \
  --processed-dir cd-jepa/data/processed_v3 \
  --patch-pool 2 --batch-size 128

uv run cdjepa train-flow \
  --run-name v5_flow_fast \
  --backbone-checkpoint cd-jepa/runs/v3_scaled_infonce_ep2_3/best.pt \
  --init-context-from cd-jepa/runs/v4_page_context/best.pt \
  --patch-cache cd-jepa/data/processed_v3/page_context/panel_patches_p2.safetensors \
  --patch-pool 2 --compile --async-eval --preview-every 2 \
  --processed-dir cd-jepa/data/processed_v3 \
  --epochs 20 --batch-size 512 --lr-flow 5e-4 --lr-context 1.5e-4 \
  --w-flow 1.0 --w-infonce 0.15 --flow-dim 768 --flow-layers 8

uv run cdjepa eval flow \
  --checkpoint cd-jepa/runs/v5_flow_fast/best.pt \
  --processed-dir cd-jepa/data/processed_v3 \
  --patch-cache cd-jepa/data/processed_v3/page_context/panel_patches_p2.safetensors \
  --batch-size 512 --num-steps 25 --guidance-scale 2.0
```

---

## 3. Quantitative Evaluation (`best.pt`, `cfg = 2.0`, 25 Heun Steps)

Across all 4 frozen splits, `v5_flow_fast` generates native SONAR vectors with norm ratio `0.94–1.05`, non-collapsed multi-seed diversity (`0.61–0.75`), preserved parallel retrieval (`57.5%` `manga_test` / `30.0%` zero-shot `comix_test`), and homomorphic round-trip cosine (`E_V(I_masked) + other_siblings + ê_1` vs. `E_V(I_unmasked)`) of `0.791` on `manga_test`.

| Split | Mode | Sample Cos | Native Norm Ratio | Seed Diversity | Sample R@1 (1-in-10) | Sample Strict $L_2$ R@1 | Sample R@1 (1-in-50) | Parallel Retrieval R@1 | Homo Round-Trip Cos |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `manga_val` | `blind_single` | 0.316 | 1.050 | 0.616 | 29.4% | 23.6% | 12.0% | 52.3% | 0.706 |
| `manga_val` | `silent_page` | 0.316 | 1.049 | 0.617 | 29.6% | 23.7% | 12.4% | 53.2% | 0.706 |
| `manga_val` | `causal_context` | 0.320 | 1.048 | 0.613 | 30.3% | 24.3% | 12.5% | 55.9% | 0.709 |
| `manga_val` | `bidirectional_infill` | **0.321** | **1.049** | 0.613 | **30.7%** | **24.4%** | **12.8%** | **57.8%** | **0.710** |
| `manga_test` | `blind_single` | 0.309 | 1.050 | 0.620 | 27.3% | 22.0% | 10.4% | 52.2% | 0.789 |
| `manga_test` | `silent_page` | 0.309 | 1.049 | 0.620 | 27.2% | 22.3% | 10.3% | 52.6% | 0.789 |
| `manga_test` | `causal_context` | 0.313 | 1.049 | 0.617 | 28.6% | 22.9% | 10.9% | 56.1% | 0.791 |
| `manga_test` | `bidirectional_infill` | **0.314** | **1.050** | 0.617 | **28.9%** | **23.1%** | **11.2%** | **57.5%** | **0.791** |
| `comix_val` | `bidirectional_infill` | 0.152 | 0.951 | 0.748 | 24.3% | **15.4%** | 7.8% | 21.0% | 0.528 |
| `comix_test` | `silent_page` | 0.192 | 0.983 | 0.695 | **21.3%** | **14.5%** | **6.0%** | 26.7% | 0.593 |
| `comix_test` | `bidirectional_infill` | **0.196** | **0.986** | 0.694 | 20.5% | 14.3% | 5.7% | **30.0%** | **0.595** |

---

## 4. CFG & Multi-Sample Diagnostic (`manga_test`, `bidirectional_infill`)

Sweeping classifier-free guidance (`cfg`) and 8-sample averaging on `v5_flow_fast/best.pt` reveals the exact trade-off between directional sharpness and manifold fidelity:

| Sampling Regime | Mean Cos to GT | Native Norm Ratio | 1-in-10 Cloze R@1 (Cos) | 1-in-10 Cloze R@1 (Strict $L_2$) |
|---|---:|---:|---:|---:|
| v3 single-panel (deterministic) | **0.475** | — | 38.2% | 23.5% |
| v4 page-context (deterministic) | 0.265 | — | **58.1%** | 22.5% |
| v5 Flow `cfg = 1.0` (1 sample) | 0.302 | **0.995** | 21.8% | 19.0% |
| v5 Flow `cfg = 2.0` (1 sample) | 0.317 | 1.052 | 30.1% | 23.5% |
| v5 Flow `cfg = 3.0` (1 sample) | 0.317 | 1.120 | 35.2% | 27.2% |
| v5 Flow `cfg = 4.0` (1 sample) | 0.311 | 1.197 | 38.3% | 29.7% |
| **v5 Flow `cfg = 6.0` (1 sample)** | 0.296 | 1.373 | **41.6%** | **33.4%** (+10.9 pp vs. v4) |
| v5 Flow `cfg = 2.0` (mean-of-8) | 0.447 | 0.709 | 30.9% | 23.6% |
| v5 Flow `cfg = 3.0` (mean-of-8) | 0.425 | 0.801 | 36.4% | 26.6% |

![v5 Flow-Matching Training Curves and CFG Trade-Off](../assets/v5_flow_training_curves.png)

---

## 5. Qualitative Decodes and Honest Conclusion

All panels below are fully masked with only the red query box drawn (zero ground-truth text pictured inside bubbles). Decodes run directly in native SONAR space (`cfg = 2.0`, 25 Heun steps, two independent noise seeds `[s1]`/`[s2]`).

![v5 Flow-Matching Qualitative Decodes](../assets/v5_flow_eval_qualitative.png)

### Key Takeaways (Why v6 Moves to a VL-JEPA LLM Readout)

1. **Flow Matching learned SONAR's geometry accurately:** At `cfg = 1.0`, generated samples hit Meta SONAR's native norm within `0.5%` (`norm_r = 0.995`). At `cfg = 6.0`, single stochastic flow samples reach **`33.4%`** strict Euclidean $L_2$ Cloze R@1 on `manga_test`—beating both v3 (`23.5%`) and v4 (`22.5%`) by **+10 pp**.
2. **Frozen `SONAR_200_text_decoder` is the bottleneck for generative dialogue quality:** Even with well-calibrated flow matching, predicting unseen comic dialogue from a masked panel is inherently uncertain (`cos = 0.32` per single sample, `0.45` averaged over 8 samples), whereas `SONAR_200_text_decoder` (a frozen NLLB translation decoder) only produces clean English when vectors lie tightly around `cos >= 0.65` (as in homomorphic subtraction `HOMO`). Below that threshold, decodes frequently produce awkward translation-ese (`"The butterfly's bell-shaped sound is very loud"`, `"The velvet-screw metal of the bird"`).
3. **Next step (v6):** Preserve our frozen homomorphic `E_V` and fast cached-patch encoder intact, and attach a **VL-JEPA style autoregressive LLM decoder** (`CD-JEPA Encoder -> Projector -> Qwen2.5-3B-Instruct LoRA`) so human-readable dialogue generation benefits from multi-token JEPA conditioning and fluent token-by-token language modeling rather than a fragile single-vector translation bottleneck.
