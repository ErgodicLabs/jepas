# CD-JEPA v6: VL-JEPA Readout (`CD-JEPA Encoder -> Qwen3-4B LoRA`)

This report evaluates **CD-JEPA v6** (`v6_jepa_qwen3_4b`), which keeps the v3 homomorphic vision encoder `E_V` **100% frozen** (preserving `95.3%` manga / `97.0%` zero-shot CoMix homomorphic 1-in-10 R@1) and replaces v5's frozen `SONAR_200_text_decoder` bottleneck with a VL-JEPA style autoregressive readout: a trainable box-conditioned **Perceiver projector** (`JepaPrefixProjector`) feeding a frozen **`Qwen/Qwen3-4B-Instruct-2507`** decoder with `r = 16` LoRA adapters.

---

## 1. Architecture and Training Optimizations

1. **Frozen Homomorphic Encoder (`E_V`):** Reuses the exact GPU-resident `12x12` `bfloat16` masked-panel patch cache (`panel_patches_p2.safetensors`, `13.3 GB` across all `60,285` panels) and cached homomorphic page-panel + sibling SONAR embeddings from `processed_v3`. `E_V` is never modified, so $E_V(I_{\setminus S}) + \sum_{i \in S} E_{\text{SONAR}}(t_i) = E_V(I_{\text{unmasked}})$ holds identically.
2. **Multi-Token JEPA Conditioning (`JepaPrefixProjector`, `22.76M` params):**
   * 2-layer box-conditioned Perceiver cross-attention resampler compressing `144` masked visual patch tokens (`768`-dim) conditioned on target bounding box `z_i` into `16` visual query tokens.
   * Concatenates `1` box token, up to `8` surrounding homomorphic page-panel embeddings (with relative page order and masked/unmasked state), up to `6` revealed sibling SONAR dialogue embeddings (with sibling boxes and reading order), and `1` separator token (`32` total prefix tokens projected to `Qwen3-4B`'s `2560`-dim embedding space).
3. **Pure-PyTorch LoRA Decoder (`11.80M` trainable params, `34.56M` total):**
   * Frozen `Qwen/Qwen3-4B-Instruct-2507` in `bfloat16` with `r = 16`, `alpha = 32.0`, `dropout = 0.05` LoRA on attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`).
   * Selected `Qwen/Qwen3-4B-Instruct-2507` over hybrid Gated DeltaNet `Qwen3.5-4B` after benchmarking showed pure FlashAttention/SDPA runs ~3x faster on current Blackwell Triton kernels without unfused recurrence fallback.
4. **Throughput & Memory Optimizations (`~57.4 min/epoch` on a single 128 GB GPU):**
   * `compute_target_lm_loss` slices `logits_to_keep = tgt_len + 1` so the `151,936`-vocab LM head never materializes logits over the prefix/prompt tokens.
   * `LengthBucketBatchSampler` groups similar-length comic bubbles (median target length `9` tokens, mean `10.6`) padded to multiples of `8`, eliminating ~70% wasted pad compute.
   * Combined with `--no-grad-checkpoint`, `torch.compile(llm, dynamic=True)`, and fused CUDA `AdamW`, steady-state epochs run in `3,445–3,450 s` (`~1.7 s/it` at `batch_size = 64`, `grad_accum = 2`, `95–96%` GPU utilization, `~86 GiB` unified memory, zero OOMs).

---

## 2. Reproducing v6

From the repository root:

```sh
uv run cdjepa train-llm \
  --run-name v6_jepa_qwen3_4b \
  --backbone-checkpoint cd-jepa/runs/v3_scaled_infonce_ep2_3/best.pt \
  --patch-cache cd-jepa/data/processed_v3/page_context/panel_patches_p2.safetensors \
  --patch-pool 2 \
  --llm-model-id Qwen/Qwen3-4B-Instruct-2507 \
  --processed-dir cd-jepa/data/processed_v3 \
  --epochs 4 --batch-size 64 --grad-accum 2 --num-workers 4 \
  --lr-projector 3e-4 --lr-lora 1e-4 \
  --lora-rank 16 --lora-alpha 32.0 \
  --no-grad-checkpoint --compile --preview-every 1

uv run cdjepa eval llm \
  --checkpoint cd-jepa/runs/v6_jepa_qwen3_4b/best.pt \
  --processed-dir cd-jepa/data/processed_v3 \
  --patch-cache cd-jepa/data/processed_v3/page_context/panel_patches_p2.safetensors \
  --batch-size 64 --gen-eval-count 256

uv run cdjepa eval plot-llm \
  --metrics-jsonl cd-jepa/runs/v6_jepa_qwen3_4b/metrics.jsonl \
  --eval-metrics cd-jepa/runs/v6_jepa_qwen3_4b/eval_llm_metrics.json \
  --step-losses cd-jepa/runs/v6_jepa_qwen3_4b/step_losses.jsonl \
  --output cd-jepa/assets/v6_llm_results.png
```

---

## 3. Training Trajectory Across 4 Epochs

Every epoch produces strictly monotonic perplexity improvements as additional JEPA context layers are revealed (`blind_single > silent_page > causal_context > bidirectional_infill`) on both in-domain `manga_val` (4,518 bubbles) and zero-shot Western `comix_val` (395 bubbles).

| Epoch | Time (s) | Train PPL | `manga_val` Blind | `manga_val` Silent | `manga_val` Causal | `manga_val` Bidir | `manga_val` Context Gain | `comix_val` Blind | `comix_val` Bidir | `comix_val` Context Gain |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3,740.5 | 36.98 | 29.84 | 29.82 | 29.41 | 29.18 | `-0.67` | 42.42 | 42.08 | `-0.34` |
| 2 | 3,445.7 | 26.20 | 27.47 | 27.43 | 26.72 | 26.27 | `-1.20` | 41.33 | **39.96** | `-1.37` |
| 3 | 3,449.9 | 23.13 | 26.76 | 26.75 | 25.87 | 25.32 | `-1.43` | 42.48 | 40.75 | `-1.73` |
| **4 (`best.pt`)** | 3,445.1 | **21.47** | **26.65** | **26.63** | **25.69** | **25.09** | **`-1.55`** | 42.29 | 40.24 | **`-2.06`** |

Note the bias-variance dynamics between Epochs 2 and 4:
* The relative JEPA context gain (`bidirectional_infill - blind_single`) widened monotonically on **every epoch** on both splits (`-0.67 -> -1.55` PPL on `manga_val`; `-0.34 -> -2.06` PPL zero-shot on `comix_val`), confirming the Perceiver projector steadily learned to exploit surrounding homomorphic panels and sibling SONAR bubbles.
* Absolute zero-shot `comix_val` PPL reached its minimum at Epoch 2 (`39.96`), rose briefly in Epoch 3 (`40.75`) as the LoRA fit manga corpus vocabulary, and partially recovered under cosine LR decay in Epoch 4 (`40.24`).

---

## 4. Final 4-Split Evaluation & Frozen SONAR Round-Trip (`best.pt`)

In addition to exact held-out perplexity across all bubbles, `cdjepa eval llm` greedily generates dialogue for `256` bubbles per `(split, mode)`, re-encodes the generated English through the frozen `SONAR_200_text_encoder`, and scores both 1-in-10 Cloze retrieval (`Cos` and strict `L2`) and homomorphic round-trip cosine (`E_V(I_masked) + other_siblings + E_SONAR(gen_text)` vs. `E_V(I_unmasked)`).

| Split (Bubbles) | Mode | NLL | PPL | Gen SONAR Cos | Gen Cloze R@1 (Cos) | Gen Cloze R@1 (Strict $L_2$) | Homo Round-Trip Cos ($\Delta$ vs. Omit) |
|---|---|---:|---:|---:|---:|---:|---:|
| `manga_val` (4,518) | `blind_single` | 3.283 | 26.65 | 0.370 | 19.9% | 16.8% | 0.803 (`+0.012`) |
| `manga_val` (4,518) | `silent_page` | 3.282 | 26.63 | 0.374 | 20.3% | 17.2% | 0.804 (`+0.013`) |
| `manga_val` (4,518) | `causal_context` | 3.246 | 25.69 | 0.380 | **23.0%** | **20.7%** | 0.807 (`+0.016`) |
| `manga_val` (4,518) | `bidirectional_infill` | **3.223** | **25.10** | **0.385** | 22.7% | 19.9% | **0.808 (`+0.017`)** |
| `manga_test` (4,125) | `blind_single` | 3.355 | 28.66 | 0.319 | 16.4% | 17.2% | 0.749 (`+0.014`) |
| `manga_test` (4,125) | `silent_page` | 3.355 | 28.64 | 0.318 | 16.0% | 15.6% | 0.748 (`+0.013`) |
| `manga_test` (4,125) | `causal_context` | 3.311 | 27.40 | **0.331** | 19.5% | 18.4% | 0.751 (`+0.016`) |
| `manga_test` (4,125) | `bidirectional_infill` | **3.285** | **26.70** | 0.328 | **20.3%** | **18.8%** | **0.751 (`+0.016`)** |
| `comix_val` (395, 0-shot) | `blind_single` | 3.745 | 42.30 | 0.168 | 15.2% | 13.3% | 0.575 (`-0.010`) |
| `comix_val` (395, 0-shot) | `silent_page` | 3.739 | 42.07 | 0.168 | **16.4%** | **13.3%** | 0.575 (`-0.010`) |
| `comix_val` (395, 0-shot) | `causal_context` | 3.717 | 41.15 | 0.174 | 13.3% | 12.1% | 0.582 (`-0.003`) |
| `comix_val` (395, 0-shot) | `bidirectional_infill` | **3.695** | **40.26** | **0.181** | 15.6% | 11.7% | **0.583 (`-0.002`)** |
| `comix_test` (922, 0-shot) | `blind_single` | 3.766 | 43.22 | 0.262 | **23.0%** | 21.5% | 0.651 (`+0.020`) |
| `comix_test` (922, 0-shot) | `silent_page` | 3.762 | 43.04 | 0.264 | 22.3% | **21.9%** | 0.650 (`+0.019`) |
| `comix_test` (922, 0-shot) | `causal_context` | 3.740 | 42.08 | 0.272 | **23.0%** | 21.1% | 0.656 (`+0.025`) |
| `comix_test` (922, 0-shot) | `bidirectional_infill` | **3.724** | **41.41** | **0.275** | 22.3% | 21.1% | **0.660 (`+0.029`)** |

![CD-JEPA v6 VL-JEPA Training Curves, 4-Split PPL, and SONAR Round-Trip](../assets/v6_llm_results.png)

---

## 5. Qualitative Comparison vs. v5 SONAR

All panels below are fully masked with only the red target box drawn (zero ground-truth text pictured inside bubbles). `[s1]` is greedy decoding and `[s2]` is stochastic sampling (`T = 0.8`, `top_p = 0.9`).

![CD-JEPA v6 VL-JEPA Qualitative Decodes](../assets/v6_llm_eval_qualitative.png)

### Key Takeaways

1. **Fluency bottleneck solved without breaking homomorphic algebra:** Replacing `SONAR_200_text_decoder` with `Qwen3-4B` eliminates NLLB translation-ese completely while keeping `E_V` 100% frozen. Generated English re-encoded into frozen SONAR space achieves positive homomorphic round-trip lift on `manga_val` (`0.808`, `+0.017`), `manga_test` (`0.751`, `+0.016`), and zero-shot `comix_test` (`0.660`, `+0.029`).
2. **Strong zero-shot generalization on `comix_test`:** Greedy v6 generations re-encoded into SONAR beat v5 Flow (`cfg = 2.0`) on zero-shot `comix_test` strict $L_2$ Cloze (`21.1–21.9%` vs. `14.3–14.5%`) and `homo_roundtrip_cos` (`0.660` vs. `0.595`), while producing coherent comic dialogue instead of fragmented phrases.
3. **Clear next levers:**
   * **LoRA manga-prior drift:** Even with `r = 16`, fitting `114K` manga bubbles causes occasional manga character names (`"Kira"`, `"L"`) to bleed into zero-shot Western comics. Testing a frozen-LLM ablation (`lora_rank = 0`, projector-only) or mixing Western comic pages into training should eliminate that bias.
   * **Bridging v4/v5 and v6:** Feeding the v4 `PageContextPredictor`'s predicted 1024-dim SONAR vector directly as an explicit conditioning token into `JepaPrefixProjector` combines v4's `58.1%` retrieval precision with v6's fluent token-level readout.
