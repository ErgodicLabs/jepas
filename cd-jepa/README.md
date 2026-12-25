# CD-JEPA (Comic Dialogue JEPA)

A multimodal Joint-Embedding Predictive Architecture (JEPA) for comics that aligns masked panels, dialogue text, and unmasked panels in Meta SONAR's shared 1024-dimensional semantic space, enabling algebraic dialogue recovery, visual dialogue prediction, and instant decoding to plain English with zero decoder training.

The architecture is comic-agnostic: it applies to manga, Western comics, webtoons, and comic strips.

---

## Goal

Learn a vision encoder $E_V$ and latent predictor $P_\phi$ operating in the frozen **SONAR** sentence embedding space ($\mathbb{R}^{1024}$) such that the additive homomorphic identity holds:

$$E_V(I_{\text{masked}}) + E_{\text{SONAR}}(t) = E_V(I_{\text{unmasked}})$$

For any subset $S$ of masked speech bubbles on a panel:

$$E_V(I_{\setminus S}) + \sum_{i \in S} E_{\text{SONAR}}(t_i) = E_V(I_{\text{unmasked}})$$

This structure provides two capabilities in a single space with a built-in pretrained text decoder (`SONAR_200_text_decoder`):
1. **Algebraic dialogue recovery:** Subtracting a masked panel's embedding from the unmasked panel's embedding recovers the hidden dialogue vector, $E_V(I_{\text{unmasked}}) - E_V(I_{\setminus \{i\}}) \approx E_{\text{SONAR}}(t_i)$, which decodes directly to English.
2. **Visual dialogue prediction (JEPA):** Given only the fully masked panel and a target bubble's bounding box $z_i$, the predictor estimates $\hat{e}_i = P_\phi(S_{\text{masked}}, z_i) \approx E_{\text{SONAR}}(t_i)$ purely from visual cues (character expressions, poses, actions, layout, bubble shape, and tail direction), which also decodes directly to English.

---

## Training Protocol (v1)

### 1. Architecture

```text
Unmasked Panel I           Masked Panel I_{\S}            Dialogue Text t_i
       │                           │                             │
       ▼                           ▼                             ▼
 Vision Encoder E_V         Vision Encoder E_V           Text Encoder E_SONAR
 (SigLIP2-384 + proj)       (shared weights)             (SONAR-200, frozen)
       │                       │         │                       │
  e_unmasked               e_masked   S_masked               e_text (t_i)
       │                       │         │                       │
       │                       │         ▼                       │
       │                       │   JEPA Predictor P_φ ◄── z_i    │
       │                       │   (4-layer Cross-Attn)          │
       │                       │         │                       │
       │                       │     ê_text (t_i)                │
       │                       │         │                       │
       ▼                       ▼         ▼                       ▼
   Homomorphic Loss:                   Prediction Loss:   (all in R^1024)
   ||e_masked + Σ e_text - e_unmasked||²   ||ê_text - e_text||²
                                         │
                                         ▼ (frozen pretrained decoder)
                              SONAR_200_text_decoder
                                         │
                                         ▼
                             Human-Readable Dialogue Text
```

* **Frozen Text Encoder & Decoder (SONAR, $\mathbb{R}^{1024}$):**
  * Encoder: `cointegrated/SONAR_200_text_encoder` (Transformers port of Meta's SONAR, 1024-dim unnormalized sentence embeddings). Precomputed once during preprocessing and cached on disk.
  * Decoder: `raxtemur/SONAR_200_text_decoder` (exact matched Transformers port of Meta's SONAR text decoder, `CC-BY-NC-4.0`). Both stay **100% frozen** so the decoder remains aligned with the target space and requires zero decoder training.
  * Embeddings are **not** L2-normalized before addition, because unit vectors do not sum to a unit vector; addition happens directly in SONAR's native unnormalized $\mathbb{R}^{1024}$ space.
* **Trainable Vision Encoder ($E_V$):** `google/siglip2-base-patch16-384` (input `384×384`), chosen because high-resolution `SigLIP2` can read small comic lettering inside $I_{\text{unmasked}}$. A trainable projection head maps its pooled visual output into $\mathbb{R}^{1024}$ (`e_masked`, `e_unmasked`) and projects patch tokens $S_{\text{masked}} \in \mathbb{R}^{N \times 1024}$ for the predictor.
* **Conditioning Token ($z_i$):** A 2-layer multi-layer perceptron (MLP) mapping target bubble $i$'s normalized panel-relative bounding box `[x1, y1, x2, y2]` into a query token $z_i \in \mathbb{R}^{1024}$.
* **Trainable JEPA Predictor ($P_\phi$):** A 4-layer Transformer where query token $z_i$ attends over masked visual patch tokens $S_{\text{masked}}$ to output $\hat{e}_i \in \mathbb{R}^{1024}$.

### 2. Data and Splits

* **In-Domain Training and Eval Dataset:** [`masterofaudio2077/manga-magi-pages`](https://huggingface.co/datasets/masterofaudio2077/manga-magi-pages) (pinned commit `7484037842ac78638d447b6878021312fe953657`) — English manga pages with pre-extracted panel boxes, speech-bubble text boxes, dialogue confidence scores, and optical character recognition (OCR) text (`ocr_text`).
  * `manga_train`: Shards `train-00000.parquet` through `train-00002.parquet` (~3,000 pages).
  * `manga_val` / `manga_test`: Held-out shard `train-00003.parquet` (~1,000 pages), sorted by `page_id` and split contiguously 50/50 so contiguous scrape batches stay together.
* **Cross-Domain Held-Out Entire Comic Books:** [`emanuelevivoli/comix-v0_1-pages-tiny`](https://huggingface.co/datasets/emanuelevivoli/comix-v0_1-pages-tiny) (`CC0-1.0` Public Domain Western comics).
  * `comix_val`: 2 complete validation books (`pages-validation-00068.tar`, `pages-validation-00095.tar`, 88 pages).
  * `comix_test`: 3 complete test books (`pages-test-00059.tar`, `pages-test-00081.tar`, `pages-test-00094.tar`, 148 pages).
  * Dialogue text for these 5 held-out books is extracted once via `Qwen/Qwen2.5-VL-3B-Instruct`.
* **Filtering:**
  * Keep panels at least `64×64` pixels and text boxes at least `16×16` pixels.
  * Keep manga text boxes with `dialog_confidences >= 0.5` and non-empty `ocr_text` (at least 4 characters) assigned to an enclosing panel (`text_panel`).
  * Keep CoMix story pages (`page_class == "story"`) with Magi detection score `>= 0.45`, containment `>= 0.5` inside an enclosing panel, and OCR text of at least 4 characters.

### Reproducing Data Preparation

From the repository root (the `uv` workspace root):

```sh
uv sync

hf download masterofaudio2077/manga-magi-pages \
  data/train-00000.parquet data/train-00001.parquet data/train-00002.parquet data/train-00003.parquet \
  --repo-type dataset --revision 7484037842ac78638d447b6878021312fe953657 --local-dir cd-jepa/data/raw/manga

hf download emanuelevivoli/comix-v0_1-pages-tiny \
  pages-validation-00068.tar pages-validation-00095.tar \
  pages-test-00059.tar pages-test-00081.tar pages-test-00094.tar \
  --repo-type dataset --local-dir cd-jepa/data/raw/comix

uv run cdjepa data prepare
uv run cdjepa data ocr
uv run cdjepa data encode
uv run cdjepa eval build
```

See [Data Preparation, Baselines, and SONAR Round-Trip Verification](./docs/data-prep-and-roundtrip.md) for the prepared split counts (17,719 panels, 36,357 dialogue bubbles), centroid baseline scores, masking spot-check grid, and ground-truth SONAR round-trip decodes.

### Reproducing Training and Evaluation

From the repository root:

```sh
uv run cdjepa train --run-name v1_baseline --epochs 1 --warmup-epochs 1 --batch-size 32
uv run cdjepa train --run-name v1_baseline_joint --init-from cd-jepa/runs/v1_baseline/best.pt --epochs 2 --warmup-epochs 0 --batch-size 32
uv run cdjepa eval run --checkpoint cd-jepa/runs/v1_baseline_joint/best.pt
```

See [CD-JEPA v1 Baseline Results](./docs/v1-baseline-results.md), [CD-JEPA Anti-Averaging Regularization Ablation Study](./docs/v1-anti-averaging-ablation.md), [CD-JEPA v2 Extended InfoNCE Results](./docs/v2-extended-results.md), [CD-JEPA v3 Scaled Results](./docs/v3-scaled-results.md) (`95.3%` manga / `97.0%` zero-shot CoMix homomorphic 1-in-10 R@1), [CD-JEPA v4 Page-Context Results](./docs/v4-page-context-results.md) (`58.1%` manga / `32.5%` zero-shot CoMix 1-in-10 R@1), [CD-JEPA v5 Flow-Matching Results](./docs/v5-flow-matching-results.md) (15x GPU patch-cache speedup, `norm_r = 0.995`, `33.4%` strict $L_2$ Cloze at `cfg = 6.0`), [CD-JEPA v6 VL-JEPA LLM Readout Results](./docs/v6-llm-decoder-results.md) (`Qwen/Qwen3-4B-Instruct-2507` LoRA readout over frozen homomorphic `E_V`, monotonic 4-mode PPL `26.65 -> 25.10` manga / `43.22 -> 41.41` zero-shot CoMix, `+0.029` zero-shot homomorphic round-trip lift), and [CD-JEPA v7 Orthogonal Direct-Sum Results](./docs/v7-orthogonal-direct-sum-results.md) ($\mathbb{R}^{768} \oplus \mathbb{R}^{1024}$ pretrained dual-pool factorization scaled to 13 shards: `95.5%` manga / `95.4%` zero-shot CoMix HOMO R@1, `94.7%` manga / `89.0%` zero-shot CoMix mask-free 1-bubble readout, `0.998` visual invariance, and 13-shard factorized page-context reaching **66.6%** `manga_test` / **38.2%** zero-shot `comix_test` 1-in-10 R@1), and [CD-JEPA v8 Predictor-Conditioned and Joint Orthogonal-LLM Results](./docs/v8-joint-and-13shard-results.md) (injecting the `PageContextPredictor` SONAR guess token + `Qwen/Qwen3-4B-Instruct-2507` reaches **24.89** `manga_val` / **26.57** `manga_test` / **38.52** zero-shot `comix_test` PPL, a 100% frozen `lora_rank=0` LLM hits **37.72** zero-shot `comix_val` PPL, and stabilized 13-shard joint training with `queue_infonce` lifts zero-shot `comix_val` HOMO R@1 to **97.5%**).

Standalone LaTeX technical papers for every version (v1 through v8) live in [`cd-jepa/papers/`](./papers/) and compile cleanly via `make`.

### 3. Input Masking (On the Fly)

* Crop each panel from its page image and resize to `384×384`.
* Mask selected speech bubbles by filling their bounding boxes with solid white, expanded by **8% padding** on each side to eliminate edge-letter leakage.
* **Two masking views per panel during training:**
  1. **Single-bubble mask ($S = \{i\}$):** White-out only bubble $i$ to train exact single-bubble homomorphic alignment $E_V(I_{\setminus \{i\}}) + E_{\text{SONAR}}(t_i) = E_V(I_{\text{unmasked}})$.
  2. **All-bubble mask ($S = \{1, \dots, k\}$):** White-out all bubbles on the panel to train multi-bubble additive composability $E_V(I_{\text{all masked}}) + \sum_{i=1}^k E_{\text{SONAR}}(t_i) = E_V(I_{\text{unmasked}})$ and ensure $P_\phi(S_{\text{all masked}}, z_i)$ predicts purely from visual context without reading sibling bubbles.

### 4. Training Objective and Collapse Prevention

Even though $E_{\text{SONAR}}(t)$ is frozen, $E_V$ appears on both sides of the homomorphic equation. Without constraints on $E_V(I_{\text{masked}})$, $E_V$ can collapse into a trivial pure-OCR shortcut where $E_V(I_{\text{masked}}) \equiv c$ (a constant vector for every artwork) and $E_V(I_{\text{unmasked}}) = c + \sum_{i \in S} E_{\text{SONAR}}(t_i)$, achieving zero homomorphic loss while discarding all artwork.

Training jointly optimizes four terms in $\mathbb{R}^{1024}$:

1. **Homomorphic Identity Loss:**
   $$\mathcal{L}_{\text{homo}} = \Big\| E_V(I_{\setminus S}) + \sum_{i \in S} E_{\text{SONAR}}(t_i) - E_V(I_{\text{unmasked}}) \Big\|_2^2$$
2. **SIGReg on Masked Panel Embeddings (prevents collapse):**
   Applies Sketched Isotropic Gaussian Regularization to scale-matched $E_V(I_{\text{all masked}}) / \sigma_{\text{SONAR}}$ ($\sigma_{\text{SONAR}} \approx 0.00589$) across random 1D projections so masked panel embeddings maintain full-rank spread at SONAR's native vector norm (~0.215) rather than collapsing to a constant $c$.
3. **Relational Visual Anchor to Frozen `SigLIP2` (preserves visual semantics):**
   Matches the pairwise cosine similarity matrix of $E_V(I_{\text{all masked}})$ across each batch to the pairwise cosine similarity matrix of frozen initial `SigLIP2` pooled features $f_{\text{ref}}(I_{\text{all masked}})$:
   $$\mathcal{L}_{\text{vis}} = \big\| \text{CosSim}\big(E_V(I_{\text{all masked}})\big) - \text{CosSim}\big(f_{\text{ref}}(I_{\text{all masked}})\big) \big\|_F^2$$
   Visually similar masked panels remain close in $\mathbb{R}^{1024}$ while dissimilar panels stay separated.
4. **JEPA Visual Dialogue Prediction Loss:**
   $$\mathcal{L}_{\text{pred}} = \big\| P_\phi(S_{\text{all masked}}, z_i) - E_{\text{SONAR}}(t_i) \big\|_2^2$$
   With a planned ablation comparing pure MSE vs. adding SIGReg or in-batch InfoNCE on $\hat{e}_i$ to counter mean-dialogue averaging.

Combined loss:
$$\mathcal{L} = \mathcal{L}_{\text{homo}} + \lambda_{\text{sig}}\,\text{SIGReg}\big(E_V(I_{\text{all masked}})\big) + \lambda_{\text{vis}}\,\mathcal{L}_{\text{vis}} + \lambda_{\text{pred}}\,\mathcal{L}_{\text{pred}}$$

### 5. Optimization Schedule

* **Precision:** `bfloat16` mixed precision on a single CUDA GPU.
* **Two-stage schedule:**
  * **Epochs 1–2 (warmup):** Freeze the `SigLIP2-384` vision backbone; train only the projection head, box encoder, and predictor (`lr = 3e-4`, AdamW, cosine decay).
  * **Epochs 3–15 (joint fine-tuning):** Unfreeze the vision backbone at a lower learning rate (`lr = 1e-5`) alongside the head and predictor (`lr = 3e-4`).
* **Checkpointing:** Save best validation checkpoint locally (excluded from git via `.gitignore`).

### 6. Evaluation Protocol (Quantitative + Human-Readable)

1. **Homomorphic Identity Check (Held-Out Test Panels):**
   * Compute $\Delta_i = E_V(I_{\text{unmasked}}) - E_V(I_{\setminus \{i\}})$ (and the multi-bubble difference $E_V(I_{\text{unmasked}}) - E_V(I_{\text{all masked}})$ vs. $\sum_i E_{\text{SONAR}}(t_i)$).
   * Measure cosine similarity $\cos(\Delta_i, E_{\text{SONAR}}(t_i))$, relative L2 error, and **Dialogue Retrieval Recall@1 / Recall@5** (1-in-10 and 1-in-50 distractors).
   * Decode $\Delta_i$ directly into English using `SONAR_200_text_decoder`.
2. **Pure Visual Dialogue Prediction Check (No Unmasked Panel Seen):**
   * Evaluate $\hat{e}_i = P_\phi(S_{\text{all masked}}, z_i)$ on **1-in-10** and **1-in-50 Dialogue Cloze** (Recall@1, Recall@5, MRR) against **Random** (10% / 2%) and **Mean-Embedding Centroid** baselines.
   * Render held-out masked panels showing:
     * Ground-truth hidden dialogue (`ocr_text`),
     * **Top-3 nearest-neighbor lines** retrieved from the test bank by $\hat{e}_i$,
     * **SONAR-decoded text** from $\Delta_i$ (homomorphic subtraction), and
     * **SONAR-decoded text** from $\hat{e}_i$ (pure visual JEPA prediction).
3. **Collapse & Decoder Sanity Checks:**
   * Log effective rank and per-dimension standard deviation of $E_V(I_{\text{all masked}})$, plus visual nearest-neighbor retrieval on masked panels, to verify no collapse to OCR-only mode.
   * Run `SONAR_200_text_decoder` directly on ground-truth embeddings $E_{\text{SONAR}}(t_i)$ to establish the SONAR round-trip baseline on comic dialogue.

---

## Experiment Tracking

`train`, `train-page`, `train-flow`, and `train-llm` mirror their `step_losses.jsonl` and `metrics.jsonl` records to a [Runtrack](https://github.com/hmmrlabs/runtrack) server when `RUNTRACK_URL` is set, for example `RUNTRACK_URL=http://127.0.0.1:8765 uv run cdjepa train-flow ...`. Each run goes to project `cd-jepa`, named after its output directory, with the training config. Step records use the global step and a `step/` prefix; epoch records use the epoch number, with nested names joined by `/`. NaN, infinite, and non-numeric values stay in the JSONL files only. With `RUNTRACK_URL` unset nothing changes; with it set, an unreachable server stops the run.

## v8: Joint Encoder and LLM Training (in progress)

`train-joint` lets the dialogue loss update the last blocks of the v7 encoder and adds the page-context predictor's guess to the Qwen3-4B prefix. It has not been run on real data yet; the four planned runs and their commands are in [v8 joint training](./docs/v8-joint-training.md).

## Roadmap Beyond v6

* **Frozen-LLM / Low-Rank Ablation & v4-Guided Conditioning:** Compare projector-only (`lora_rank = 0`) vs. LoRA decoding to remove manga character priors on zero-shot Western comics, and feed v4's `PageContextPredictor` SONAR prediction as an explicit conditioning token into `JepaPrefixProjector`.
* **Cross-style training:** Mix public-domain Western comics (`emanuelevivoli/comix-v0_1-pages`) into training to eliminate manga-specific priors on Western panels.
* **Multilingual comics:** Exploit SONAR's 202-language space to test Japanese manga panels decoded directly into English.
