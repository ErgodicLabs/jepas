# CD-JEPA (Comic Dialogue JEPA)

A multimodal Joint-Embedding Predictive Architecture (JEPA) that predicts the meaning of hidden comic dialogue directly from visual panel context and speech-bubble location, without generating pixels or text tokens.

The architecture is comic-agnostic: it applies to manga, Western comics, webtoons, and comic strips.

---

## Goal

Test whether a vision encoder and lightweight latent predictor can infer the semantic meaning of a masked speech bubble purely from visual cues—character expressions, poses, actions, scene layout, bubble shape, and tail direction—well above random chance and mean-embedding baselines.

A secondary goal is to establish a clean, reproducible v1 baseline in embedding space before extending the model to multi-panel context, cross-dataset generalization (such as public-domain Western comics), and optional lightweight language-model decoding for scene descriptions.

---

## Training Protocol (v1)

### 1. Architecture

```text
Masked Comic Panel (224x224)          Target Speech-Bubble Text
           │                                     │
           ▼                                     ▼
  Context Encoder (X)                   Target Encoder (Y, frozen)
  facebook/dinov2-small                 BAAI/bge-small-en-v1.5
           │                                     │
   Patch Tokens S_x                              │
           │                                     │
           ▼                                     │
  JEPA Predictor (P_φ) ◄── Box Token z           │
  4-layer Cross-Attn      ([x1, y1, x2, y2])     │
           │                                     │
           ▼                                     ▼
  Predicted Embedding ŝ_y  ◄──── Loss ────►  Target Embedding s_y
       (384-dim, L2)                            (384-dim, L2)
           │
           ▼  (post-hoc evaluation only, trained separately)
  Read-Out Decoder (MLP → frozen small LLM)
           │
           ▼
  Decoded Dialogue Text (human-readable)
```

* **Context Encoder ($X$):** `facebook/dinov2-small` (Vision Transformer Small, patch size 14, 22M parameters), producing a spatial grid of patch embeddings $S_x \in \mathbb{R}^{N \times 384}$ from the masked panel.
* **Conditioning Token ($z$):** A small multi-layer perceptron (MLP) mapping the target bubble's panel-relative normalized bounding box `[x1, y1, x2, y2]` into a query vector $z \in \mathbb{R}^{384}$. This tells the predictor which masked speech bubble in the panel to predict.
* **Predictor ($P_\phi$):** A 4-layer Transformer where query token $z$ attends over the visual patch embeddings $S_x$, followed by a linear projection and L2 normalization producing $\hat{s}_y \in \mathbb{R}^{384}$.
* **Target Encoder ($Y$, frozen):** `BAAI/bge-small-en-v1.5` (33M parameters, 384-dim L2-normalized sentence embeddings). Target vectors are computed once during preprocessing and cached on disk. Freezing $Y$ prevents target representation collapse and makes targets invariant to font, line wrapping, and minor wording differences.

### 2. Data and Splits

* **v1 Dataset:** [`masterofaudio2077/manga-magi-pages`](https://huggingface.co/datasets/masterofaudio2077/manga-magi-pages) — English manga pages with pre-extracted panel bounding boxes, speech-bubble text boxes, dialogue confidence scores, and optical character recognition (OCR) text strings (`ocr_text`).
* **v1 Scope:** First **3 Parquet shards** (~3,000 pages, yielding ~12K–18K panels and ~25K–40K dialogue bubbles) for fast iteration before scaling to all shards or adding Western comic datasets such as `emanuelevivoli/comix-v0_1-pages`.
* **Filtering:**
  * Keep text boxes with `dialog_confidences >= 0.5` to drop sound effects and background lettering.
  * Keep entries with non-empty `ocr_text` (at least 4 characters) linked to an enclosing panel (`text_panel`).
* **Splits:** **85% train / 7.5% validation / 7.5% test**, partitioned strictly by `page_id` so panels from the same page never cross splits.

### 3. Input Masking (On the Fly)

* Crop each panel from its page image and resize to `224×224`.
* Fill the target bubble's bounding box with solid white, expanding each side by **8% padding** so edge letters do not leak into the vision encoder.
* In v1, mask **all** text boxes inside the panel so the predictor must rely solely on visual context rather than reading sibling bubbles. (Keeping sibling bubbles as additional text context is deferred to a later ablation.)

### 4. Loss Function and Regularization Ablations

* **Prediction Loss:** Cosine distance between the predicted vector $\hat{s}_y$ and the cached target vector $s_y$:
  $$\mathcal{L}_{\text{pred}} = 1 - \cos(\hat{s}_y, s_y)$$
* **Anti-Averaging Regularization:** Because several distinct lines of dialogue can plausibly fit a single comic panel, pure prediction loss can pull predictions toward the global average dialogue vector. We run a controlled 3-way ablation on the same data split:
  1. **Pure Cosine JEPA** ($\lambda = 0$)
  2. **Cosine + SIGReg** (Sketched Isotropic Gaussian Regularization, which pushes predicted embeddings toward a well-spread Gaussian distribution)
  3. **Cosine + In-Batch InfoNCE** (contrastive loss pushing each prediction closer to its matched dialogue than to other bubbles in the batch)

### 5. Optimization Schedule

* **Precision:** `bfloat16` mixed precision on a single CUDA GPU.
* **Two-stage encoder schedule:**
  * **Epochs 1–2 (warmup):** Freeze the vision encoder (`dinov2-small`) and train only the box encoder and predictor (`lr = 3e-4`, AdamW, cosine decay).
  * **Epochs 3–15 (joint fine-tuning):** Unfreeze the vision encoder at a lower learning rate (`lr = 1e-5`) alongside the predictor (`lr = 3e-4`) so visual features adapt to comic line art, screentones, and ink styles without destabilizing early training.
* **Checkpointing:** Save best validation Recall@1 checkpoint locally (excluded from git via `.gitignore`).

### 6. Post-Hoc Read-Out Decoder (Human-Readable Output)

Core CD-JEPA training stays strictly in embedding space so token-level cross-entropy gradients do not distort the latent predictor. To inspect predictions in plain English, we train a separate lightweight read-out decoder after JEPA training:

* **Architecture:** A 2-layer MLP projecting a single 384-dim `bge-small-en-v1.5` vector into a short prefix (for example, 4–8 soft prompt tokens) fed into a frozen small language model (`Qwen/Qwen2.5-0.5B` or `HuggingFaceTB/SmolLM2-360M`).
* **Training:** Trained only on the cached training dialogue pairs `(s_y → ocr_text)` using standard next-token cross-entropy—no images required.
* **Inference:** At evaluation time, pass CD-JEPA's predicted vector $\hat{s}_y$ through the frozen read-out decoder to generate open-ended dialogue for any masked speech bubble, alongside the ground-truth text and top-3 retrieved lines.

### 7. Evaluation Protocol

1. **Dialogue Cloze Retrieval (Quantitative, No Decoder):**
   * For each masked bubble in validation and test splits, rank its true embedding $s_y$ against $K = 9$ (1-in-10) and $K = 49$ (1-in-50) distractor dialogue embeddings sampled from the same split using cosine similarity $\cos(\hat{s}_y, s_{\text{cand}})$.
   * Report **Recall@1**, **Recall@5**, and **Mean Reciprocal Rank (MRR)**.
2. **Sanity-Check Baselines:**
   * **Random chance:** 10% Recall@1 (1-in-10) and 2% Recall@1 (1-in-50).
   * **Mean-embedding centroid:** Always output the L2-normalized mean training dialogue vector to verify the model is not merely hedging toward average text.
3. **Human-Readable Qualitative Evaluation:**
   * Render a grid of held-out masked comic panels showing, for each target bubble:
     * The ground-truth hidden text (`ocr_text`),
     * The **top-3 nearest-neighbor lines** retrieved from the test dialogue bank by $\hat{s}_y$, and
     * The **decoded dialogue** generated from $\hat{s}_y$ by the post-hoc read-out decoder.
   * Also check decoder fidelity directly on ground-truth embeddings (`s_y → decoded text`) to separate JEPA prediction error from decoder reconstruction error.

---

## Roadmap Beyond v1

* **Scale and broaden comics:** Scale to all shards of `manga-magi-pages` and add public-domain Western comics (`emanuelevivoli/comix-v0_1-pages`) to test cross-style generalization.
* **Context ablations:** Add preceding-panel visual context and sibling-bubble dialogue embeddings.
* **Target ablation:** Compare frozen semantic text targets (`bge-small-en-v1.5`) against frozen optical-text vision targets (such as an OCR vision encoder on unmasked bubbles).
* **Language decoder adapter:** Freeze the trained CD-JEPA encoder and attach a lightweight MLP projector into a small open language model to generate open-ended dialogue and scene descriptions.
