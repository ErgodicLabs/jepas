# Manga Dialogue JEPA (v1)

A multimodal Joint-Embedding Predictive Architecture (JEPA) experiment that predicts the **semantic meaning of hidden comic/manga dialogue** purely from visual scene cues and target bubble location—without generating pixels or text tokens.

---

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12+. `pyproject.toml` pulls `torch` and `torchvision` from the PyTorch CUDA 13.0 wheel index (`cu130`); change that index to match your driver.

```sh
cd manga-dialogue-jepa
uv sync
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Checks:

```sh
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy src tests
uv run pytest -q
```

---

## Hypothesis

Given a manga panel whose speech bubbles have been masked out, plus the bounding box coordinates $z$ of a target bubble, a vision encoder and lightweight latent predictor can infer enough about characters, expressions, poses, action, and bubble geometry (e.g., tail direction, bubble shape) to predict the semantic text embedding of the hidden dialogue well above chance and centroid baselines.

---

## Architecture

```text
Masked Manga Panel (224x224)          Target Bubble OCR Text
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
```

* **Context Encoder ($X$):** `facebook/dinov2-small` (ViT-S/14, 22M params) producing spatial patch tokens $S_x \in \mathbb{R}^{N \times 384}$. Warmed up frozen for 2 epochs, then unfrozen with a lower learning rate (`1e-5`) to adapt to monochrome line art and screentones.
* **Conditioning Token ($z$):** Learned MLP projection of the target bubble's normalized panel-relative coordinates `[x1, y1, x2, y2]` so the predictor knows *which* masked bubble in a multi-bubble panel to predict.
* **JEPA Predictor ($P_\phi$):** 4-layer Transformer where query token $z$ attends over visual patch tokens $S_x$, followed by an L2-normalized linear head outputting $\hat{s}_y \in \mathbb{R}^{384}$.
* **Target Encoder ($Y$, frozen):** `BAAI/bge-small-en-v1.5` (33M params, 384-dim L2-normalized embeddings). Precomputed once during preprocessing and cached on disk. Keeping $Y$ frozen guarantees zero target collapse and ensures invariance to font, layout, and exact wording.

---

## Data Protocol

* **Dataset:** [`masterofaudio2077/manga-magi-pages`](https://huggingface.co/datasets/masterofaudio2077/manga-magi-pages) (English manga pages with Magiv3 panel boxes, text boxes, reading order, dialogue confidence scores, and per-bubble `ocr_text`).
* **v1 Scope:** First **3 Parquet shards** (~3,000 pages → ~12K–18K panels, ~25K–40K speech bubbles) for fast iteration before scaling to all shards.
* **Filtering:**
  * Keep bubbles with `dialog_confidences >= 0.5` (exclude sound effects / background text).
  * Keep bubbles with non-empty `ocr_text` (length ≥ 4 characters) assigned to a valid enclosing panel (`text_panel`).
* **Splits:** **85% train / 7.5% val / 7.5% test**, partitioned strictly by `page_id` so panels from the same page never leak across splits.
* **Masking (on the fly):**
  * Crop each panel and resize to `224×224`.
  * White-out the target bubble box with **~8% padding** so edge letters never leak into the vision encoder.
  * In v1, white-out **all** text boxes inside the panel so predictions rely strictly on visual context (keeping sibling bubbles as context is saved for a later ablation).

---

## Training Objective & Ablations

* **Primary Prediction Loss:** Cosine distance between predicted $\hat{s}_y$ and frozen target $s_y$:
  $$\mathcal{L}_{\text{pred}} = 1 - \cos(\hat{s}_y, s_y)$$
* **Anti-Averaging Regularization Ablation:**
  Because many lines can plausibly fit a visual scene, pure prediction loss can pull $\hat{s}_y$ toward the global mean dialogue vector. We will compare three variants:
  1. **Pure Cosine JEPA** ($\lambda = 0$)
  2. **Cosine + SIGReg** (LeJEPA's Sketched Isotropic Gaussian Regularizer)
  3. **Cosine + In-Batch InfoNCE** (symmetric contrastive regularizer)

---

## Evaluation Protocol (No Decoder Needed)

1. **Dialogue Cloze (Quantitative):**
   * For every masked bubble in `val` and `test`, rank its true embedding $s_y$ against $K = 9$ (1-in-10) and $K = 49$ (1-in-50) distractor dialogue embeddings sampled from the same split by $\cos(\hat{s}_y, s_{\text{cand}})$.
   * Report **Recall@1**, **Recall@5**, and **MRR**.
2. **Baselines:**
   * **Random chance:** 10% R@1 (1-in-10), 2% R@1 (1-in-50).
   * **Mean-embedding centroid:** Always predict the normalized mean training dialogue vector (verifies the model isn't simply hedging toward average embeddings).
3. **Qualitative Inspection:**
   * Visualize held-out masked panels alongside the ground-truth hidden text and the **top-3 nearest-neighbor lines** retrieved from the test dialogue bank.

---

## Future Phases

* **Scale up:** Expand from 3 shards to all ~14.6K English manga pages (and optionally public-domain comics from `emanuelevivoli/comix-v0_1-pages`).
* **Context ablations:** Add preceding-panel visual context ($P_{t-1}$) and sibling-bubble dialogue embeddings.
* **Target ablation:** Compare semantic text targets (`bge-small-en`) vs. optical visual-text targets (frozen OCR vision encoder).
* **Phase 2 (LLM Decoder):** Attach a lightweight MLP projector from the frozen Comic JEPA encoder into a small open LLM to generate open-ended scene descriptions and dialogue.
