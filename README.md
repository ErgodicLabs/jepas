# jepas

Hands-on experiments with **Joint-Embedding Predictive Architectures (JEPAs)**—models that learn representations by predicting abstract target embeddings from context in latent space rather than reconstructing raw pixels, waveforms, or tokens.

## Experiments

| Directory | CLI | Modality | Task | Status |
| :--- | :--- | :--- | :--- | :--- |
| [cd-jepa](./cd-jepa) | `cdjepa` | Vision + Text (SONAR Space) | **Comic Dialogue JEPA (CD-JEPA):** Homomorphic additive embedding space (`masked + dialogue = unmasked`) in frozen Meta SONAR space with visual dialogue prediction and text decoding | v3 (`95.3%`/`97.0%` HOMO), v4 page-context (`58.1%` PRED), v5 flow-matching (`33.4%` $L_2$), and v6 VL-JEPA LLM readout (`25.10` / `41.41` PPL) evaluated |
| [med-jepa](./med-jepa) | `medjepa` | Medical images (frozen medical encoder space) | **Med-JEPA:** hidden-content prediction (cells behind cells, tissue behind tools, skipped k-space) in a frozen medical image encoder space, read out by MedGemma | S0 zero-shot overlap probe on ISBI 2014 cytology |

## Workspace Usage

This repository is a top-level `uv` workspace. From the repository root:

```sh
uv sync
uv run cdjepa --help
```

---

## Reference: The JEPA Landscape

A quick taxonomy of JEPA variants across modalities and training formulations:

| Family | Notable Models | Core Idea |
| :--- | :--- | :--- |
| **Static Vision & 3D** | I-JEPA, Point-JEPA, 3D-JEPA | Mask spatial blocks/patches and predict their latent embeddings from visible context. |
| **Video & Temporal** | V-JEPA, V-JEPA 2, MC-JEPA | Extend masking across space and time to learn motion, object permanence, and intuitive physics. |
| **Action-Conditioned & Robotics** | V-JEPA 2-AC, ACT-JEPA, H-JEPA | Condition future latent-state predictions on actions for latent-space planning and control. |
| **Multimodal & Language** | VL-JEPA, LLM-JEPA | Predict continuous semantic text embeddings instead of autoregressive tokens; optionally decode selectively. |
| **Audio, Graphs & Structured** | A-JEPA, T-JEPA, Graph-JEPA, Brain-JEPA | Masked latent prediction on spectrograms, tabular features, subgraphs, and neural time series. |
| **Collapse Prevention** | LeJEPA (SIGReg) | Replaces EMA teacher-student / stop-gradient heuristics with Sketched Isotropic Gaussian Regularization. |
