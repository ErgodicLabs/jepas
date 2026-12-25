# Med-JEPA (medical hidden-content JEPA)

Port of the CD-JEPA idea to medical images. CD-JEPA trains an image encoder so that `masked panel + hidden dialogue = unmasked panel` holds in a frozen text-embedding space (SONAR). Here the hidden thing is part of the image itself: a cell hidden behind another cell, tissue behind a surgical tool, or the k-space lines a fast MRI scan skipped. The target space is a frozen medical image encoder (MedSigLIP, the encoder inside MedGemma 1 and 1.5), and the readout is MedGemma, as CD-JEPA v6 reads out with an LLM.

## Status

| Stage | Question | Status |
| :--- | :--- | :--- |
| S0 overlap probe | Does `full - without_A ~ only_A` already hold in frozen encoder spaces, with no training? | No for SigLIP 2 and DINOv2 (3 seeds); MedSigLIP pending |
| E1 | Train a predictor for the hidden cell in MedSigLIP space; compare with no predictor and a masked autoencoder (MAE) | Planned |
| E2 | The same in Gemma 4's encoder (MedGemma 2): does medical pretraining matter? | Planned |
| E3 | MedGemma reads out predicted embeddings as findings text | Planned |

## S0: zero-shot overlap probe

### Data

ISBI 2014 Overlapping Cervical Cytology Image Segmentation Challenge, `Train45Test90` release (45 training and 90 test synthetic images, 512 x 512, with one full cytoplasm mask per cell). The data is not redistributed here; get it from the challenge page and pass its folder as `--data-dir`.

The images are synthetic composites of real cells. A cell whose full mask touches no other mask is seen whole, so it can be cut out again. That gives a pool of 88 free-lying cells (18 from the training images, 70 from the test images). Cells are split into train and test by source image (40% of images held out), so no cell image appears on both sides. The challenge built every synthetic image from a small set of real cells, so the same underlying cell can appear, rotated and rescaled, on both sides. Treat S0 as a measurement of the encoders, not of generalization to new cells.

### Samples

Each sample overlaps two pool cells, A and B, on a 384 x 384 canvas with the challenge generator's rules: random rotation, scale 0.8 to 1.2, a background painted from real background pixels, Gaussian noise, and the generator's overlap formula `max(a - b, alpha * min(a, b))` with alpha in [0.88, 0.99]. Five overlap bins, measured as shared area over the smaller cell's area: apart (no contact), 0.05-0.2, 0.2-0.35, 0.35-0.5, 0.5-0.7. Per sample there are four images that share the background, noise, and blur: `full` (A and B), `without_A`, `only_A`, and `empty`.

### Measurements

Every cell image shares a large "a cell is present" component: in raw space the cell-removed view of a different cell has cosine 0.76 to 0.89 with the target. If `c(A) = v + a` and `c(A and B) = v + a + b`, the sum is additive up to the offset `v`, which a trained projection absorbs. So every vector is taken relative to the same sample's empty background, `c(x) = E(x) - E(empty)`, and the main scores also remove `mu`, the training-set mean of `c(only_A)`. Within each bin, each query is scored by retrieval against the `c(only_A) - mu` vectors of all test samples in that bin: recall at 1 and 5 for the exact sample, and `cell_r1` for any sample of the same source cell.

| Query | Meaning |
| :--- | :--- |
| `full` | `c(full) - mu`, no algebra |
| `subtract` | `c(full) - c(without_A)`, the CD-JEPA algebraic recovery, no training |
| `without_a` | `c(without_A) - mu`, control; should be at chance |
| `ridge_full` | Linear predictor (with intercept) from `c(full)` alone, fitted on train cells. A real slide has no cell-removed view, so this is the number a trained predictor must beat |
| `ridge_pair` | Linear predictor from `[c(full), c(without_A)]`; an upper reference that uses the oracle cell-removed view |

Ridge penalties come from a grid of 0.1 to 1e6, chosen on samples of 20% of the training cells held out. `additivity_cosine` is `cos(c(full) - mu, (c(without_A) - mu) + (c(only_A) - mu))`, and `additivity_rel_error` is the norm of the difference over the norm of `c(full) - mu`. Embeddings are saved per encoder and seed, so scores can be recomputed without a GPU.

### Encoders

`google/siglip2-base-patch16-384` (the CD-JEPA vision backbone), `google/siglip2-so400m-patch14-384`, `facebook/dinov2-base` (self-supervised, not text-aligned), and `google/medsiglip-448` once its terms are accepted.

### Reproduce

```sh
uv run medjepa probe-overlap --data-dir <ISBI14>/Train45Test90 \
  --output-dir runs/s0_overlap_probe_v2 \
  --encoders google/siglip2-base-patch16-384,google/siglip2-so400m-patch14-384,facebook/dinov2-base \
  --seeds 0,1,2
```

Defaults: 400 train and 200 test samples per bin per seed. Each seed redraws the cell split (40% of source images held out) and the samples. Results go to `runs/<name>/results.json`, embeddings to `runs/<name>/embeddings_<encoder>_seed<n>.npz`, and a preview grid to `preview.png` (all kept out of git).

### Results (2026-12-25)

Run `s0_overlap_probe_v2`, commit `18639f4`, seeds 0, 1, 2. Test pools of 42, 37, and 33 cells; 1,000 test samples per seed. Recall at 1 for the exact sample, mean and standard deviation over seeds, within each bin of 200 test samples (chance 0.005):

| Encoder | Query | Apart | 0.05-0.2 | 0.2-0.35 | 0.35-0.5 | 0.5-0.7 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| SigLIP 2 base 384 | `full` | 0.585 ± 0.004 | 0.377 ± 0.006 | 0.337 ± 0.010 | 0.342 ± 0.018 | 0.340 ± 0.016 |
| | `subtract` | 0.320 ± 0.015 | 0.213 ± 0.005 | 0.178 ± 0.010 | 0.167 ± 0.024 | 0.173 ± 0.030 |
| | `ridge_full` | 0.712 ± 0.010 | 0.562 ± 0.015 | 0.497 ± 0.039 | 0.518 ± 0.027 | 0.457 ± 0.016 |
| | `ridge_pair` | 0.913 ± 0.002 | 0.750 ± 0.011 | 0.655 ± 0.019 | 0.633 ± 0.027 | 0.548 ± 0.063 |
| SigLIP 2 so400m 384 | `full` | 0.405 ± 0.049 | 0.333 ± 0.054 | 0.325 ± 0.021 | 0.358 ± 0.016 | 0.290 ± 0.045 |
| | `subtract` | 0.200 ± 0.014 | 0.137 ± 0.029 | 0.135 ± 0.015 | 0.152 ± 0.010 | 0.122 ± 0.025 |
| | `ridge_full` | 0.497 ± 0.063 | 0.413 ± 0.068 | 0.378 ± 0.064 | 0.407 ± 0.087 | 0.365 ± 0.090 |
| | `ridge_pair` | 0.772 ± 0.058 | 0.660 ± 0.025 | 0.603 ± 0.031 | 0.582 ± 0.033 | 0.523 ± 0.041 |
| DINOv2 base | `full` | 0.567 ± 0.016 | 0.450 ± 0.015 | 0.415 ± 0.029 | 0.410 ± 0.004 | 0.357 ± 0.048 |
| | `subtract` | 0.578 ± 0.037 | 0.422 ± 0.015 | 0.342 ± 0.012 | 0.295 ± 0.014 | 0.240 ± 0.018 |
| | `ridge_full` | 0.358 ± 0.008 | 0.257 ± 0.005 | 0.245 ± 0.023 | 0.262 ± 0.022 | 0.198 ± 0.038 |
| | `ridge_pair` | 0.793 ± 0.006 | 0.683 ± 0.022 | 0.600 ± 0.029 | 0.513 ± 0.015 | 0.440 ± 0.044 |

The `without_a` control stays at chance (at most 0.015) everywhere. Pooled over all 1,000 test samples, `subtract` recall at 1 is 0.232 (DINOv2), 0.106 (SigLIP 2 base), and 0.067 (SigLIP 2 so400m); chance there is 0.001.

- **Additivity fails even after removing the offset.** With `mu` removed, `additivity_cosine` is 0.51 to 0.57 and `additivity_rel_error` 1.09 to 1.13 for all three encoders, and both get worse as overlap grows (DINOv2: 0.66 to 0.50 cosine). The shared component explained the high raw cosines, but not the failure of the sum.
- **Zero-shot subtraction never beats the full image.** In DINOv2 the two tie when cells do not touch (0.578 against 0.567) and subtraction falls behind with overlap (0.240 against 0.357 at 0.5 to 0.7). In SigLIP 2, subtraction is about half of `full` in every bin.
- **A linear predictor from the full image helps SigLIP 2 base and hurts DINOv2.** SigLIP 2 base: 0.457 against 0.340 at 0.5 to 0.7 overlap. DINOv2: 0.198 against 0.357. The penalty is chosen by mean cosine on held-out cells, and with 46 to 55 training cells the chosen penalty (1e4 for DINOv2) pulls predictions toward the average cell, which loses the detail that tells one cell from another. A trained predictor needs more cells and a retrieval-aware loss, such as the queue InfoNCE loss CD-JEPA v8 used for its predictor.
- **The oracle pair predictor sets the reference:** 0.44 to 0.55 at 0.5 to 0.7 overlap.
- **The split does not look leaky at the encoder level.** Each test cell's nearest training cell (cells drawn upright on a plain background) has median cosine 0.52 to 0.56 after centring. That is about as close as training cells are to each other (0.47 to 0.54).

What this means for E1: the frozen spaces are not additive for overlapping cells, so the CD-JEPA equation will not come for free. Either a trained context encoder and projection make it hold, with the target space kept frozen for the MedGemma readout as CD-JEPA keeps SONAR frozen, or E1 drops the equation and trains only a hidden-cell predictor. ISBI 2014 has 88 usable cells, which is too few for either; E1 needs a larger cell source.

Limits: three seeds over at most 42 test cells per seed; the challenge built every image from a small set of real cells; cells cover a small part of the 384 x 384 canvas. MedSigLIP is not yet measured (its terms are not accepted yet).
