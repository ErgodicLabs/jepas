# Med-JEPA (medical hidden-content JEPA)

Port of the CD-JEPA idea to medical images. CD-JEPA trains an image encoder so that `masked panel + hidden dialogue = unmasked panel` holds in a frozen text-embedding space (SONAR). Here the hidden thing is part of the image itself: a cell hidden behind another cell, tissue behind a surgical tool, or the k-space lines a fast MRI scan skipped. The target space is a frozen medical image encoder (MedSigLIP, the encoder inside MedGemma 1 and 1.5), and the readout is MedGemma, as CD-JEPA v6 reads out with an LLM.

## Status

| Stage | Question | Status |
| :--- | :--- | :--- |
| S0 overlap probe | Does `full - without_A ~ only_A` already hold in frozen encoder spaces, with no training? | Code ready; results below |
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

Every vector is taken relative to the same sample's empty background, `c(x) = E(x) - E(empty)`, so the shared background is not counted twice. Within each bin, each query is scored by retrieval against the `c(only_A)` vectors of all test samples in that bin: recall at 1 and 5 for the exact sample, and `cell_r1` for any sample of the same source cell.

| Query | Meaning |
| :--- | :--- |
| `full` | `c(full)`, no algebra |
| `subtract` | `c(full) - c(without_A)`, the CD-JEPA algebraic recovery, no training |
| `without_a` | `c(without_A)`, control; should be at chance |
| `ridge` | Linear predictor from `[c(full), c(without_A)]` to `c(only_A)`, fitted on train cells; the cheapest stand-in for a trained predictor |

`additivity_cosine` is `cos(c(full), c(without_A) + c(only_A))`.

### Encoders

`google/siglip2-base-patch16-384` (the CD-JEPA vision backbone), `google/siglip2-so400m-patch14-384`, `facebook/dinov2-base` (self-supervised, not text-aligned), and `google/medsiglip-448` once its terms are accepted.

### Reproduce

```sh
uv run medjepa probe-overlap --data-dir <ISBI14>/Train45Test90 \
  --output-dir runs/s0_overlap_probe \
  --encoders google/siglip2-base-patch16-384,google/siglip2-so400m-patch14-384,facebook/dinov2-base
```

Defaults: 400 train and 200 test samples per bin, seed 0. Results go to `runs/<name>/results.json`, with a preview grid in `preview.png` (kept out of git).

### Results (seed 0, 2026-12-25)

Run `s0_overlap_probe`, commit `02d8047`: 2,000 train and 1,000 test samples (400 and 200 per bin); pool of 88 cells, 46 train and 42 test. Recall at 1 for the exact sample within each bin of 200 test samples (chance 0.005):

| Encoder | Query | Apart | 0.05-0.2 | 0.2-0.35 | 0.35-0.5 | 0.5-0.7 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| SigLIP 2 base 384 | `full` | 0.575 | 0.380 | 0.320 | 0.340 | 0.325 |
| | `subtract` | 0.260 | 0.180 | 0.155 | 0.125 | 0.120 |
| | `ridge` | 0.645 | 0.475 | 0.520 | 0.380 | 0.390 |
| SigLIP 2 so400m 384 | `full` | 0.370 | 0.325 | 0.325 | 0.340 | 0.375 |
| | `subtract` | 0.135 | 0.050 | 0.085 | 0.100 | 0.075 |
| | `ridge` | 0.415 | 0.380 | 0.355 | 0.390 | 0.320 |
| DINOv2 base | `full` | 0.545 | 0.410 | 0.390 | 0.385 | 0.360 |
| | `subtract` | 0.615 | 0.390 | 0.295 | 0.235 | 0.220 |
| | `ridge` | 0.610 | 0.495 | 0.495 | 0.425 | 0.380 |

The `without_a` control stays at chance (at most 0.020) for every encoder and bin.

- **The algebra does not hold zero-shot in the SigLIP 2 spaces.** Subtracting the cell-removed image makes recovery worse than using the full image as is (0.12 to 0.26 against 0.32 to 0.58 for the base model). DINOv2 is closer to additive: subtraction beats the full image when the cells do not touch (0.615 against 0.545) and falls to 0.22 at 0.5 to 0.7 overlap.
- **Sums overshoot.** `additivity_cosine` is about 0.93 for every encoder, but the relative error `|c(full) - c(without_A) - c(only_A)| / |c(full)|` is about 1.0: two cells do not add up to the sum of their embeddings. Both readings point the same way as CD-JEPA, where the homomorphism held only after training the vision encoder and its projection. E1 should train the encoder and projection, not only a predictor on frozen features.
- **A linear predictor helps a little.** Ridge beats the full image in most bins (for example 0.520 against 0.320 at 0.2 to 0.35 overlap, SigLIP 2 base), so there is learnable signal about the hidden cell. The chosen penalty sat at the top of the grid (1000) for all three encoders, so the grid needs to go higher.
- **The larger SigLIP 2 model is worse than the base model** in most bins. Pooled over all 1,000 test samples, recall at 1 is 0.227 against 0.259 for `full`, 0.034 against 0.074 for `subtract`, and 0.186 against 0.301 for `ridge`.

Limits: one seed; 88 cells, which the challenge built from a small set of real cells; cells cover a small part of the 384 x 384 canvas; cosine on vectors that share a large common component. MedSigLIP is not yet measured.
