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

### Results

Pending.
