"""Single cells from the ISBI 2014 overlapping cervical cytology challenge, and a compositor that
overlaps two of them the way the challenge's own generator does.

The challenge images are synthetic: whole cells cut from real extended-depth-of-field (EDF)
slides, rotated, scaled, and pasted on a background. Each image comes with one full (amodal)
cytoplasm mask per cell, so a cell whose mask touches no other mask is seen whole and can be cut
out again. Those free-lying cells are the pool here.

Overlaps follow the challenge generator (`CellMakerX_AllImageToTrain.m`): where two cells
overlap, the pixel is `max(a - b, alpha * min(a, b))` with saturating 8-bit subtraction, so the
overlap is darker than either cell. Cells are translucent, so neither one is "on top".
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.io as sio
from PIL import Image
from scipy import ndimage

SPLITS = {
    "train45": ("isbi_train.mat", "ISBI_Train", "isbi_train_GT.mat", "train_Cytoplasm"),
    "test90": ("isbi_test90.mat", "ISBI_Test90", "isbi_test90_GT.mat", "test_Cytoplasm"),
}


@dataclass(frozen=True)
class Cell:
    """A cut-out cell: grey pixels, its mask, and where it came from."""

    pixels: np.ndarray  # uint8, H x W
    mask: np.ndarray  # bool, H x W
    source: str  # "<split>/<image index>/<cell index>"
    image: str  # "<split>/<image index>", used to keep cells of one image in one split


def free_cells(image: np.ndarray, masks: list[np.ndarray], source: str) -> list[Cell]:
    """Cells whose full mask overlaps no other cell's mask, cut out to their bounding box."""
    out = []
    for k, mask in enumerate(masks):
        others = np.zeros_like(mask)
        for j, other in enumerate(masks):
            if j != k:
                others |= other
        if (mask & others).any():
            continue
        rows, cols = ndimage.find_objects(mask.astype(np.uint8))[0]
        out.append(
            Cell(
                pixels=np.where(mask, image, 0)[rows, cols].astype(np.uint8),
                mask=mask[rows, cols].copy(),
                source=f"{source}/{k}",
                image=source,
            )
        )
    return out


def load_pool(data_dir: Path) -> tuple[list[Cell], np.ndarray]:
    """All free-lying cells from the 45 training and 90 test images, and the background pixels
    (pixels outside every cell) used to paint new backgrounds."""
    cells: list[Cell] = []
    background: list[np.ndarray] = []
    for split, (image_file, image_key, gt_file, gt_key) in SPLITS.items():
        images = sio.loadmat(data_dir / image_file)[image_key]
        cytoplasm = sio.loadmat(data_dir / gt_file)[gt_key]
        for n in range(images.shape[0]):
            image = images[n, 0]
            masks = [cytoplasm[n, 0][k, 0] > 0 for k in range(cytoplasm[n, 0].shape[0])]
            cells += free_cells(image, masks, f"{split}/{n}")
            background.append(image[~np.logical_or.reduce(masks)])
    return cells, np.concatenate(background)


def split_by_image(cells: list[Cell], test_fraction: float, seed: int) -> tuple[list, list]:
    """Train and test cells, with every cell of one source image on the same side."""
    images = sorted({c.image for c in cells})
    rng = np.random.default_rng(seed)
    rng.shuffle(images)
    test_images = set(images[: round(len(images) * test_fraction)])
    return (
        [c for c in cells if c.image not in test_images],
        [c for c in cells if c.image in test_images],
    )


def transform(cell: Cell, angle: float, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Rotate (degrees) and scale a cell; returns pixels and mask on a tight canvas."""
    size = (max(1, round(cell.mask.shape[1] * scale)), max(1, round(cell.mask.shape[0] * scale)))
    bilinear, nearest = Image.Resampling.BILINEAR, Image.Resampling.NEAREST
    pixel_image = Image.fromarray(cell.pixels).resize(size, bilinear)
    mask_image = Image.fromarray(cell.mask.astype(np.uint8) * 255).resize(size, nearest)
    pixels = np.array(pixel_image.rotate(angle, bilinear, expand=True))
    mask = np.array(mask_image.rotate(angle, nearest, expand=True)) > 127
    return np.where(mask, pixels, 0).astype(np.uint8), mask


def place(pixels: np.ndarray, mask: np.ndarray, size: int, cy: int, cx: int):
    """Put a cell's pixels and mask on a size x size canvas centred at (cy, cx), clipping edges."""
    canvas = np.zeros((size, size), np.uint8)
    canvas_mask = np.zeros((size, size), bool)
    h, w = mask.shape
    top, left = cy - h // 2, cx - w // 2
    r0, c0 = max(0, -top), max(0, -left)
    r1, c1 = min(h, size - top), min(w, size - left)
    if r1 <= r0 or c1 <= c0:
        return canvas, canvas_mask
    canvas[top + r0 : top + r1, left + c0 : left + c1] = pixels[r0:r1, c0:c1]
    canvas_mask[top + r0 : top + r1, left + c0 : left + c1] = mask[r0:r1, c0:c1]
    return canvas, canvas_mask


def overlap_ratio(a: np.ndarray, b: np.ndarray) -> float:
    """The challenge's overlap measure: shared area over the smaller cell's area."""
    shared = (a & b).sum()
    return float(max(shared / a.sum(), shared / b.sum())) if a.any() and b.any() else 0.0


def background(pool: np.ndarray, size: int, rng: np.random.Generator) -> np.ndarray:
    """Background painted from random real background pixels, lightly smoothed, as the
    challenge generator does."""
    pixels = rng.choice(pool, size=(size, size)).astype(np.float32)
    return ndimage.gaussian_filter(pixels, 0.5)


def render(
    base: np.ndarray,
    layers: list[tuple[np.ndarray, np.ndarray]],
    alpha: float,
    blur: float,
    noise: np.ndarray,
) -> np.ndarray:
    """Composite cells on a background. Shared pixels follow the challenge formula; `noise` is
    passed in so the full, cell-removed, and cell-only images of one sample share it."""
    image = base.copy() + noise
    for pixels, mask in layers:
        image[mask] = pixels[mask]
    for i, (pa, ma) in enumerate(layers):
        for pb, mb in layers[i + 1 :]:
            shared = ma & mb
            a = pa[shared].astype(np.int16)
            b = pb[shared].astype(np.int16)
            image[shared] = np.maximum(np.clip(a - b, 0, 255), alpha * np.minimum(a, b))
    image = ndimage.gaussian_filter(image, blur)
    return np.clip(image, 0, 255).astype(np.uint8)


@dataclass(frozen=True)
class Sample:
    """One overlap: the full image, the image with cell A removed, the image with only cell A,
    and the empty background, all sharing background, noise, and blur."""

    full: np.ndarray
    without_a: np.ndarray
    only_a: np.ndarray
    empty: np.ndarray
    cell_a: str
    cell_b: str
    ratio: float


def make_sample(
    cell_a: Cell,
    cell_b: Cell,
    bin_range: tuple[float, float],
    pool: np.ndarray,
    size: int,
    rng: np.random.Generator,
    tries: int = 200,
) -> Sample | None:
    """Overlap A (centred) and B with an overlap ratio inside `bin_range`. A range of (0, 0)
    places B beside A without touching. Returns None if no placement lands in range."""
    pa, ma = transform(cell_a, rng.uniform(0, 360), rng.uniform(0.8, 1.2))
    centre = size // 2
    a_px, a_mask = place(pa, ma, size, centre, centre)
    low, high = bin_range
    for _ in range(tries):
        pb, mb = transform(cell_b, rng.uniform(0, 360), rng.uniform(0.8, 1.2))
        reach = (max(ma.shape) + max(mb.shape)) // 2
        dy, dx = rng.integers(-reach, reach + 1, size=2)
        b_px, b_mask = place(pb, mb, size, centre + int(dy), centre + int(dx))
        if b_mask.sum() < 0.9 * mb.sum():
            continue  # B mostly off the canvas
        ratio = overlap_ratio(a_mask, b_mask)
        in_range = ratio == 0.0 if high == 0.0 else low <= ratio < high
        if in_range:
            base = background(pool, size, rng)
            noise = rng.normal(0, 255 * np.sqrt(0.0005), (size, size)).astype(np.float32)
            alpha, blur = rng.uniform(0.88, 0.99), rng.uniform(0.7, 1.0)
            a_layer, b_layer = (a_px, a_mask), (b_px, b_mask)
            return Sample(
                full=render(base, [a_layer, b_layer], alpha, blur, noise),
                without_a=render(base, [b_layer], alpha, blur, noise),
                only_a=render(base, [a_layer], alpha, blur, noise),
                empty=render(base, [], alpha, blur, noise),
                cell_a=cell_a.source,
                cell_b=cell_b.source,
                ratio=ratio,
            )
    return None
