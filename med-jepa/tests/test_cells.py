import numpy as np

from med_jepa.cells import Cell, free_cells, make_sample, overlap_ratio, split_by_image
from med_jepa.probe import retrieval


def disc(size: int, cy: int, cx: int, r: int) -> np.ndarray:
    yy, xx = np.mgrid[:size, :size]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r


def test_free_cells_skip_touching_cells():
    image = np.full((64, 64), 200, np.uint8)
    masks = [disc(64, 15, 15, 8), disc(64, 45, 45, 8), disc(64, 50, 50, 8)]
    cells = free_cells(image, masks, "train45/0")
    assert [c.source for c in cells] == ["train45/0/0"]
    assert cells[0].mask.shape == (17, 17)


def test_overlap_ratio_uses_smaller_cell():
    a, b = disc(64, 32, 32, 10), disc(64, 32, 32, 5)
    assert overlap_ratio(a, b) == 1.0
    assert overlap_ratio(a, disc(64, 5, 60, 3)) == 0.0


def test_split_keeps_images_together():
    cells = [
        Cell(
            np.zeros((2, 2), np.uint8), np.ones((2, 2), bool), f"s/{i // 3}/{i % 3}", f"s/{i // 3}"
        )
        for i in range(30)
    ]
    train, test = split_by_image(cells, 0.4, seed=0)
    assert {c.image for c in train}.isdisjoint({c.image for c in test})
    assert len(test) == 12


def test_sample_views_share_background_and_respect_bin():
    rng = np.random.default_rng(0)
    mask = disc(41, 20, 20, 20)
    cell = Cell(np.where(mask, 150, 0).astype(np.uint8), mask, "s/0/0", "s/0")
    pool = np.full(1000, 230, np.uint8)
    sample = make_sample(cell, cell, (0.2, 0.35), pool, 128, rng)
    assert sample is not None and 0.2 <= sample.ratio < 0.35
    apart = make_sample(cell, cell, (0.0, 0.0), pool, 128, rng)
    assert apart is not None and apart.ratio == 0.0
    # the overlap is darker than either cell alone
    assert sample.full.min() < sample.only_a.min()


def test_retrieval_recalls_own_vector():
    vectors = np.eye(4) + 0.01
    result = retrieval(vectors, vectors, ["a", "a", "b", "c"])
    assert result == {"r1": 1.0, "r5": 1.0, "cell_r1": 1.0}


def test_ridge_recovers_offset_target():
    from med_jepa.probe import fit_ridge, ridge_predict

    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 5))
    y = x[:, :2] @ np.array([[1.0, 0.0], [0.0, 2.0]]) + 10.0
    model = fit_ridge(x, y, 1e-3)
    assert np.allclose(ridge_predict(model, x), y, atol=1e-2)
