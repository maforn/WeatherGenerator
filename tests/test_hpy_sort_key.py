"""`hpy_sort_key`: hpy_cell_splits orders the points with one stable sort of one uint64 key.

The point order and the counts must be the same arrays as with np.lexsort: on random points, on a
regular grid (many equal thetas in a cell), at the poles and the date line, and above 90 degrees
latitude (negative theta, which ang2pix accepts). TokenizerMasking passes float32 torch coords.
"""

import numpy as np
import pytest
import torch

from weathergen.datasets.tokenizer_utils import hpy_cell_splits, hpy_splits

rng = np.random.default_rng(0)
lat, lon = np.meshgrid(np.linspace(-90, 90, 181), np.linspace(-180, 180, 361), indexing="ij")
CASES = {
    "random": np.stack([rng.uniform(-90, 90, 100_000), rng.uniform(-180, 180, 100_000)], 1),
    "grid": np.stack([lat.ravel(), lon.ravel()], 1),
    "edges": np.array([[90, 0], [90, 10], [90.5, 0], [91, 30], [-90, 0], [0, -180], [0, 180]] * 3),
}


@pytest.mark.parametrize("hl", [0, 3, 5, 7])
@pytest.mark.parametrize("case", CASES)
def test_same_order_and_counts(case, hl):
    coords = torch.tensor(CASES[case], dtype=torch.float32)
    idxs_ref, counts_ref = hpy_cell_splits(coords, hl)
    idxs, counts = hpy_cell_splits(coords, hl, sort_key=True)
    assert idxs.dtype == idxs_ref.dtype
    assert np.array_equal(idxs, idxs_ref)
    assert np.array_equal(counts, counts_ref)


def test_same_tokens():
    coords = torch.tensor(CASES["grid"], dtype=torch.float32)
    ref = hpy_splits(coords, 5, 8, pad_tokens=True, offset_step=3)
    new = hpy_splits(coords, 5, 8, pad_tokens=True, offset_step=3, sort_key=True)
    assert ref[1] == new[1]
    for cell_ref, cell_new in zip(ref[0], new[0], strict=True):
        assert all(torch.equal(a, b) for a, b in zip(cell_ref, cell_new, strict=True))
