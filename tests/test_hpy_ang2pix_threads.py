"""`hpy_ang2pix_threads`: hpy_cell_splits computes the healpix cell ids on threads over chunks.

The point order and the counts must be the same arrays as without threads, on random points, on a
regular grid, at the poles and the date line, with fewer points than threads and with none.
"""

import numpy as np
import pytest
import torch

from weathergen.datasets.tokenizer_utils import hpy_cell_splits

rng = np.random.default_rng(0)
lat, lon = np.meshgrid(np.linspace(-90, 90, 181), np.linspace(-180, 180, 361), indexing="ij")
CASES = {
    "random": np.stack([rng.uniform(-90, 90, 100_001), rng.uniform(-180, 180, 100_001)], 1),
    "grid": np.stack([lat.ravel(), lon.ravel()], 1),
    "edges": np.array([[90, 0], [90.5, 0], [-90, 0], [0, -180], [0, 180]]),
    "two": np.array([[10, 20], [-30, 40]]),
    "none": np.zeros((0, 2)),
}


@pytest.mark.parametrize("threads", [2, 3, 4])
@pytest.mark.parametrize("case", CASES)
def test_same_order_and_counts(case, threads):
    coords = torch.tensor(CASES[case], dtype=torch.float32)
    idxs_ref, counts_ref = hpy_cell_splits(coords, 5)
    idxs, counts = hpy_cell_splits(coords, 5, ang2pix_threads=threads)
    assert np.array_equal(idxs, idxs_ref)
    assert np.array_equal(counts, counts_ref)
