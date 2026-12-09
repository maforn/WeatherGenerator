"""`hpy_sort_threads`: with hpy_sort_key, hpy_cell_splits sorts the points on threads over ranges of
whole cells.

The point order and the counts must be the same arrays as with one thread, on random points, on a
regular grid, at the poles and the date line, with all points in one cell, with fewer points than
threads and with none; and the order of the threaded sort must be np.lexsort's, also with equal
thetas, -0.0 and cell -1 (NaN coordinates) last as in the key sort.
"""

import numpy as np
import pytest
import torch

from weathergen.datasets.tokenizer_utils import (
    _lexsort_cell_theta,
    _lexsort_cell_theta_threads,
    hpy_cell_splits,
)

rng = np.random.default_rng(0)
lat, lon = np.meshgrid(np.linspace(-90, 90, 181), np.linspace(-180, 180, 361), indexing="ij")
CASES = {
    "random": np.stack([rng.uniform(-90, 90, 100_001), rng.uniform(-180, 180, 100_001)], 1),
    "grid": np.stack([lat.ravel(), lon.ravel()], 1),
    "one_cell": np.stack([rng.uniform(10, 10.5, 1000), rng.uniform(20, 20.5, 1000)], 1),
    "edges": np.array([[90, 0], [90.5, 0], [-90, 0], [0, -180], [0, 180]]),
    "two": np.array([[10, 20], [-30, 40]]),
    "none": np.zeros((0, 2)),
}


@pytest.mark.parametrize("threads", [2, 3, 4])
@pytest.mark.parametrize("case", CASES)
def test_same_order_and_counts(case, threads):
    coords = torch.tensor(CASES[case], dtype=torch.float32)
    idxs_ref, counts_ref = hpy_cell_splits(coords, 5, sort_key=True)
    idxs, counts = hpy_cell_splits(coords, 5, sort_key=True, sort_threads=threads)
    assert np.array_equal(idxs, idxs_ref)
    assert np.array_equal(counts, counts_ref)


@pytest.mark.parametrize("threads", [2, 4])
def test_lexsort_order(threads):
    thetas = rng.choice(np.array([-0.0, 0.0, 0.5, 1.0, 2.0], dtype=np.float32), 20_000)
    cells = rng.integers(0, 50, 20_000)
    assert np.array_equal(
        _lexsort_cell_theta_threads(thetas, cells, threads), np.lexsort((thetas, cells))
    )
    cells[::7] = -1
    assert np.array_equal(
        _lexsort_cell_theta_threads(thetas, cells, threads), _lexsort_cell_theta(thetas, cells)
    )
