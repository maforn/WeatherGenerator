"""`obs_columns_take_threads`: the column split of the obs block on several threads gives the same
arrays as np.take on one (values, dtypes, shapes, row-major), for row counts below and above the
number of threads, columns in and out of order, repeated, negative, as lists and numpy arrays, and
no columns; a bad column raises the same IndexError.
"""

import numpy as np
import pytest

from weathergen.datasets.data_reader_obs import _columns_from_block, _take_columns_threads

COLUMNS = [
    [0, 1],
    [16, 17, 14, 15, 13, 18],
    np.arange(2, 13),
    [3, 3, 0],
    [-1, -23, 5],
    [],
]


def _block(rows, cols=23, dtype=np.float32):
    block = np.random.default_rng(rows).standard_normal((rows, cols)).astype(dtype)
    block[np.random.default_rng(1).uniform(size=block.shape) < 0.1] = np.nan
    return block


def _same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


@pytest.mark.parametrize("rows", [0, 1, 3, 1000])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("num_threads", [2, 3, 4])
@pytest.mark.parametrize("idx", COLUMNS)
def test_same_as_take(rows, dtype, num_threads, idx):
    block = _block(rows, dtype=dtype)
    out = _take_columns_threads(block, idx, num_threads)
    assert _same(np.take(block, idx, axis=1), out)
    assert out.flags.c_contiguous


@pytest.mark.parametrize("idx", [[0, 23], [-24]])
def test_bad_column_raises(idx):
    block = _block(10)
    with pytest.raises(IndexError):
        np.take(block, idx, axis=1)
    with pytest.raises(IndexError):
        _take_columns_threads(block, idx, 4)


def test_same_columns_from_block():
    block = _block(1000)
    args = (block, [0, 1], [16, 17, 14, 15, 13, 18], np.arange(2, 13))
    one = _columns_from_block(*args, take=True)
    four = _columns_from_block(*args, take=True, take_threads=4)
    assert all(_same(a, b) for a, b in zip(one, four, strict=True))
