"""`reader_torch_ops`: the ERA5 variable selection (_take_var_axis) and the in-place normalization
of the readers (_normalize) give the same arrays as torch ops as with numpy: values with NaN,
dtypes, shapes and row-major order, with 1 and 4 torch threads; variables in order, out of order
and one; data in row- and column-major order; read-only data keeps the numpy path.
"""

import numpy as np
import pytest
import torch

from weathergen.datasets.data_reader_anemoi import _take_var_axis
from weathergen.datasets.data_reader_base import DataReaderBase

rng = np.random.default_rng(0)


def _same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b, equal_nan=True)


@pytest.fixture(params=[1, 4])
def threads(request):
    before = torch.get_num_threads()
    torch.set_num_threads(request.param)
    yield
    torch.set_num_threads(before)


@pytest.mark.parametrize("var_idx", [list(range(3, 40)), [30, 2, 17, 5], [7]])
@pytest.mark.parametrize("num_times", [1, 3])
def test_take_var_axis(threads, var_idx, num_times):
    cube = rng.standard_normal((num_times, 41, 70_001)).astype(np.float32)
    cube[rng.uniform(size=cube.shape) < 0.1] = np.nan
    off = _take_var_axis(cube, var_idx)
    on = _take_var_axis(cube, var_idx, torch_ops=True)
    assert _same(off, on) and on.flags.c_contiguous


@pytest.mark.parametrize("order", ["C", "F"])
def test_normalize(threads, order):
    data = rng.standard_normal((70_001, 12)).astype(np.float32)
    data[rng.uniform(size=data.shape) < 0.1] = np.nan
    data = np.asarray(data, order=order)
    idx = [11, 0, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2]
    mean = rng.standard_normal(12).astype(np.float32)
    stdev = rng.uniform(0.5, 2.0, 12).astype(np.float32)
    off = DataReaderBase._normalize(data.copy(order="K"), idx, mean, stdev, "source")
    on = DataReaderBase._normalize(data.copy(order="K"), idx, mean, stdev, "source", True)
    assert _same(off, on)


def test_normalize_read_only():
    data = np.ones((10, 2), dtype=np.float32)
    data.flags.writeable = False
    mean, stdev = np.zeros(2, dtype=np.float32), np.ones(2, dtype=np.float32)
    with pytest.raises(ValueError):
        DataReaderBase._normalize(data, [0, 1], mean, stdev, "source", True)
