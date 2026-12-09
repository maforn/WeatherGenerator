"""`obs_columns_take`: the column split of the obs block gives the same coords, geoinfos and data
(values, dtypes and shapes) with np.take as with fancy indexing, in row-major order, also through
DataReaderObs._get. Column indices as in the base config's obs streams: contiguous lists, numpy
int64 arrays, and geoinfo columns out of order.
"""

import types

import numpy as np
import pytest

from weathergen.datasets.data_reader_base import DTRange
from weathergen.datasets.data_reader_obs import DataReaderObs, _columns_from_block

INDICES = [
    ([0, 1], [16, 17, 14, 15, 13, 18], np.arange(2, 13)),
    ([1, 2], [22, 21, 20, 19], np.arange(5, 10)),
    ([0, 1], [4], np.array([2, 3])),
    ([0, 1], [], np.array([3, 2, 5])),
]


def _block(rows=300, cols=23):
    block = np.random.default_rng(0).standard_normal((rows, cols)).astype(np.float32)
    block[np.random.default_rng(1).uniform(size=block.shape) < 0.1] = np.nan
    return block


def _same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b, equal_nan=True)


@pytest.mark.parametrize("coords_idx, geoinfo_idx, channels_idx", INDICES)
def test_same_columns(coords_idx, geoinfo_idx, channels_idx):
    block = _block()
    off = _columns_from_block(block, coords_idx, geoinfo_idx, channels_idx)
    on = _columns_from_block(block, coords_idx, geoinfo_idx, channels_idx, take=True)
    assert all(_same(a, b) for a, b in zip(off, on, strict=True))
    assert all(b.flags.c_contiguous for b in on)


def test_same_reader_data():
    t0 = np.datetime64("2021-03-01T06:00", "ns")
    hours = np.sort(np.random.default_rng(2).integers(0, 7, 300))

    def get(take):
        reader = object.__new__(DataReaderObs)
        reader.data = _block()
        reader.dt = (t0 + hours.astype("timedelta64[h]"))[:, None]
        reader.indices_start, reader.indices_end = np.array([0]), np.array([300])
        reader.stream_info = {"name": "obs"}
        window = DTRange(t0, t0 + np.timedelta64(6, "h"))
        reader.time_window_handler = types.SimpleNamespace(window=lambda idx: window)
        reader.coords_idx, reader.geoinfo_idx = [0, 1], [16, 17, 14, 15, 13, 18]
        reader.skip_all_valid_filter_copy = True
        reader.obs_columns_take = take
        return reader._get(0, np.arange(2, 13))

    off, on = get(False), get(True)
    for field in ("coords", "geoinfos", "data", "datetimes"):
        assert _same(getattr(off, field), getattr(on, field))
