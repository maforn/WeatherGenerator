"""`obs_read_window_rows`: DataReaderObs._get reads only the rows of the time window when they
come first in the block, and returns the same coords, geoinfos, data and datetimes (values, dtypes
and shapes) as without the option, with and without skip_all_valid_filter_copy. A stand-in reader
holds numpy arrays where the real one holds zarr arrays (the same row slicing).
"""

import types

import numpy as np
import pytest

from weathergen.datasets.data_reader_base import DTRange
from weathergen.datasets.data_reader_obs import DataReaderObs

T0 = np.datetime64("2021-03-01T06:00", "ns")
HOUR = np.timedelta64(1, "h")
WINDOW = DTRange(T0, T0 + 6 * HOUR)


def _hours(rng, rows):
    """Hours of the block rows: [t_start, t_end] as in indices_start / indices_end"""
    return {
        "ordered": np.sort(rng.integers(0, 7, rows)),
        "unordered": rng.integers(0, 7, rows),
        "all_inside": np.sort(rng.integers(0, 6, rows)),
        "none_inside": np.full(rows, 6),
        "ordered_one_row": np.array([6]),
    }


def _reader(hours, rng, read_window_rows, skip_copy, rows):
    reader = object.__new__(DataReaderObs)
    data = rng.standard_normal((rows, 7)).astype(np.float32)
    data[rng.uniform(size=data.shape) < 0.1] = np.nan
    # padding rows before and after the window's rows, as in the real block index
    reader.data = np.concatenate([data[:3], data, data[:2]])
    dates = T0 + hours.astype("timedelta64[h]")
    reader.dt = np.concatenate([dates[:3] - 24 * HOUR, dates, dates[:2] + 24 * HOUR])[:, None]
    reader.indices_start = np.array([3])
    reader.indices_end = np.array([3 + rows])
    reader.stream_info = {"name": "obs"}
    reader.time_window_handler = types.SimpleNamespace(window=lambda idx: WINDOW)
    reader.coords_idx = [0, 1]
    reader.geoinfo_idx = [2]
    reader.skip_all_valid_filter_copy = skip_copy
    reader.obs_read_window_rows = read_window_rows
    return reader


@pytest.mark.parametrize("skip_copy", [False, True])
@pytest.mark.parametrize(
    "case", ["ordered", "unordered", "all_inside", "none_inside", "ordered_one_row"]
)
def test_same_reader_data(case, skip_copy):
    rows = 1 if case == "ordered_one_row" else 500
    hours = _hours(np.random.default_rng(0), rows)[case]
    off, on = (
        _reader(hours, np.random.default_rng(1), option, skip_copy, len(hours))._get(0, [3, 5, 6])
        for option in (False, True)
    )
    for field in ("coords", "geoinfos", "data", "datetimes"):
        a, b = getattr(off, field), getattr(on, field)
        assert a.dtype == b.dtype and a.shape == b.shape
        assert np.array_equal(a, b, equal_nan=a.dtype.kind == "f")


def test_reads_only_the_window_rows():
    hours = _hours(np.random.default_rng(0), 500)["ordered"]
    reader = _reader(hours, np.random.default_rng(1), True, True, len(hours))
    reads = []
    reader.data = _Recorder(reader.data, reads)
    rdata = reader._get(0, [3, 5, 6])
    num_inside = int((hours < 6).sum())
    assert reads == [slice(3, 3 + num_inside)]
    assert len(rdata.datetimes) == num_inside


class _Recorder:
    def __init__(self, array, reads):
        self.array, self.reads = array, reads

    def __getitem__(self, key):
        self.reads.append(key)
        return self.array[key]
