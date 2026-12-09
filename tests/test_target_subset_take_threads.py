# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""`target_subset_take_threads`: with target_subsample_in_reader, _take_rows copies the kept rows
of an anemoi target window one selected variable at a time, a chunk of rows at a time, on that
many threads. The arrays must be the same as with the option off (type, dtype, shape, strides and
bytes, NaN payloads included): sorted, shuffled, reversed, repeated, empty, one and all rows, the
rows of one time step, several chunks per time step, float32 and float64 cubes, Fortran-ordered,
strided and reversed views, and empty, negative and repeated variables. get_target_subset gives
the same arrays and random state, and the reader passes its option to _take_rows.
"""

import functools
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from weathergen.datasets import data_reader_anemoi
from weathergen.datasets.data_reader_anemoi import _TAKE_CHUNK, DataReaderAnemoi, _take_rows
from weathergen.datasets.data_reader_base import DataReaderBase, DTRange
from weathergen.datasets.multi_stream_data_sampler import collect_datasources

T0 = np.datetime64("2021-03-01T06:00", "ns")
HOUR = np.timedelta64(1, "h")
N_VAR, N_GRID = 13, 20_003
THREADS = [1, 2, 4]


@functools.cache
def _cube(n_time, dtype, view):
    rng = np.random.default_rng(0)
    cube = rng.standard_normal((n_time, N_VAR, N_GRID)).astype(dtype)
    special = np.array([np.nan, -np.nan, np.inf, -np.inf, -0.0], dtype=dtype)
    mask = rng.uniform(size=cube.shape) < 0.05
    cube[mask] = rng.choice(special, mask.sum())
    if dtype == np.float32:
        bits = cube.reshape(-1).view(np.uint32)
        payloads = np.array([0x7F800001, 0xFFC00001, 0x7FFFFFFF], dtype=np.uint32)
        bits[rng.choice(bits.size, 300, replace=False)] = rng.choice(payloads, 300)
    if view == "fortran":
        cube = np.asfortranarray(cube)
    elif view == "reversed_variables":
        cube = cube[:, ::-1]
    elif view == "strided_grid":
        cube = cube[:, :, ::2]
    elif view == "ensemble_axis":
        cube = np.stack((cube, -cube), axis=2)[:, :, 0]
    cube.flags.writeable = False
    return cube


def _rows(kind, n_time, n_grid):
    rng = np.random.default_rng(1)
    n = n_time * n_grid
    rows = {
        "sorted": lambda: np.sort(rng.choice(n, 2 * n // 3, replace=False)),
        "shuffled": lambda: rng.choice(n, 2 * n // 3, replace=False),
        "reversed": lambda: np.arange(n)[::-1],
        "repeated": lambda: np.sort(rng.integers(0, n, n // 4)),
        "empty": lambda: np.zeros(0, dtype=np.int64),
        "one": lambda: np.array([n - 1]),
        "all": lambda: np.arange(n),
        "last_step": lambda: (n_time - 1) * n_grid + rng.choice(n_grid, n_grid // 2, replace=False),
    }[kind]()
    rows.flags.writeable = False
    return rows


VAR_IDXS = {
    "geoinfos_and_targets": [[3, 0, 11], [1, 2, 4, 5, 7, 12, 9]],
    "no_lists": [],
    "empty_list": [[], [12]],
    "negative": [[-1, -13], [0]],
    "repeated": [[2, 2, 5], [5]],
    "int64_arrays": [np.array([3, 0, 11]), np.arange(N_VAR)[::-1]],
}


def _same(a, b):
    assert type(a) is type(b) and a.dtype == b.dtype, (type(a), type(b), a.dtype, b.dtype)
    assert a.shape == b.shape and a.strides == b.strides, (a.shape, b.shape, a.strides, b.strides)
    assert a.tobytes() == b.tobytes(), "bytes differ"


@pytest.mark.parametrize("variables", list(VAR_IDXS))
@pytest.mark.parametrize(
    "rows", ["sorted", "shuffled", "reversed", "repeated", "empty", "one", "all", "last_step"]
)
@pytest.mark.parametrize(
    "view", ["c", "fortran", "reversed_variables", "strided_grid", "ensemble_axis"]
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n_time", [1, 6])
def test_same_arrays(n_time, dtype, view, rows, variables):
    cube = _cube(n_time, dtype, view)
    rows = _rows(rows, n_time, cube.shape[2])
    var_idxs = VAR_IDXS[variables]
    expected = _take_rows(cube, rows, var_idxs)
    for threads in THREADS:
        got = _take_rows(cube, rows, var_idxs, threads)
        assert len(got) == len(expected)
        for a, b in zip(got, expected, strict=True):
            _same(a, b)


def test_chunks_of_a_time_step():
    # the boundaries of the chunks inside a time step and between time steps
    cube = _cube(6, np.float32, "c")
    n = 6 * N_GRID
    for rows in (np.arange(_TAKE_CHUNK - 1, n, 7), np.arange(N_GRID - 3, N_GRID + _TAKE_CHUNK + 3)):
        expected = _take_rows(cube, rows, [[4, 1], [0]])
        for threads in THREADS:
            for a, b in zip(_take_rows(cube, rows, [[4, 1], [0]], threads), expected, strict=True):
                _same(a, b)


@pytest.mark.parametrize("threads", [0] + THREADS)
def test_bad_variable_fails_as_before(threads):
    cube = _cube(1, np.float32, "c")
    with pytest.raises(IndexError):
        _take_rows(cube, np.arange(10), [[0], [N_VAR]], threads)
    # no rows: nothing is read, as before
    (out,) = _take_rows(cube, np.zeros(0, dtype=np.int64), [[N_VAR]], threads)
    assert out.shape == (0, 1)


class _Pool(ThreadPoolExecutor):
    parts = []

    def map(self, fn, parts):
        self.parts.append([len(p) for p in parts])
        return super().map(fn, parts)


def test_chunks_are_split_over_the_threads(monkeypatch):
    monkeypatch.setattr(data_reader_anemoi, "ThreadPoolExecutor", _Pool)
    _Pool.parts.clear()
    cube = _cube(6, np.float32, "c")
    num_chunks = 6 * -(-N_GRID // _TAKE_CHUNK)
    for threads in [0, 1, 2, 4]:
        _take_rows(cube, np.arange(6 * N_GRID), [[0, 1], [2]], threads)
    assert [len(p) for p in _Pool.parts] == [2, 4]
    assert all(sum(p) == num_chunks and min(p) > 0 for p in _Pool.parts)


class _Dataset:
    def __init__(self, cube):
        self.cube = cube
        self.dates = T0 + HOUR * np.arange(len(cube))

    def __getitem__(self, s):
        return self.cube[s][:, :, None, :]


def _reader(cube, stream_info, threads):
    rng = np.random.default_rng(1)
    reader = DataReaderAnemoi.__new__(DataReaderAnemoi)
    reader.ds = _Dataset(cube)
    reader.len = len(cube)
    reader.stream_info = stream_info
    reader._latlon = np.column_stack(
        (rng.uniform(-90, 90, N_GRID), rng.uniform(-180, 180, N_GRID))
    ).astype(np.float32)
    reader.geoinfo_idx = [3, 0, 11]
    reader.target_idx = [1, 2, 4, 5, 7, 12, 9]
    reader.mean = rng.standard_normal(N_VAR).astype(np.float32)
    reader.stdev = rng.uniform(0.5, 2.0, N_VAR).astype(np.float32)
    reader.mean_geoinfo = reader.mean[reader.geoinfo_idx]
    reader.stdev_geoinfo = reader.stdev[reader.geoinfo_idx]
    reader.target_subsample_in_reader = True
    reader.target_subset_take_threads = threads
    reader._get_dataset_idxs = lambda idx: (
        np.arange(len(cube)),
        DTRange(T0, T0 + len(cube) * HOUR),
    )
    return reader


STREAMS = {
    "subset": {"name": "ERA5", "max_num_targets": 100_000},
    "subset_shuffled": {"name": "ERA5", "max_num_targets": 100_000, "shuffle_target": True},
    "more_than_rows": {"name": "ERA5", "max_num_targets": 10**9},
}


@pytest.mark.parametrize("stream", list(STREAMS))
def test_get_target_subset_same_arrays_and_draw(stream, monkeypatch):
    calls = []
    chunks = data_reader_anemoi._take_rows_chunks
    monkeypatch.setattr(
        data_reader_anemoi,
        "_take_rows_chunks",
        lambda *args: calls.append(args[-1]) or chunks(*args),
    )
    cube = np.array(_cube(6, np.float32, "c"))
    results = []
    for threads in [0] + THREADS:
        rng = np.random.default_rng(42)
        rdata = collect_datasources([_reader(cube, STREAMS[stream], threads)], 0, "target", rng)
        results.append((rdata, rng.bit_generator.state, rng.integers(0, 2**62)))
    assert calls == (THREADS if stream != "more_than_rows" else [])
    off = results[0]
    for on in results[1:]:
        for name in ("coords", "geoinfos", "data", "datetimes"):
            _same(getattr(on[0], name), getattr(off[0], name))
        assert on[1] == off[1] and on[2] == off[2]


def test_option_is_off_by_default():
    assert DataReaderBase.target_subset_take_threads == 0
