# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""`target_subsample_in_reader`: an anemoi target with max_num_targets keeps only the subsampled
rows while reading. collect_datasources must return the same arrays (values with NaN, dtypes,
shapes, row-major order) and leave the random generator in the same state as without the option:
sorted and shuffled subsets, fewer rows than the subset, no subset, NaN geoinfos, no target
channels, a missing date, and an anemoi subclass with its own _get (keeps the default path).
The reader keeps the rows itself only when the subset drops some.
"""

import numpy as np
import pytest
from anemoi.datasets.data import MissingDateError

from weathergen.datasets import data_reader_anemoi
from weathergen.datasets.data_reader_anemoi import DataReaderAnemoi, _take_rows, _take_var_axis
from weathergen.datasets.data_reader_base import DTRange, ReaderData, shuffle_idxs
from weathergen.datasets.multi_stream_data_sampler import collect_datasources

T0 = np.datetime64("2021-03-01T06:00", "ns")
HOUR = np.timedelta64(1, "h")
N_VAR, N_GRID = 13, 5_003


class _Dataset:
    def __init__(self, cube, missing=False):
        self.cube, self.missing = cube, missing
        self.dates = T0 + HOUR * np.arange(len(cube))

    def __getitem__(self, s):
        if self.missing:
            raise MissingDateError("missing")
        return self.cube[s][:, :, None, :]


def _reader(cube, stream_info, cls=DataReaderAnemoi, missing=False, target_idx=None, flag=False):
    rng = np.random.default_rng(1)
    reader = cls.__new__(cls)
    reader.ds = _Dataset(cube, missing)
    reader.len = len(cube)
    reader.stream_info = stream_info
    reader._latlon = np.column_stack(
        (rng.uniform(-90, 90, N_GRID), rng.uniform(-180, 180, N_GRID))
    ).astype(np.float32)
    reader.geoinfo_idx = [3, 0, 11]
    reader.target_idx = [1, 2, 4, 5, 7, 12, 9] if target_idx is None else target_idx
    reader.mean = rng.standard_normal(N_VAR).astype(np.float32)
    reader.stdev = rng.uniform(0.5, 2.0, N_VAR).astype(np.float32)
    reader.mean_geoinfo = reader.mean[reader.geoinfo_idx]
    reader.stdev_geoinfo = reader.stdev[reader.geoinfo_idx]
    reader.target_subsample_in_reader = flag
    n_time = len(cube)
    reader._get_dataset_idxs = lambda idx: (
        np.arange(n_time),
        DTRange(T0, T0 + n_time * HOUR),
    )
    return reader


def _cube(n_time=6, seed=0):
    rng = np.random.default_rng(seed)
    cube = rng.standard_normal((n_time, N_VAR, N_GRID)).astype(np.float32)
    cube[rng.uniform(size=cube.shape) < 0.05] = np.nan
    return cube


def _same(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape, (a.dtype, b.dtype, a.shape, b.shape)
    assert a.flags.c_contiguous == b.flags.c_contiguous
    if a.dtype.kind == "M":
        assert np.array_equal(a, b)
    else:
        assert np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes()


def _collect(cube, stream_info, flag, **kwargs):
    reader = _reader(cube, stream_info, flag=flag, **kwargs)
    rng = np.random.default_rng(42)
    out = collect_datasources([reader], 0, "target", rng)
    return out, rng.bit_generator.state, rng.integers(0, 2**62)


STREAMS = {
    "subset": {"name": "ERA5", "max_num_targets": 4_000},
    "subset_shuffled": {"name": "ERA5", "max_num_targets": 4_000, "shuffle_target": True},
    "shuffle_only": {"name": "ERA5", "shuffle_target": True},
    "more_than_rows": {"name": "ERA5", "max_num_targets": 10**9},
    "all_rows_of_one_step": {"name": "ERA5", "max_num_targets": N_GRID},
    "no_subset": {"name": "ERA5"},
}


@pytest.mark.parametrize("stream", list(STREAMS))
@pytest.mark.parametrize("n_time", [1, 6])
@pytest.mark.parametrize("target_idx", [None, [], [12, 0]])
def test_collect_datasources_same_arrays_and_draw(stream, n_time, target_idx):
    cube = _cube(n_time)
    off = _collect(cube, STREAMS[stream], False, target_idx=target_idx)
    on = _collect(cube, STREAMS[stream], True, target_idx=target_idx)
    for name in ("coords", "geoinfos", "data", "datetimes"):
        _same(getattr(off[0], name), getattr(on[0], name))
    assert off[1] == on[1] and off[2] == on[2]
    if stream == "subset":
        assert len(on[0].coords) < 4_000  # NaN geoinfos were dropped after the subset


def test_missing_date_draws_nothing():
    cube = _cube()
    off = _collect(cube, STREAMS["subset"], False, missing=True)
    on = _collect(cube, STREAMS["subset"], True, missing=True)
    assert len(on[0].coords) == 0 and off[1] == on[1]


@pytest.mark.parametrize("flag", [False, True])
def test_reader_without_dataset_draws_nothing(flag):
    reader = _reader(_cube(), STREAMS["subset"], flag=flag)
    reader.ds, reader.len = None, 0
    del reader._latlon  # init_empty leaves it unset
    rng = np.random.default_rng(42)
    rdata = collect_datasources([reader], 0, "target", rng)
    assert len(rdata.coords) == 0
    assert rng.bit_generator.state == np.random.default_rng(42).bit_generator.state


class _OwnGet(DataReaderAnemoi):
    def _get(self, idx, channels_idx):
        return DataReaderAnemoi._get(self, idx, channels_idx)


class _OwnGetTarget(DataReaderAnemoi):
    def get_target(self, idx):
        rdata = DataReaderAnemoi.get_target(self, idx)
        rdata.data = np.clip(rdata.data, -1.0, 1.0)
        return rdata


@pytest.mark.parametrize("cls", [_OwnGet, _OwnGetTarget])
def test_subclass_with_own_get_keeps_the_default(cls):
    cube = _cube()
    off = _collect(cube, STREAMS["subset"], False, cls=cls)
    on = _collect(cube, STREAMS["subset"], True, cls=cls)
    for name in ("coords", "geoinfos", "data", "datetimes"):
        _same(getattr(off[0], name), getattr(on[0], name))
    assert off[1] == on[1]


@pytest.mark.parametrize("flag", [False, True])
def test_grid_that_does_not_match_the_data_fails(flag):
    reader = _reader(_cube(), STREAMS["subset"], flag=flag)
    reader._latlon = reader._latlon[:-1]
    with pytest.raises(AssertionError, match="same length"):
        collect_datasources([reader], 0, "target", np.random.default_rng(42))


@pytest.mark.parametrize(
    "stream, reader_keeps_rows",
    [("subset", True), ("subset_shuffled", True), ("shuffle_only", False)]
    + [("more_than_rows", False), ("all_rows_of_one_step", False), ("no_subset", False)],
)
def test_reader_keeps_rows_only_when_some_are_dropped(stream, reader_keeps_rows, monkeypatch):
    calls = []
    take_rows = data_reader_anemoi._take_rows
    monkeypatch.setattr(
        data_reader_anemoi, "_take_rows", lambda *args: calls.append(1) or take_rows(*args)
    )
    _collect(_cube(1), STREAMS[stream], True)
    assert bool(calls) == reader_keeps_rows


def _rows_kept_before(rng, shuffle, num_subset, num_datapoints):
    """the draw of ReaderData.shuffle as it was before it called shuffle_idxs"""
    if num_subset < 0 and shuffle is False:
        return np.arange(num_datapoints)
    if (num_datapoints == 0) or (num_datapoints < num_subset and shuffle is False):
        return np.arange(num_datapoints)
    if num_subset == -1 and shuffle is True:
        num_subset = num_datapoints
    num_subset = min(num_subset, num_datapoints)
    idxs_subset = rng.choice(num_datapoints, num_subset, replace=False)
    return idxs_subset if shuffle else np.sort(idxs_subset)


@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("num_subset", [-1, 0, 1, 3, 10, 20, 50])
@pytest.mark.parametrize("num_datapoints", [0, 20])
def test_shuffle_keeps_its_draw(shuffle, num_subset, num_datapoints):
    rd = ReaderData(
        coords=np.arange(2 * num_datapoints, dtype=np.float32).reshape(num_datapoints, 2),
        geoinfos=np.zeros((num_datapoints, 0), dtype=np.float32),
        data=np.arange(num_datapoints, dtype=np.float32)[:, None],
        datetimes=np.full(num_datapoints, T0),
    )
    rngs = [np.random.default_rng(7) for _ in range(3)]
    kept = rd.shuffle(rngs[0], shuffle, num_subset).data[:, 0].astype(np.int64)
    rows = shuffle_idxs(rngs[1], shuffle, num_subset, num_datapoints)
    expected = _rows_kept_before(rngs[2], shuffle, num_subset, num_datapoints)
    assert np.array_equal(kept, expected)
    assert np.array_equal(np.arange(num_datapoints) if rows is None else rows, expected)
    assert rngs[0].bit_generator.state == rngs[1].bit_generator.state == rngs[2].bit_generator.state


@pytest.mark.parametrize("sort", [True, False])
def test_take_rows(sort):
    cube = _cube()
    rng = np.random.default_rng(3)
    rows = rng.choice(cube.shape[0] * N_GRID, 3_000, replace=False)
    rows = np.sort(rows) if sort else rows
    var_idxs = [[3, 0, 11], [1, 2, 4], [], [12]]
    for got, v in zip(_take_rows(cube, rows, var_idxs), var_idxs, strict=True):
        _same(_take_var_axis(cube, v)[rows], got)
