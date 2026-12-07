"""`target_subsample_in_reader`: an anemoi target with max_num_targets keeps only the subsampled
rows while reading. collect_datasources must return the same arrays (values with NaN, dtypes,
shapes, row-major order) and leave the random generator in the same state as without the option:
sorted and shuffled subsets, fewer rows than the subset, no subset, NaN geoinfos, no target
channels, a missing date, and an anemoi subclass with its own _get (keeps the default path).
"""

import types

import numpy as np
import pytest
from anemoi.datasets.data import MissingDateError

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


class _OwnGet(DataReaderAnemoi):
    def _get(self, idx, channels_idx):
        return DataReaderAnemoi._get(self, idx, channels_idx)


def test_subclass_with_own_get_keeps_the_default():
    cube = _cube()
    off = _collect(cube, STREAMS["subset"], False, cls=_OwnGet)
    on = _collect(cube, STREAMS["subset"], True, cls=_OwnGet)
    for name in ("coords", "geoinfos", "data", "datetimes"):
        _same(getattr(off[0], name), getattr(on[0], name))
    assert off[1] == on[1]


@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("num_subset", [-1, 0, 1, 3, 10, 20, 50])
def test_shuffle_idxs_matches_shuffle(shuffle, num_subset):
    rd = ReaderData(
        coords=np.arange(40, dtype=np.float32).reshape(20, 2),
        geoinfos=np.zeros((20, 0), dtype=np.float32),
        data=np.arange(20, dtype=np.float32)[:, None],
        datetimes=np.full(20, T0),
    )
    rng_a, rng_b = np.random.default_rng(7), np.random.default_rng(7)
    kept = rd.shuffle(rng_a, shuffle, num_subset).data[:, 0].astype(np.int64)
    rows = shuffle_idxs(rng_b, shuffle, num_subset, 20)
    assert np.array_equal(kept, np.arange(20) if rows is None else rows)
    assert rng_a.bit_generator.state == rng_b.bit_generator.state


@pytest.mark.parametrize("sort", [True, False])
def test_take_rows(sort):
    cube = _cube()
    rng = types.SimpleNamespace(gen=np.random.default_rng(3))
    rows = rng.gen.choice(cube.shape[0] * N_GRID, 3_000, replace=False)
    rows = np.sort(rows) if sort else rows
    var_idxs = [[3, 0, 11], [1, 2, 4], [], [12]]
    for got, v in zip(_take_rows(cube, rows, var_idxs), var_idxs, strict=True):
        _same(_take_var_axis(cube, v)[rows], got)
