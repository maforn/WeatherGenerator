"""`normalize_threads`: DataReaderBase normalizes the data (normalize_source_channels,
normalize_target_channels) and, with normalize_geoinfos_in_place, the geoinfos in place on
threads, each on a range of rows. The arrays must be the same, in place, with the same bytes as
on one thread: float32 values with NaN, inf, -0.0 and denormals, row- and column-major arrays,
strided views, 0 to 100,001 rows, a geoinfo channel with zero stdev. float64 statistics and
reader_torch_ops keep their paths, and read-only data fails as before.
"""

import numpy as np
import pytest

from weathergen.datasets import data_reader_base
from weathergen.datasets.data_reader_base import DataReaderBase
from weathergen.datasets.data_reader_obs import DataReaderObs

CALLS = ["normalize_source_channels", "normalize_target_channels", "normalize_geoinfos"]


def _reader(num_threads, stats_dtype=np.float32, torch_ops=False):
    reader = object.__new__(DataReaderObs)
    rng = np.random.default_rng(0)
    reader.source_idx, reader.target_idx = list(range(8)), list(range(8))[::-1]
    reader.mean = rng.standard_normal(8).astype(stats_dtype)
    reader.stdev = rng.uniform(0.5, 2.0, 8).astype(stats_dtype)
    reader.geoinfo_idx = list(range(6))
    reader.mean_geoinfo = rng.standard_normal(6).astype(stats_dtype)
    reader.stdev_geoinfo = rng.uniform(0.5, 2.0, 6).astype(stats_dtype)
    reader.stdev_geoinfo[1] = 0.0
    reader.normalize_geoinfos_in_place = True
    reader.reader_torch_ops = torch_ops
    reader.normalize_threads = num_threads
    return reader


def _array(call, num_rows, layout):
    num_cols = 6 if call == "normalize_geoinfos" else 8
    rng = np.random.default_rng(1)
    a = (rng.standard_normal((num_rows, 2 * num_cols)) * 3).astype(np.float32)
    special = np.array([np.nan, np.inf, -np.inf, -0.0, 1e-42, -1e-42], dtype=np.float32)
    mask = rng.uniform(size=a.shape) < 0.05
    a[mask] = rng.choice(special, mask.sum())
    if layout == "strided":
        return a[:, ::2]
    return np.asarray(a[:, :num_cols], order=layout)


def _normalized(reader, call, num_rows, layout):
    a = _array(call, num_rows, layout)
    out = getattr(reader, call)(a)
    assert out is a
    return out


def _same(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    equal = np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes()
    assert equal, "bytes differ"


def _calls_of_the_threads(monkeypatch):
    calls = []
    threads = data_reader_base._sub_div_threads
    monkeypatch.setattr(
        data_reader_base, "_sub_div_threads", lambda *args: calls.append(1) or threads(*args)
    )
    return calls


@pytest.mark.parametrize("threads", [2, 3, 4])
@pytest.mark.parametrize("layout", ["C", "F", "strided"])
@pytest.mark.parametrize("num_rows", [0, 1, 3, 1000, 100_001])
@pytest.mark.parametrize("call", CALLS)
def test_same_bytes(call, num_rows, layout, threads, monkeypatch):
    calls = _calls_of_the_threads(monkeypatch)
    expected = _normalized(_reader(0), call, num_rows, layout)
    assert not calls
    _same(_normalized(_reader(threads), call, num_rows, layout), expected)
    assert calls == [1]


@pytest.mark.parametrize(
    "threads, options",
    [(1, {}), (4, {"stats_dtype": np.float64}), (4, {"torch_ops": True})],
    ids=["one_thread", "float64_statistics", "reader_torch_ops"],
)
@pytest.mark.parametrize("call", CALLS)
def test_other_paths_keep_their_values(call, threads, options, monkeypatch):
    calls = _calls_of_the_threads(monkeypatch)
    expected = _normalized(_reader(0, **options), call, 1000, "C")
    _same(_normalized(_reader(threads, **options), call, 1000, "C"), expected)
    # reader_torch_ops covers only the data, so the geoinfos still take the threads
    assert len(calls) == (call == "normalize_geoinfos" and "torch_ops" in options)


@pytest.mark.parametrize("call", CALLS)
def test_read_only_data_fails_as_before(call):
    for threads in (0, 4):
        a = _array(call, 1000, "C")
        a.flags.writeable = False
        with pytest.raises(ValueError):
            getattr(_reader(threads), call)(a)


def test_option_is_off_by_default():
    assert DataReaderBase.normalize_threads == 0
