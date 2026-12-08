# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""`nan_filter_by_column`: the NaN filter of the readers' rows checks the geoinfos one column at a
time. The same rows and bytes for float32 and float64, 0 to 9 geoinfos, 0 to 1000 rows, NaN in
the coordinates or in any geoinfo column, inf kept, every row NaN, datapoints without values,
with and without skip_all_valid_filter_copy (the same views); the flag skips any() over the rows,
and collect_datasources passes the reader's flag.
"""

import numpy as np
import pytest

from weathergen.datasets.data_reader_base import ReaderData
from weathergen.datasets.multi_stream_data_sampler import collect_datasources

T0 = np.datetime64("2021-03-01T00:00", "ns")
FIELDS = ("coords", "geoinfos", "data", "datetimes")


def _rdata(num_rows, num_geoinfos, dtype, nans="none", with_values=True):
    rng = np.random.default_rng(num_rows * 10 + num_geoinfos)
    coords = rng.uniform(-90, 90, (num_rows, 2)).astype(dtype)
    geoinfos = rng.standard_normal((num_rows, num_geoinfos)).astype(dtype)
    data = rng.standard_normal((num_rows if with_values else 0, 3)).astype(dtype)
    if nans == "coords":
        coords[::3, 0] = coords[1::5, 1] = np.nan
    elif nans == "geoinfos":
        for k in range(num_geoinfos):
            geoinfos[k :: num_geoinfos + 1, k] = np.nan
    elif nans == "inf":
        coords[::2, 1] = np.inf
        geoinfos[1::2] = -np.inf
    elif nans == "all":
        geoinfos[:] = coords[:, 1:] = np.nan
    datetimes = T0 + np.arange(num_rows) * np.timedelta64(1, "s")
    return ReaderData(coords, geoinfos, data, datetimes)


def _same(off, on, rdata):
    for name in FIELDS:
        a, b, before = getattr(off, name), getattr(on, name), getattr(rdata, name)
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
        assert np.shares_memory(a, before) == np.shares_memory(b, before)


@pytest.mark.parametrize("skip_copy", [False, True], ids=["copy", "skip_copy"])
@pytest.mark.parametrize("with_values", [True, False], ids=["values", "points"])
@pytest.mark.parametrize("nans", ["none", "coords", "geoinfos", "inf", "all"])
@pytest.mark.parametrize("num_geoinfos", [0, 1, 2, 6, 9])
@pytest.mark.parametrize("num_rows", [0, 1, 7, 1000])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_same_rows(dtype, num_rows, num_geoinfos, nans, with_values, skip_copy):
    rdata = _rdata(num_rows, num_geoinfos, dtype, nans, with_values)
    off = rdata.remove_nan_coords_and_geoinfos(skip_copy)
    on = rdata.remove_nan_coords_and_geoinfos(skip_copy, nan_filter_by_column=True)
    _same(off, on, rdata)


def test_each_geoinfo_column_is_checked():
    rdata = _rdata(10, 6, np.float32)
    # row k has a NaN in geoinfo k, row 7 in its longitude
    rdata.geoinfos[np.arange(6), np.arange(6)] = np.nan
    rdata.coords[7, 1] = np.nan
    on = rdata.remove_nan_coords_and_geoinfos(nan_filter_by_column=True)
    assert on.datetimes.tolist() == rdata.datetimes[[6, 8, 9]].tolist()


class _Geoinfos(np.ndarray):  # noqa: TID251
    """records the any() calls on its NaN mask"""

    anys = []

    def any(self, *args, **kwargs):
        _Geoinfos.anys.append(kwargs.get("axis", args[0] if args else None))
        return super().any(*args, **kwargs)


@pytest.mark.parametrize("flag", [False, True])
def test_the_columns_replace_any(flag):
    rdata = _rdata(100, 6, np.float32, "geoinfos")
    rdata.geoinfos = rdata.geoinfos.view(_Geoinfos)
    _Geoinfos.anys.clear()
    rdata.remove_nan_coords_and_geoinfos(nan_filter_by_column=flag)
    assert _Geoinfos.anys == ([] if flag else [1])


class _Reader:
    """a reader in collect_datasources, with the flag set as the sampler does"""

    skip_all_valid_filter_copy = nan_filter_any_first = False

    def __init__(self, nan_filter_by_column):
        self.nan_filter_by_column = nan_filter_by_column
        self.stream_info = {"name": "S"}

    def get_source(self, idx):
        return _rdata(1000, 6, np.float32, "geoinfos")

    def normalize_source_channels(self, data):
        return data

    def normalize_geoinfos(self, geoinfos):
        return geoinfos


def test_collect_datasources_passes_the_flag(monkeypatch):
    flags, remove = [], ReaderData.remove_nan_coords_and_geoinfos

    def spy(self, skip_all_valid_filter_copy=False, nan_filter_by_column=False, *args):
        flags.append(nan_filter_by_column)
        return remove(self, skip_all_valid_filter_copy, nan_filter_by_column, *args)

    monkeypatch.setattr(ReaderData, "remove_nan_coords_and_geoinfos", spy)
    off, on = (
        collect_datasources([_Reader(flag)], 0, "source", np.random.default_rng(0))
        for flag in (False, True)
    )
    assert flags == [False, True]
    assert all(getattr(off, f).tobytes() == getattr(on, f).tobytes() for f in FIELDS)
    assert len(on.datetimes) < 1000
