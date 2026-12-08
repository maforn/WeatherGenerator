# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""`nan_filter_any_first`: the NaN filter of the readers' rows first looks for any NaN with one
min per array, and without one keeps every row without a NaN mask of each row. The same rows,
bytes, strides and views as without it for float32 and float64, 0 to 9 geoinfos, 0 to 1000 rows,
separate arrays and columns of one Fortran-ordered block, NaN in either coordinate, in any
geoinfo column or only in the data, NaN payloads (quiet, signalling, negative), inf kept, every
row NaN, datapoints without values, with and without skip_all_valid_filter_copy and
nan_filter_by_column. One NaN is found at every position; without NaN the flag checks only the
two minima, and collect_datasources passes the reader's flag.
"""

import numpy as np
import pytest

from weathergen.datasets.data_reader_base import ReaderData
from weathergen.datasets.multi_stream_data_sampler import collect_datasources

T0 = np.datetime64("2021-03-01T00:00", "ns")
FIELDS = ("coords", "geoinfos", "data", "datetimes")
# quiet, signalling, negative quiet, all bits set
PAYLOADS = {
    np.float32: (np.uint32, [0x7FC00000, 0x7F800001, 0xFFC00000, 0xFFFFFFFF]),
    np.float64: (
        np.uint64,
        [0x7FF8000000000000, 0x7FF0000000000001, 0xFFF8000000000000, 0xFFFFFFFFFFFFFFFF],
    ),
}


def _rdata(num_rows, num_geoinfos, dtype, nans="none", with_values=True, block=False):
    rng = np.random.default_rng(num_rows * 10 + num_geoinfos)
    columns = rng.uniform(-90, 90, (num_rows, 2 + num_geoinfos)).astype(dtype)
    if block:
        # columns of one Fortran-ordered block, as the obs reader gives them
        columns = np.asfortranarray(columns)
        coords, geoinfos = columns[:, :2], columns[:, 2:]
    else:
        coords, geoinfos = columns[:, :2].copy(), columns[:, 2:].copy()
    data = rng.standard_normal((num_rows if with_values else 0, 3)).astype(dtype)
    if nans == "lat":
        coords[::3, 0] = np.nan
    elif nans == "lon":
        coords[1::5, 1] = np.nan
    elif nans == "geoinfos":
        for k in range(num_geoinfos):
            geoinfos[k :: num_geoinfos + 1, k] = np.nan
    elif nans == "payloads":
        uint, bits = PAYLOADS[dtype]
        for i, b in enumerate(bits):
            coords.view(uint)[3 * i :: 17, i % 2] = b
            if num_geoinfos > 0:
                geoinfos.view(uint)[3 * i + 1 :: 13, i % num_geoinfos] = b
    elif nans == "data":
        data[::2] = np.nan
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
        assert a.dtype == b.dtype and a.shape == b.shape and a.strides == b.strides
        assert a.tobytes() == b.tobytes()
        assert np.shares_memory(a, before) == np.shares_memory(b, before)


@pytest.mark.parametrize("skip_copy", [False, True], ids=["copy", "skip_copy"])
@pytest.mark.parametrize("with_values", [True, False], ids=["values", "points"])
@pytest.mark.parametrize("block", [False, True], ids=["arrays", "block"])
@pytest.mark.parametrize(
    "nans", ["none", "lat", "lon", "geoinfos", "payloads", "data", "inf", "all"]
)
@pytest.mark.parametrize("num_geoinfos", [0, 1, 6, 9])
@pytest.mark.parametrize("num_rows", [0, 1, 7, 1000])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_same_rows(dtype, num_rows, num_geoinfos, nans, block, with_values, skip_copy):
    rdata = _rdata(num_rows, num_geoinfos, dtype, nans, with_values, block)
    off = rdata.remove_nan_coords_and_geoinfos(skip_copy)
    for by_column in (False, True):
        on = rdata.remove_nan_coords_and_geoinfos(skip_copy, by_column, nan_filter_any_first=True)
        _same(off, on, rdata)


@pytest.mark.parametrize("block", [False, True], ids=["arrays", "block"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_one_nan_is_found_at_every_position(dtype, block):
    uint, bits = PAYLOADS[dtype]
    for name, width in (("coords", 2), ("geoinfos", 3)):
        for b in bits:
            for row in range(300):
                for col in range(width):
                    rdata = _rdata(300, 3, dtype, block=block)
                    getattr(rdata, name).view(uint)[row, col] = b
                    on = rdata.remove_nan_coords_and_geoinfos(nan_filter_any_first=True)
                    assert len(on.datetimes) == 299 and rdata.datetimes[row] not in on.datetimes


@pytest.mark.parametrize("nans", ["none", "lat", "geoinfos"])
def test_without_nan_only_the_minima_are_checked(monkeypatch, nans):
    rdata = _rdata(100, 6, np.float32, nans)
    ndims, isnan = [], np.isnan
    monkeypatch.setattr(np, "isnan", lambda a: ndims.append(np.ndim(a)) or isnan(a))
    rdata.remove_nan_coords_and_geoinfos(nan_filter_any_first=False)
    assert ndims == [2, 2]
    ndims.clear()
    rdata.remove_nan_coords_and_geoinfos(nan_filter_any_first=True)
    # the min of coords (and of geoinfos), then the masks of each row only after a NaN
    assert ndims == {"none": [0, 0], "lat": [0, 2, 2], "geoinfos": [0, 0, 2, 2]}[nans]


class _Reader:
    """a reader in collect_datasources, with the flag set as the sampler does"""

    skip_all_valid_filter_copy = nan_filter_by_column = False

    def __init__(self, nan_filter_any_first, nans):
        self.nan_filter_any_first = nan_filter_any_first
        self.nans = nans
        self.stream_info = {"name": "S"}

    def get_source(self, idx):
        return _rdata(1000, 6, np.float32, self.nans)

    def normalize_source_channels(self, data):
        return data

    def normalize_geoinfos(self, geoinfos):
        return geoinfos


@pytest.mark.parametrize("nans", ["none", "geoinfos"])
def test_collect_datasources_passes_the_flag(monkeypatch, nans):
    flags, remove = [], ReaderData.remove_nan_coords_and_geoinfos

    def spy(self, skip_copy=False, by_column=False, nan_filter_any_first=False):
        flags.append(nan_filter_any_first)
        return remove(self, skip_copy, by_column, nan_filter_any_first)

    monkeypatch.setattr(ReaderData, "remove_nan_coords_and_geoinfos", spy)
    off, on = (
        collect_datasources([_Reader(flag, nans)], 0, "source", np.random.default_rng(0))
        for flag in (False, True)
    )
    assert flags == [False, True]
    assert all(getattr(off, f).tobytes() == getattr(on, f).tobytes() for f in FIELDS)
    assert (len(on.datetimes) < 1000) == (nans == "geoinfos")
