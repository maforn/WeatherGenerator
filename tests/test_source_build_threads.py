# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""`source_build_threads`: the direct build of the source tokens on threads, over ranges of rows
aligned to the vector width. Synthetic windows shaped like the streams are tokenized as in the
sampler with source_direct_build, and the tokens and tokens per cell must have the same dtype,
shape and bytes with and without threads: ranges of 4096 rows (many ranges on small windows) and
of the default 32768 rows, NaN masking both ways, float64 fields, strided arrays, random cell
masks. With more than one torch thread the build stays serial.
"""

import types

import numpy as np
import pytest
import torch

from weathergen.common.io import IOReaderData
from weathergen.datasets import tokenizer_utils
from weathergen.datasets.tokenizer_masking import TokenizerMasking
from weathergen.datasets.tokenizer_utils import _row_ranges, get_source_coords_local
from weathergen.datasets.utils import healpix_verts_rots
from weathergen.train.utils import TRAIN

HL = 3
NUM_CELLS = 12 * 4**HL
T0 = np.datetime64("2021-03-01T06:00", "ns")
HOUR = np.timedelta64(1, "h")
TIME_WIN = (T0, T0 + 6 * HOUR)


@pytest.fixture(autouse=True)
def one_torch_thread():
    """as in the workers: the threaded build runs only with one torch thread"""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def _same(a, b):
    """Same dtype, shape and bytes (NaN payloads and signed zeros included)."""
    assert a.dtype == b.dtype and a.shape == b.shape
    # compared outside the assert: pytest would otherwise diff the bytes
    equal = a.contiguous().numpy().tobytes() == b.contiguous().numpy().tobytes()
    assert equal, "bytes differ"


def _channels(rng, num, num_ch, dtype=np.float32):
    data = (rng.standard_normal((num, num_ch)) * 2).astype(dtype)
    data[rng.uniform(size=data.shape) < 0.05] = np.nan
    data[rng.uniform(size=data.shape) < 0.01] = -0.0
    return data


def _geo(rng, num_pixels=4000, hours=6, num_ch=8, num_geo=6):
    """Dense, the same pixels every hour, one time per hour."""
    lat, lon = rng.uniform(-60, 60, num_pixels), rng.uniform(-135, -15, num_pixels)
    coords, times = [], []
    for h in range(hours):
        keep = rng.uniform(size=num_pixels) < 0.95
        coords.append(np.stack([lat[keep], lon[keep]], 1))
        times.append(np.full(keep.sum(), T0 + h * HOUR))
    coords = np.concatenate(coords).astype(np.float32)
    geoinfos = rng.standard_normal((len(coords), num_geo)).astype(np.float32)
    data = _channels(rng, len(coords), num_ch)
    return IOReaderData(coords, geoinfos, data, np.concatenate(times))


def _iasi(rng, num=3000, num_ch=40, num_geo=4, data_dtype=np.float32):
    """Sparse (padding-heavy tokens), many channels, a time per point."""
    coords = np.stack([rng.uniform(-80, 80, num), rng.uniform(-180, 180, num)], 1)
    seconds = np.sort(rng.integers(0, 6 * 3600 * 10**9, num)).astype("timedelta64[ns]")
    geoinfos = rng.standard_normal((num, num_geo)).astype(np.float32)
    data = _channels(rng, num, num_ch, data_dtype)
    return IOReaderData(coords.astype(np.float32), geoinfos, data, T0 + seconds)


def _era5_in(rng, num_grid=6000, steps=2, num_ch=10, num_geo=3):
    """Gridded, the same grid at every step (tokenize_spacetime), float64 geoinfos."""
    z = rng.uniform(-1, 1, num_grid)
    grid = np.stack([np.rad2deg(np.arcsin(z)), rng.uniform(-180, 180, num_grid)], 1)
    coords = np.tile(grid, (steps, 1)).astype(np.float32)
    times = np.repeat(T0 + 3 * HOUR * np.arange(steps), num_grid)
    geoinfos = rng.standard_normal((len(coords), num_geo)).astype(np.float64)
    return IOReaderData(coords, geoinfos, _channels(rng, len(coords), num_ch), times)


def _strided(rng):
    """Arrays that are views of one block of rows."""
    rdata = _geo(rng)
    block = np.concatenate([rdata.coords, rdata.geoinfos, rdata.data], 1)
    return IOReaderData(block[:, :2], block[:, 2:8], block[:, 8:], rdata.datetimes)


WINDOWS = {
    # name: (window, token_size, tokenize_spacetime)
    "geo": (_geo, 64, False),
    "geo_small_tokens": (_geo, 16, False),
    "iasi_padding_heavy": (_iasi, 32, False),
    "iasi_float64_data": (lambda rng: _iasi(rng, data_dtype=np.float64), 32, False),
    "era5_in_spacetime": (_era5_in, 8, True),
    "strided_views": (_strided, 48, False),
    "few_rows": (lambda rng: _iasi(rng, num=40), 4, False),
}


def _source(stream_info, rdata, cell_mask, **options):
    masker = types.SimpleNamespace(stage=TRAIN, reset_rng=lambda rng: None)
    tokenizer = TokenizerMasking(HL, masker, source_direct_build=True, **options)
    (token_data,) = tokenizer.get_tokens_windows(stream_info, [rdata], True)
    return tokenizer.get_source(stream_info, rdata, token_data, TIME_WIN, cell_mask)


def _check(make, token_size, spacetime, nan_to_num):
    rdata = make(np.random.default_rng(0))
    stream_info = {"name": "stream", "token_size": token_size, "stream_id": 5}
    stream_info |= {"tokenize_spacetime": spacetime, "train_source_channels": ["ch"]}
    rng = np.random.default_rng(1)
    num_rows = 0
    for cell_mask in (np.ones(NUM_CELLS, dtype=bool), rng.uniform(size=NUM_CELLS) < 0.4):
        options = {"source_nan_to_num": nan_to_num}
        serial = _source(stream_info, rdata, cell_mask, **options)
        threads = _source(stream_info, rdata, cell_mask, source_build_threads=4, **options)
        for a, b in zip(serial, threads, strict=True):
            _same(a, b)
        num_rows = max(num_rows, serial[0].shape[0] * serial[0].shape[1])
    return num_rows


@pytest.mark.parametrize("nan_to_num", [False, True])
@pytest.mark.parametrize("window", list(WINDOWS))
def test_tokens_are_the_same_on_ranges_of_4096_rows(window, nan_to_num, monkeypatch):
    monkeypatch.setattr(tokenizer_utils, "SOURCE_RANGE_ROWS", 4096)
    num_rows = _check(*WINDOWS[window], nan_to_num)
    assert window == "few_rows" or num_rows > 3 * 4096 + 1  # several ranges and a remainder


def test_tokens_are_the_same_on_ranges_of_the_default_size():
    num_rows = _check(lambda rng: _geo(rng, num_pixels=30_000), 256, False, True)
    assert num_rows > 3 * tokenizer_utils.SOURCE_RANGE_ROWS + 1


@pytest.mark.parametrize("num_rows", [0, 1, 32767, 32768, 32769, 3 * 32768 + 5, 10**7 + 3])
def test_ranges_start_at_multiples_of_4096_and_cover_the_rows(num_rows):
    """what the exactness of elementwise ops on ranges rests on (no x86 kernel here depends on
    the position, so the token tests cannot show it)"""
    starts, ends = _row_ranges(num_rows)
    assert starts[0] == 0 and ends[-1] == num_rows and starts[1:] == ends[:-1]
    assert all(a % 4096 == 0 for a in starts)
    lens = [b - a for a, b in zip(starts, ends, strict=True)]
    assert len(lens) == 1 or min(lens) >= tokenizer_utils.SOURCE_RANGE_ROWS


@pytest.mark.parametrize("num_rows", [1, 4095, 4096, 4097, 3 * 4096 + 5])
def test_local_coordinates_by_range(num_rows, monkeypatch):
    monkeypatch.setattr(tokenizer_utils, "SOURCE_RANGE_ROWS", 4096)
    rng = np.random.default_rng(num_rows)
    coords = torch.from_numpy(
        np.stack([rng.uniform(-90, 90, num_rows), rng.uniform(-180, 180, num_rows)], 1)
    ).to(torch.float32)
    points_per_cell = torch.from_numpy(rng.multinomial(num_rows, np.ones(NUM_CELLS) / NUM_CELLS))
    points_per_cell = points_per_cell.to(torch.int32)
    rots = healpix_verts_rots(HL, 0.5, 0.5)[1].to(torch.float32)
    expected = get_source_coords_local(coords, rots, points_per_cell)
    parts = [
        get_source_coords_local(coords[a:b], rots, points_per_cell, (a, b))
        for a, b in zip(*_row_ranges(num_rows), strict=True)
    ]
    _same(expected, torch.cat(parts))


def _calls_of_the_threaded_build(monkeypatch):
    calls = []
    threads = tokenizer_utils._source_tokens_threads
    monkeypatch.setattr(
        tokenizer_utils,
        "_source_tokens_threads",
        lambda *args: calls.append(1) or threads(*args),
    )
    return calls


def test_the_threads_are_used(monkeypatch):
    calls = _calls_of_the_threaded_build(monkeypatch)
    _check(*WINDOWS["geo"], True)
    assert len(calls) == 2  # one per cell mask


def test_more_torch_threads_keep_the_serial_build(monkeypatch):
    calls = _calls_of_the_threaded_build(monkeypatch)
    num_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        _check(*WINDOWS["geo"], True)
    finally:
        torch.set_num_threads(num_threads)
    assert not calls


def test_option_is_off_by_default():
    masker = types.SimpleNamespace(stage=TRAIN)
    assert TokenizerMasking(HL, masker).source_build_threads == 0
