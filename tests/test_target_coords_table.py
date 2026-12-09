"""`target_coords_table`: the target local coordinates of all points of an anemoi target grid are
computed once, and each target window takes the rows of its points. The coordinates must be the
same bytes as from get_target_coords_local: ERA5-sized windows at HEALPix 5 through
TokenizerMasking.get_target_coords and StreamData, windows of any length with repeated points, and
the fallback for points off the grid, other dtypes and other column counts. Only anemoi streams
with targets get a table.
"""

import copy
import types

import numpy as np
import pytest
import torch

from weathergen.common.io import IOReaderData
from weathergen.datasets.data_reader_anemoi import DataReaderAnemoi
from weathergen.datasets.data_reader_obs import DataReaderObs
from weathergen.datasets.multi_stream_data_sampler import MultiStreamDataSampler, _Stream
from weathergen.datasets.stream_data import StreamData
from weathergen.datasets.tokenizer_masking import TokenizerMasking
from weathergen.datasets.tokenizer_utils import (
    _target_coords_from_table,
    get_target_coords_local,
    hpy_cell_splits,
)
from weathergen.train.utils import TRAIN

HL, NUM_GRID, NUM_GEO, STEPS = 5, 542_080, 9, 6
NUM_CELLS = 12 * 4**HL
T0 = np.datetime64("2021-03-01T06:00", "ns")
HOUR = np.timedelta64(1, "h")
TIME_WIN = (T0, T0 + STEPS * HOUR)


def _grid():
    """The size of ERA5's N320 grid: 640 Gaussian latitudes, points per row ~ cos(lat), lat and lon
    float32 as DataReaderAnemoi keeps them"""
    lat = np.degrees(np.arcsin(np.polynomial.legendre.leggauss(640)[0]))
    per_row = np.round(NUM_GRID / np.cos(np.radians(lat)).sum() * np.cos(np.radians(lat)))
    per_row = np.maximum(18, per_row).astype(int)
    per_row[np.argmax(per_row)] += NUM_GRID - per_row.sum()
    lon = np.concatenate([360.0 * np.arange(n) / n - 180.0 for n in per_row])
    return np.column_stack((np.repeat(lat, per_row), lon)).astype(np.float32)


@pytest.fixture(scope="module")
def tokenizers():
    masker = types.SimpleNamespace(stage=TRAIN, reset_rng=lambda rng: None)
    off, on = TokenizerMasking(HL, masker), TokenizerMasking(HL, masker)
    grid = _grid()
    on.add_target_coords_table("ERA5", grid, NUM_GEO)
    return off, on, grid


def _window(grid, seed):
    """max_num_targets rows of STEPS steps of the grid, drawn as ReaderData.shuffle does"""
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(STEPS * NUM_GRID, NUM_GRID, replace=False))
    geoinfos = rng.standard_normal((NUM_GRID, NUM_GEO)).astype(np.float32)
    data = rng.standard_normal((NUM_GRID, 3)).astype(np.float32)
    times = T0 + HOUR * (rows // NUM_GRID)
    return IOReaderData(grid[rows % NUM_GRID], geoinfos, data, times)


def _same(a, b):
    assert type(a) is type(b)
    if isinstance(a, list | tuple):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            _same(x, y)
        return
    if a is None:
        return
    if isinstance(a, torch.Tensor):
        a, b = a.contiguous().numpy(), b.contiguous().numpy()
    assert a.dtype == b.dtype and a.shape == b.shape
    # compared outside the assert: pytest would otherwise diff the bytes
    equal = np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes()
    assert equal, "bytes differ"


@pytest.mark.parametrize("seed", [0, 1])
def test_era5_windows_same_target_coords(tokenizers, seed):
    off, on, grid = tokenizers
    rdata = _window(grid, seed)
    stream_info = {"name": "ERA5", "token_size": 512, "stream_id": 3}
    (token_data,) = off.get_tokens_windows(stream_info, [rdata], False)
    rng = np.random.default_rng(seed)
    for cell_mask in (np.ones(NUM_CELLS, dtype=bool), rng.uniform(size=NUM_CELLS) < 0.5):
        args = (stream_info, rdata, token_data, TIME_WIN, cell_mask)
        coords_off, coords_on = off.get_target_coords(*args), on.get_target_coords(*args)
        _same(coords_off, coords_on)
        stream_data = [StreamData(0, 1, 1, NUM_CELLS) for _ in range(2)]
        for sd, coords in zip(stream_data, (coords_off, coords_on), strict=True):
            sd.add_target_coords(TRAIN, 0, *coords, False)
        _same(stream_data[0].target_coords, stream_data[1].target_coords)


def _packed(grid, idxs, seed=0):
    """points of the grid ordered by cell, as the tokenizer passes them, with geoinfos and times"""
    coords = torch.from_numpy(grid[idxs])
    order, counts = hpy_cell_splits(coords, HL)
    rng = np.random.default_rng(seed)
    geoinfos = torch.from_numpy(rng.standard_normal((len(idxs), NUM_GEO)).astype(np.float32))
    times = torch.from_numpy(rng.uniform(0, 1.5, (len(idxs), 5)).astype(np.float32))
    counts = torch.from_numpy(counts).to(torch.int32)
    return coords[torch.from_numpy(order)], counts, geoinfos, times


def _both(tok, coords, counts, geoinfos, times):
    args = (
        3,
        HL,
        counts,
        coords,
        geoinfos,
        times,
        tok.hpy_verts_rots_target,
        tok.hpy_verts_local_target,
        tok.hpy_nctrs_target,
    )
    table = tok.target_coords_tables["ERA5"]
    return get_target_coords_local(*args), get_target_coords_local(*args, coords_table=table)


@pytest.mark.parametrize("num", [1, 2, 3, 17, 4095, 4097, 65_537])
def test_windows_of_any_length_with_repeated_points(tokenizers, num):
    _, on, grid = tokenizers
    rng = np.random.default_rng(num)
    # num points out of num // 2 + 1 grid points: about half are repeats
    idxs = rng.choice(NUM_GRID, num // 2 + 1, replace=False)[rng.integers(0, num // 2 + 1, num)]
    expected, got = _both(on, *_packed(grid, idxs))
    _same(expected, got)


def test_the_tokenizer_uses_the_table(tokenizers):
    off, on, grid = tokenizers
    keys, rows = on.target_coords_tables["ERA5"]
    rows = rows.clone()
    rows[:, 15:] += 1.0
    poisoned = copy.copy(on)
    poisoned.target_coords_tables = {"ERA5": (keys, rows)}
    rdata = _window(grid, 2)
    stream_info = {"name": "ERA5", "token_size": 512, "stream_id": 3}
    (token_data,) = off.get_tokens_windows(stream_info, [rdata], False)
    args = (stream_info, rdata, token_data, TIME_WIN, np.ones(NUM_CELLS, dtype=bool))
    expected, got = off.get_target_coords(*args)[2], poisoned.get_target_coords(*args)[2]
    assert torch.equal(got[:, 15:], expected[:, 15:] + 1.0)
    _same(got[:, :15], expected[:, :15])


def test_geoinfos_up_to_the_sin_cos_columns(tokenizers):
    """columns 95-98 are written last, so with 89 or more geoinfos they replace some of them"""
    _, on, grid = tokenizers
    grid = grid[::97]
    for num_geo in (88, 89, 90):
        tok = copy.copy(on)
        tok.target_coords_tables = {}
        tok.add_target_coords_table("ERA5", grid, num_geo)
        coords, counts, _, times = _packed(grid, np.arange(len(grid)))
        geoinfos = torch.rand(len(grid), num_geo)
        expected, got = _both(tok, coords, counts, geoinfos, times)
        _same(expected, got)


def _off_grid(coords):
    """one point next to a grid point, one north of all (the largest key)"""
    coords = coords.clone()
    coords[5, 1] = torch.nextafter(coords[5, 1], torch.tensor(180.0))
    coords[-1, 0] = 90.0
    return coords


@pytest.mark.parametrize(
    "change",
    [
        lambda c, n, g, t: (_off_grid(c), n, g, t),
        lambda c, n, g, t: (c.double(), n, g, t),
        lambda c, n, g, t: (c, n, g[:, :3], t),
        lambda c, n, g, t: (c[:0], n * 0, g[:0], t[:0]),
    ],
    ids=["point_off_the_grid", "float64_coords", "other_geoinfo_count", "no_points"],
)
def test_falls_back_to_the_computation(tokenizers, change):
    _, on, grid = tokenizers
    coords, counts, geoinfos, times = change(*_packed(grid, np.arange(1000, 9000)))
    table = on.target_coords_tables["ERA5"]
    assert _target_coords_from_table(table, 3, coords, geoinfos, times) is None
    if coords.dtype == torch.float64:
        return  # get_target_coords_local takes float32 coordinates only
    expected, got = _both(on, coords, counts, geoinfos, times)
    _same(expected, got)


def _reader(cls, num_geo, has_data=True, step=97):
    reader = cls.__new__(cls)
    reader.len = int(has_data)
    if has_data:  # a file without data in the stage has no grid (init_empty)
        reader._latlon = _grid()[::step]
        reader.geoinfo_idx = list(range(num_geo))
    return reader


def test_sampler_builds_tables_for_anemoi_targets_only():
    built = []
    sampler = MultiStreamDataSampler.__new__(MultiStreamDataSampler)
    sampler._stage = TRAIN
    sampler.tokenizer = types.SimpleNamespace(
        add_target_coords_table=lambda name, grid, num_geo: built.append((name, len(grid), num_geo))
    )
    targets = {"train_target_channels": ["t"]}
    sampler.streams_datasets = {
        "ERA5": _Stream(targets, [_reader(DataReaderAnemoi, 4)]),
        "ERA5_in": _Stream({"forcing": True, **targets}, [_reader(DataReaderAnemoi, 2)]),
        "no_targets": _Stream({"train_target_channels": []}, [_reader(DataReaderAnemoi, 2)]),
        "SYNOP": _Stream(targets, [_reader(DataReaderObs, 2)]),
        "ERA5_first_file_empty": _Stream(
            targets,
            [
                _reader(DataReaderAnemoi, 3, False),
                _reader(DataReaderAnemoi, 3),
                _reader(DataReaderAnemoi, 3, step=89),
            ],
        ),
        "ERA5_no_data": _Stream(targets, [_reader(DataReaderAnemoi, 3, False)]),
    }
    sampler._add_target_coords_tables()
    num = len(_grid()[::97])
    assert built == [("ERA5", num, 4), ("ERA5_first_file_empty", num, 3)]


def test_grid_points_with_nan_are_left_out(tokenizers):
    _, on, grid = tokenizers
    grid = grid[::97].copy()
    grid[7] = np.nan
    tok = copy.copy(on)
    tok.target_coords_tables = {}
    tok.add_target_coords_table("ERA5", grid, NUM_GEO)
    assert len(tok.target_coords_tables["ERA5"][0]) == len(grid) - 1
    expected, got = _both(tok, *_packed(grid, np.delete(np.arange(len(grid)), 7)))
    _same(expected, got)


def test_option_is_off_by_default():
    masker = types.SimpleNamespace(stage=TRAIN)
    assert TokenizerMasking(HL, masker).target_coords_tables == {}
