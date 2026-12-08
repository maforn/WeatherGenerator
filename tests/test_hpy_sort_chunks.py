"""`hpy_sort_chunks`: with hpy_sort_key and as many hpy_ang2pix_threads as hpy_sort_threads, the
threads compute the cell ids and group the points by cell chunk by chunk, then sort each range of
cells (hpy_cell_splits).

The point order and the counts must be the same arrays as without, on random points, a regular
grid, the same pixels every hour (equal keys in many chunks), the poles and the date line, one
cell, fewer points than threads, at HEALPix levels 0 to 6, with chunks of the default size and
small ones (many chunks, some empty); and the tokens of TokenizerMasking must be the same. Other
options, HEALPix 7, float64 and numpy coordinates and no points keep the default path.
"""

import types

import numpy as np
import pytest
import torch

from weathergen.common.io import IOReaderData
from weathergen.datasets import tokenizer_utils
from weathergen.datasets.tokenizer_masking import TokenizerMasking
from weathergen.datasets.tokenizer_utils import hpy_cell_splits
from weathergen.train.utils import TRAIN

rng = np.random.default_rng(0)
lat, lon = np.meshgrid(np.linspace(-90, 90, 181), np.linspace(-180, 180, 361), indexing="ij")
pixels = np.stack([rng.uniform(-60, 60, 20_000), rng.uniform(-135, -15, 20_000)], 1)
CASES = {
    "random": np.stack([rng.uniform(-90, 90, 100_001), rng.uniform(-180, 180, 100_001)], 1),
    "grid": np.stack([lat.ravel(), lon.ravel()], 1),
    "same_pixels_every_hour": np.concatenate([pixels[rng.uniform(size=20_000) < 0.95]] * 6),
    "one_cell": np.stack([rng.uniform(10, 10.5, 1000), rng.uniform(20, 20.5, 1000)], 1),
    "edges": np.array([[90, 0], [90.5, 0], [-90, 0], [0, -180], [0, 180]]),
    "two": np.array([[10, 20], [-30, 40]]),
}


def _same(got, expected):
    for a, b in zip(got, expected, strict=True):
        assert a.dtype == b.dtype and np.array_equal(a, b)


def _splits(coords, hl, threads, sort_chunks):
    return hpy_cell_splits(coords, hl, True, threads, threads, sort_chunks)


def _calls_of_the_chunks(monkeypatch):
    calls = []
    chunks = tokenizer_utils._hpy_cell_splits_chunks
    monkeypatch.setattr(
        tokenizer_utils, "_hpy_cell_splits_chunks", lambda *args: calls.append(1) or chunks(*args)
    )
    return calls


@pytest.mark.parametrize("chunk_points", [2**10, tokenizer_utils.CHUNK_POINTS])
@pytest.mark.parametrize("threads", [2, 3, 4])
@pytest.mark.parametrize("case", CASES)
def test_same_order_and_counts(case, threads, chunk_points, monkeypatch):
    monkeypatch.setattr(tokenizer_utils, "CHUNK_POINTS", chunk_points)
    calls = _calls_of_the_chunks(monkeypatch)
    coords = torch.tensor(CASES[case], dtype=torch.float32)
    _same(_splits(coords, 5, threads, True), _splits(coords, 5, threads, False))
    assert calls == [1]


@pytest.mark.parametrize("hl", [0, 1, 3, 6])
def test_same_order_and_counts_at_other_levels(hl, monkeypatch):
    monkeypatch.setattr(tokenizer_utils, "CHUNK_POINTS", 2**12)
    coords = torch.tensor(CASES["same_pixels_every_hour"], dtype=torch.float32)
    _same(_splits(coords, hl, 4, True), _splits(coords, hl, 4, False))


def test_nan_coordinates_fail_as_before():
    coords = torch.tensor(CASES["random"], dtype=torch.float32)
    coords[5] = torch.nan
    for sort_chunks in (False, True):
        with pytest.raises(ValueError):
            _splits(coords, 5, 4, sort_chunks)


@pytest.mark.parametrize(
    "args",
    [
        dict(hl=5, sort_key=False, ang2pix_threads=4, sort_threads=4),
        dict(hl=5, sort_key=True, ang2pix_threads=2, sort_threads=4),
        dict(hl=5, sort_key=True, ang2pix_threads=1, sort_threads=1),
        dict(hl=7, sort_key=True, ang2pix_threads=4, sort_threads=4),
    ],
    ids=["no_sort_key", "other_ang2pix_threads", "one_thread", "healpix_7"],
)
def test_other_options_keep_the_default(args, monkeypatch):
    calls = _calls_of_the_chunks(monkeypatch)
    coords = torch.tensor(CASES["random"], dtype=torch.float32)
    _same(hpy_cell_splits(coords, **args, sort_chunks=True), hpy_cell_splits(coords, **args))
    assert not calls


@pytest.mark.parametrize(
    "coords",
    [
        torch.tensor(CASES["random"], dtype=torch.float64),
        CASES["random"].astype(np.float32),
        torch.zeros((0, 2)),
    ],
    ids=["float64", "numpy", "no_points"],
)
def test_other_coordinates_keep_the_default(coords, monkeypatch):
    calls = _calls_of_the_chunks(monkeypatch)
    _same(_splits(coords, 5, 4, True), _splits(coords, 5, 4, False))
    assert not calls


def _tokens(stream_info, rdata, pad_tokens, **options):
    masker = types.SimpleNamespace(stage=TRAIN)
    tokenizer = TokenizerMasking(3, masker, hpy_sort_key=True, **options)
    (tokens,) = tokenizer.get_tokens_windows(stream_info, [rdata], pad_tokens)
    return tokens


@pytest.mark.parametrize("pad_tokens", [True, False])
@pytest.mark.parametrize("spacetime", [False, True])
def test_tokens_are_the_same(spacetime, pad_tokens, monkeypatch):
    monkeypatch.setattr(tokenizer_utils, "CHUNK_POINTS", 2**12)
    calls = _calls_of_the_chunks(monkeypatch)
    coords = CASES["same_pixels_every_hour"].astype(np.float32)
    hours = np.repeat(np.arange(6), len(coords) // 6)
    times = np.datetime64("2021-03-01T06:00", "ns") + hours * np.timedelta64(1, "h")
    rdata = IOReaderData(coords, np.zeros((len(coords), 0)), np.zeros((len(coords), 1)), times)
    stream_info = {"token_size": 64, "tokenize_spacetime": spacetime}
    threads = {"hpy_ang2pix_threads": 4, "hpy_sort_threads": 4}
    expected = _tokens(stream_info, rdata, pad_tokens, **threads)
    got = _tokens(stream_info, rdata, pad_tokens, hpy_sort_chunks=True, **threads)
    for cells_got, cells_expected in zip(got[0], expected[0], strict=True):
        assert len(cells_got) == len(cells_expected)
        for a, b in zip(cells_got, cells_expected, strict=True):
            assert a.dtype == b.dtype and torch.equal(a, b)
    assert got[1] == expected[1]
    assert len(calls) == (6 if spacetime else 1)


def test_option_is_off_by_default():
    masker = types.SimpleNamespace(stage=TRAIN)
    assert TokenizerMasking(3, masker).hpy_sort_chunks is False
