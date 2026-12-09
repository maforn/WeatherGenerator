"""`hpy_splits_masked`: hpy_splits places the points sorted by healpix cell into their token slots
with one boolean mask, and without padding splits them with no buffer (_hpy_splits_masked).

The tokens must be the same as without the option: per cell a list of as many tensors, each with
the same dtype, shape, strides, storage offset and values, views of one buffer of the same size,
and the same lengths, for token sizes 1 to 1536, with and without padding, offsets 0 and 7, one
point, no points, many points at one place, the other hpy options and the four windows of the
real sizes. The sorted points are not changed, and the option reaches hpy_splits from the
sampler's config.
"""

import types

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from weathergen.common.io import IOReaderData
from weathergen.datasets import tokenizer_utils
from weathergen.datasets.multi_stream_data_sampler import MultiStreamDataSampler
from weathergen.datasets.tokenizer_masking import TokenizerMasking
from weathergen.datasets.tokenizer_utils import hpy_splits
from weathergen.train.utils import TRAIN

rng = np.random.default_rng(0)
lat, lon = np.meshgrid(np.linspace(-90, 90, 91), np.linspace(-180, 180, 181), indexing="ij")
pixels = np.stack([rng.uniform(-60, 60, 3000), rng.uniform(-60, 60, 3000)], 1)
CASES = {
    "random": np.stack([rng.uniform(-90, 90, 20_001), rng.uniform(-180, 180, 20_001)], 1),
    "grid": np.stack([lat.ravel(), lon.ravel()], 1),
    "same_pixels_every_hour": np.concatenate([pixels] * 6),
    "duplicates_in_one_cell": np.concatenate([[[10.0, 20.0]] * 3100, [[-30.0, 40.0]] * 3]),
    "one_point": np.array([[10.0, 20.0]]),
}
OPTIONS = {
    "default": {},
    "sort_key": dict(sort_key=True),
    "sort_chunks": dict(sort_key=True, ang2pix_threads=4, sort_threads=4, sort_chunks=True),
}


def _layout(t):
    return t.dtype, t.shape, t.stride(), t.storage_offset(), t.untyped_storage().nbytes()


def _buffers(cells):
    return {t.untyped_storage().data_ptr() for tokens in cells for t in tokens}


def _same(got, expected):
    (cells_got, lens_got), (cells_expected, lens_expected) = got, expected
    assert type(cells_got) is list and len(cells_got) == len(cells_expected)
    for tokens_got, tokens_expected in zip(cells_got, cells_expected, strict=True):
        assert type(tokens_got) is list and len(tokens_got) == len(tokens_expected)
        for a, b in zip(tokens_got, tokens_expected, strict=True):
            assert _layout(a) == _layout(b) and torch.equal(a, b)
    assert len(_buffers(cells_got)) == len(_buffers(cells_expected))
    assert lens_got == lens_expected
    assert all(type(lens) is list for lens in lens_got)
    assert all(type(n) is int for lens in lens_got for n in lens)


def _both(coords, token_size, pad_tokens, offset_step=0, **options):
    coords = torch.tensor(coords, dtype=torch.float32)
    args = (coords, 5, token_size, pad_tokens, offset_step)
    return hpy_splits(*args, **options, splits_masked=True), hpy_splits(*args, **options)


@pytest.mark.parametrize("offset_step", [0, 7])
@pytest.mark.parametrize("pad_tokens", [True, False])
@pytest.mark.parametrize("token_size", [1, 3, 20, 256, 1536])
@pytest.mark.parametrize("case", CASES)
def test_same_tokens(case, token_size, pad_tokens, offset_step):
    _same(*_both(CASES[case], token_size, pad_tokens, offset_step))


@pytest.mark.parametrize("pad_tokens", [True, False])
@pytest.mark.parametrize("options", OPTIONS)
@pytest.mark.parametrize("case", CASES)
def test_same_tokens_with_the_hpy_options(case, options, pad_tokens):
    _same(*_both(CASES[case], 20, pad_tokens, 7, **OPTIONS[options]))


@pytest.mark.parametrize("pad_tokens", [True, False])
def test_no_points(pad_tokens):
    got, expected = _both(np.zeros((0, 2)), 20, pad_tokens)
    _same(got, expected)
    assert got == ([[]] * 12 * 4**5, [[]] * 12 * 4**5)


def _era5_grid():
    lat, lon = np.meshgrid(
        np.linspace(-89.8, 89.8, 640), np.linspace(-180, 180, 847, endpoint=False), indexing="ij"
    )
    return np.stack([lat.ravel(), lon.ravel()], 1)


def _geo():
    # the same 1,096,628 pixels every hour for 6 hours
    pixels = np.stack([rng.uniform(-75, 75, 1_096_628), rng.uniform(-75, 75, 1_096_628)], 1)
    return np.tile(pixels, (6, 1))


def _iasi():
    return np.stack([rng.uniform(-90, 90, 829_920), rng.uniform(-180, 180, 829_920)], 1)


def _era5_target():
    # 542,080 points of 6 hourly grids, in time order
    rows = np.sort(rng.choice(6 * 542_080, 542_080, replace=False))
    return np.tile(_era5_grid(), (6, 1))[rows]


# name: (points, token_size, pad_tokens) as in the high-res config
WINDOWS = {
    "geo": (_geo, 1536, True),
    "era5_in": (_era5_grid, 20, True),
    "iasi": (_iasi, 256, True),
    "era5_target": (_era5_target, 512, False),
}


@pytest.mark.parametrize("window", WINDOWS)
def test_same_tokens_at_the_real_sizes(window):
    points, token_size, pad_tokens = WINDOWS[window]
    coords = points()
    assert len(coords) == {"geo": 6_579_768, "iasi": 829_920}.get(window, 542_080)
    _same(*_both(coords, token_size, pad_tokens, **OPTIONS["sort_chunks"]))


@pytest.mark.parametrize("pad_tokens", [True, False])
def test_the_sorted_points_are_not_changed(pad_tokens, monkeypatch):
    idxs_ord = np.argsort(rng.integers(0, 12 * 4**5, 5000))
    counts = np.bincount(rng.integers(0, 12 * 4**5, 5000), minlength=12 * 4**5)
    kept = idxs_ord.copy(), counts.copy()
    monkeypatch.setattr(tokenizer_utils, "hpy_cell_splits", lambda *args: (idxs_ord, counts))
    for _ in range(2):
        hpy_splits(None, 5, 20, pad_tokens, 7, splits_masked=True)
    assert np.array_equal(idxs_ord, kept[0]) and np.array_equal(counts, kept[1])


def _calls_of_the_masked_splits(monkeypatch):
    calls = []
    masked = tokenizer_utils._hpy_splits_masked
    monkeypatch.setattr(
        tokenizer_utils, "_hpy_splits_masked", lambda *args: calls.append(1) or masked(*args)
    )
    return calls


def _two_hours():
    coords = CASES["same_pixels_every_hour"][:6000].astype(np.float32)
    hours = np.repeat([0, 1], 3000) * np.timedelta64(1, "h")
    times = np.datetime64("2021-03-01T06:00", "ns") + hours
    return IOReaderData(coords, np.zeros((len(coords), 0)), np.zeros((len(coords), 1)), times)


def _tokens(tokenizer, spacetime, pad_tokens):
    stream_info = {"token_size": 64, "tokenize_spacetime": spacetime}
    (tokens,) = tokenizer.get_tokens_windows(stream_info, [_two_hours()], pad_tokens)
    return tokens


@pytest.mark.parametrize("coords_only", [False, True])
@pytest.mark.parametrize("pad_tokens", [True, False])
@pytest.mark.parametrize("spacetime", [False, True])
def test_tokenizer_tokens_are_the_same(spacetime, pad_tokens, coords_only, monkeypatch):
    calls = _calls_of_the_masked_splits(monkeypatch)
    masker = types.SimpleNamespace(stage=TRAIN)
    options = dict(hpy_sort_key=True, tokenize_spacetime_coords_only=coords_only)
    expected = _tokens(TokenizerMasking(3, masker, **options), spacetime, pad_tokens)
    assert not calls
    tokenizer = TokenizerMasking(3, masker, hpy_splits_masked=True, **options)
    _same(_tokens(tokenizer, spacetime, pad_tokens), expected)
    assert len(calls) == (2 if spacetime else 1)


@pytest.mark.parametrize("flag", [None, False, True])
def test_the_sampler_passes_the_flag_to_hpy_splits(flag, monkeypatch):
    cf = {"with_mixed_precision": False, "streams": {}, "rank": 0, "world_size": 1}
    cf |= {"data_loading": {}, "healpix_level": 3}
    if flag is not None:
        cf["hpy_splits_masked"] = flag
    sampler = MultiStreamDataSampler.__new__(MultiStreamDataSampler)
    # the small config stops __init__ at the forecast config, after the tokenizer is built
    with pytest.raises(ValueError, match="not an OmegaConf config"):
        sampler.__init__(OmegaConf.create(cf), {}, TRAIN)
    assert sampler.tokenizer.hpy_splits_masked is bool(flag)
    calls = _calls_of_the_masked_splits(monkeypatch)
    _tokens(sampler.tokenizer, True, True)
    assert len(calls) == (2 if flag else 0)


def test_option_is_off_by_default():
    masker = types.SimpleNamespace(stage=TRAIN)
    assert TokenizerMasking(3, masker).hpy_splits_masked is False
