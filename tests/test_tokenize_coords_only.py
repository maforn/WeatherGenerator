# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""`tokenize_coords_only`: space-time tokenization selects only the coordinates per time step.

tokenize_space only reads the coordinates, so the tokens must be the same as without the option,
for padded and unpadded tokens, several time steps, points without values (no data rows), and
through TokenizerMasking.get_tokens_windows with and without the other tokenizer options.
"""

import types

import numpy as np
import pytest
import torch

from weathergen.common.io import IOReaderData
from weathergen.datasets import tokenizer_utils
from weathergen.datasets.tokenizer_masking import TokenizerMasking
from weathergen.datasets.tokenizer_utils import tokenize_spacetime
from weathergen.train.utils import TRAIN

T0 = np.datetime64("2021-03-01T00:00", "ns")
HOUR = np.timedelta64(1, "h")

# the other tokenizer options of the port stack (config/optimizations.yml)
STACK = dict(
    target_requested_fields_only=True,
    masked_counts_bincount=True,
    fast_time_encoding=True,
    skip_train_inverse_indices=True,
    source_direct_build=True,
)


def _rdata(num_points=3000, num_steps=3, num_geo=3, num_ch=7, with_values=True, seed=0):
    """A gridded window: the same points at every time step, as ERA5_in (anemoi_operan)."""
    rng = np.random.default_rng(seed)
    z = rng.uniform(-1, 1, num_points)
    lat = np.rad2deg(np.arcsin(z))
    lon = rng.uniform(-180, 180, num_points)
    coords = np.tile(np.stack([lat, lon], axis=1), (num_steps, 1)).astype(np.float32)
    n = len(coords)
    data = rng.standard_normal((n, num_ch)).astype(np.float32)
    data[rng.uniform(size=data.shape) < 0.05] = np.nan
    return IOReaderData(
        coords=torch.from_numpy(coords),
        geoinfos=torch.from_numpy(rng.standard_normal((n, num_geo)).astype(np.float32)),
        data=torch.from_numpy(data) if with_values else torch.zeros((0, num_ch)),
        datetimes=np.repeat(T0 + HOUR * np.arange(num_steps), num_points),
    )


def _same_tokens(a, b):
    """Same per-cell token index tensors (dtype, shape, values) and lengths."""
    (idxs_a, lens_a), (idxs_b, lens_b) = a, b
    assert len(idxs_a) == len(idxs_b) and len(lens_a) == len(lens_b)
    for cell_a, cell_b in zip(idxs_a, idxs_b, strict=True):
        assert len(cell_a) == len(cell_b)
        for tok_a, tok_b in zip(cell_a, cell_b, strict=True):
            assert tok_a.dtype == tok_b.dtype and torch.equal(tok_a, tok_b)
    for len_a, len_b in zip(lens_a, lens_b, strict=True):
        assert list(len_a) == list(len_b)


@pytest.mark.parametrize("with_values", [True, False], ids=["values", "no_values"])
@pytest.mark.parametrize("pad_tokens", [True, False], ids=["padded", "unpadded"])
@pytest.mark.parametrize("hl", [1, 3])
@pytest.mark.parametrize("num_steps", [1, 4])
def test_spacetime_tokens_are_identical(num_steps, hl, pad_tokens, with_values):
    rdata = _rdata(num_steps=num_steps, with_values=with_values)
    off = tokenize_spacetime(rdata, 16, hl, pad_tokens)
    on = tokenize_spacetime(rdata, 16, hl, pad_tokens, coords_only=True)
    _same_tokens(off, on)


def test_irregular_time_steps():
    """Time steps with different points and unsorted datetimes."""
    rng = np.random.default_rng(5)
    parts = [_rdata(num_points=n, num_steps=1, seed=s) for s, n in enumerate((500, 1700, 900))]
    order = rng.permutation(sum(len(p.datetimes) for p in parts))
    rdata = IOReaderData(
        coords=torch.cat([p.coords for p in parts])[order],
        geoinfos=torch.cat([p.geoinfos for p in parts])[order],
        data=torch.cat([p.data for p in parts])[order],
        datetimes=np.concatenate([p.datetimes + i * HOUR for i, p in enumerate(parts)])[order],
    )
    for pad_tokens in (True, False):
        off = tokenize_spacetime(rdata, 8, 2, pad_tokens)
        on = tokenize_spacetime(rdata, 8, 2, pad_tokens, coords_only=True)
        _same_tokens(off, on)


def test_option_skips_the_copies(monkeypatch):
    """With the option, no per-step IOReaderData (copies of geoinfos and data) is built."""

    def fail(*args, **kwargs):
        raise AssertionError("tokenize_space called")

    rdata = _rdata(num_steps=2)
    expected = tokenize_spacetime(rdata, 16, 2, True)
    monkeypatch.setattr(tokenizer_utils, "tokenize_space", fail)
    _same_tokens(expected, tokenize_spacetime(rdata, 16, 2, True, coords_only=True))


def _tokenizer(on, stack):
    masker = types.SimpleNamespace(stage=TRAIN, reset_rng=lambda rng: None)
    return TokenizerMasking(2, masker, tokenize_coords_only=on, **(STACK if stack else {}))


@pytest.mark.parametrize("stack", [False, True], ids=["tokenizer", "tokenizer_stack"])
@pytest.mark.parametrize("spacetime", [False, True], ids=["space", "spacetime"])
def test_tokens_windows_are_identical(spacetime, stack):
    stream_info = {"token_size": 16, "tokenize_spacetime": spacetime}
    data = [_rdata(num_steps=3), _rdata(num_points=0, num_steps=1), _rdata(num_steps=2, seed=4)]
    for pad_tokens in (True, False):
        off = _tokenizer(False, stack).get_tokens_windows(stream_info, data, pad_tokens)
        on = _tokenizer(True, stack).get_tokens_windows(stream_info, data, pad_tokens)
        assert len(off) == len(on)
        for a, b in zip(off, on, strict=True):
            if a == (None, None):
                assert b == (None, None)
            else:
                _same_tokens(a, b)


def test_tokenizer_uses_the_option(monkeypatch):
    """TokenizerMasking passes the option on for space-time streams only."""
    calls = []
    tokenize_space = tokenizer_utils.tokenize_space

    def recorded(*args, **kwargs):
        calls.append(1)
        return tokenize_space(*args, **kwargs)

    # tokenize_spacetime calls tokenize_space through the module
    monkeypatch.setattr(tokenizer_utils, "tokenize_space", recorded)
    stream_info = {"token_size": 16, "tokenize_spacetime": True}
    _tokenizer(True, False).get_tokens_windows(stream_info, [_rdata(num_steps=3)], True)
    assert calls == []
    _tokenizer(False, False).get_tokens_windows(stream_info, [_rdata(num_steps=3)], True)
    assert len(calls) == 3


def test_option_is_off_by_default():
    masker = types.SimpleNamespace(stage=TRAIN)
    assert TokenizerMasking(2, masker).tokenize_coords_only is False
