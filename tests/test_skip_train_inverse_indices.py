# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""`skip_train_inverse_indices`: no inverse point order for the targets in training.

Synthetic target windows are tokenized as in the sampler (without padding), then
TokenizerMasking.get_target_coords and get_target_values run with the option off and on, in
training and in validation, and their outputs go into StreamData as the sampler puts them. In
validation every output must be the same; in training only the inverse order may be missing,
and StreamData must hold the same tensors.
"""

import types

import numpy as np
import pytest
import torch

from weathergen.common.io import IOReaderData
from weathergen.datasets.stream_data import StreamData
from weathergen.datasets.tokenizer_masking import TokenizerMasking
from weathergen.train.utils import TRAIN, VAL

HL = 3
NUM_CELLS = 12 * 4**HL
T0 = np.datetime64("2021-03-01T06:00", "ns")
HOUR = np.timedelta64(1, "h")
TIME_WIN = (T0, T0 + 6 * HOUR)


def _same(a, b):
    """Same type, dtype, shape and bytes, for tensors, numpy arrays, lists and None."""
    assert type(a) is type(b)
    if a is None:
        return
    if isinstance(a, list | tuple):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            _same(x, y)
        return
    if isinstance(a, bool | int | float | str):
        assert a == b
        return
    if isinstance(a, torch.Tensor):
        a, b = a.detach().contiguous().numpy(), b.detach().contiguous().numpy()
    assert a.dtype == b.dtype and a.shape == b.shape
    # compared outside the assert: pytest would otherwise diff the bytes
    equal = np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes()
    assert equal, "bytes differ"


def _era5(rng, num_grid=4000, steps=2, num_ch=6, num_geo=2, subsample=5000):
    """Gridded, the same grid at every step, subsampled as with max_num_targets."""
    z = rng.uniform(-1, 1, num_grid)
    grid = np.stack([np.rad2deg(np.arcsin(z)), rng.uniform(-180, 180, num_grid)], 1)
    coords = np.tile(grid, (steps, 1)).astype(np.float32)
    times = np.repeat(T0 + 3 * HOUR * np.arange(steps), num_grid)
    keep = np.sort(rng.choice(len(coords), subsample, replace=False))
    data = rng.standard_normal((len(coords), num_ch)).astype(np.float32)
    data[rng.uniform(size=data.shape) < 0.03] = np.nan
    geoinfos = rng.standard_normal((len(coords), num_geo)).astype(np.float32)
    return IOReaderData(coords[keep], geoinfos[keep], data[keep], times[keep])


def _obs(rng, num=2000, num_ch=12, num_geo=3):
    """Sparse, a time per point."""
    coords = np.stack([rng.uniform(-80, 80, num), rng.uniform(-180, 180, num)], 1)
    seconds = np.sort(rng.integers(0, 6 * 3600 * 10**9, num)).astype("timedelta64[ns]")
    data = rng.standard_normal((num, num_ch)).astype(np.float32)
    geoinfos = rng.standard_normal((num, num_geo)).astype(np.float32)
    return IOReaderData(coords.astype(np.float32), geoinfos, data, T0 + seconds)


def _without_values(rng):
    """Target points of inference without targets: data has no rows."""
    rdata = _era5(rng)
    rdata.data = rdata.data[:0]
    return rdata


WINDOWS = {
    "era5": (_era5, 64),
    "era5_small_tokens": (_era5, 7),
    "obs": (_obs, 16),
    "without_values": (_without_values, 64),
}


def _cell_masks(populated):
    rng = np.random.default_rng(3)
    return {
        "all": np.ones(NUM_CELLS, dtype=bool),
        "random": rng.uniform(size=NUM_CELLS) < 0.4,
        "none": np.zeros(NUM_CELLS, dtype=bool),
        "only_empty_cells": ~populated,
        "torch_float": torch.from_numpy((rng.uniform(size=NUM_CELLS) < 0.5).astype(np.float32)),
    }


def _tokenizer(skip, stage, **options):
    masker = types.SimpleNamespace(stage=stage, reset_rng=lambda rng: None)
    return TokenizerMasking(HL, masker, skip_train_inverse_indices=skip, **options)


def _setup(window):
    make, token_size = WINDOWS[window]
    rdata = make(np.random.default_rng(0))
    stream_info = {"name": window, "token_size": token_size, "stream_id": 4}
    (token_data,) = _tokenizer(False, TRAIN).get_tokens_windows(stream_info, [rdata], False)
    populated = np.array([len(lens) > 0 for lens in token_data[1]])
    return rdata, stream_info, token_data, populated


def _stream_data(stage, coords, values):
    """StreamData filled as MultiStreamDataSampler._build_stream_data_output does."""
    stream_data = StreamData(0, 1, 1, NUM_CELLS)
    stream_data.add_target_coords(stage, 0, *coords, False)
    (tt_cells, tt_t, tt_c, idxs_inv) = values
    stream_data.add_target_values(stage, 0, tt_cells, tt_c, tt_t, idxs_inv, False)
    return stream_data


TARGET_FIELDS = [
    "target_coords",
    "target_coords_lens",
    "target_coords_raw",
    "target_times_raw",
    "target_tokens",
    "idxs_inv",
    "target_is_spoof",
]


# target_requested_fields_only (fork PR #8) and masked_counts_bincount (#20) are on the same
# branch and change the same calls
@pytest.mark.parametrize(
    "options",
    [{}, {"target_requested_fields_only": True, "masked_counts_bincount": True}],
    ids=["alone", "with_8_and_20"],
)
@pytest.mark.parametrize("window", list(WINDOWS))
def test_targets_are_the_same(window, options):
    rdata, stream_info, token_data, populated = _setup(window)
    for cell_mask in _cell_masks(populated).values():
        args = (stream_info, rdata, token_data, TIME_WIN, cell_mask)
        for stage in (TRAIN, VAL):
            off, on = _tokenizer(False, stage, **options), _tokenizer(True, stage, **options)
            coords_off, coords_on = off.get_target_coords(*args), on.get_target_coords(*args)
            values_off, values_on = off.get_target_values(*args), on.get_target_values(*args)
            if stage == TRAIN:
                # only the inverse order is skipped
                assert coords_on[-1] is None and values_on[-1] is None
                _same(coords_off[:-1], coords_on[:-1])
                _same(values_off[:-1], values_on[:-1])
            else:
                _same(coords_off, coords_on)
                _same(values_off, values_on)

            data_off = _stream_data(stage, coords_off, values_off)
            data_on = _stream_data(stage, coords_on, values_on)
            for name in TARGET_FIELDS:
                _same(getattr(data_off, name), getattr(data_on, name))


def test_validation_keeps_the_inverse_order():
    rdata, stream_info, token_data, _ = _setup("era5")
    args = (stream_info, rdata, token_data, TIME_WIN, np.ones(NUM_CELLS, dtype=bool))
    idxs_inv = _tokenizer(True, VAL).get_target_values(*args)[-1]
    assert isinstance(idxs_inv, torch.Tensor) and idxs_inv.numel() == len(rdata.coords)


def test_option_is_off_by_default():
    masker = types.SimpleNamespace(stage=TRAIN)
    assert TokenizerMasking(HL, masker).skip_train_inverse_indices is False
