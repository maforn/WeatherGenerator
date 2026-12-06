"""`source_nan_to_num`: the NaN masking of the source tokens of `source_direct_build` with
torch.nan_to_num_ gives the same tokens and tokens per cell, bit for bit, on the windows, cell
masks and option sets of test_source_direct_build and on a window with infinite values.
"""

import numpy as np
import pytest
import torch
from test_source_direct_build import (
    NUM_CELLS,
    OPTIONS,
    WINDOWS,
    _cell_masks,
    _same,
    _source,
    _tokenizer,
)


def _geo_inf(rng):
    rdata = WINDOWS["geo"][0](rng)
    rdata.data[rng.uniform(size=rdata.data.shape) < 0.01] = np.inf
    rdata.data[rng.uniform(size=rdata.data.shape) < 0.01] = -np.inf
    return rdata


CASES = WINDOWS | {"geo_inf": (_geo_inf, 64, False)}


def _stream_info(window):
    _, token_size, spacetime = CASES[window]
    return {
        "name": window,
        "token_size": token_size,
        "stream_id": 5,
        "tokenize_spacetime": spacetime,
        "train_source_channels": ["ch"],
    }


@pytest.mark.parametrize("options", list(OPTIONS))
@pytest.mark.parametrize("window", list(CASES))
def test_same_tokens(window, options):
    options, source_dtype = OPTIONS[options]
    stream_info = _stream_info(window)
    rdata = CASES[window][0](np.random.default_rng(0))
    (token_data,) = _tokenizer(True).get_tokens_windows(stream_info, [rdata], True)
    populated = np.array([len(lens) > 0 for lens in token_data[1]])
    for cell_mask in _cell_masks(populated).values():
        off = _source(True, stream_info, rdata, cell_mask, options, source_dtype)
        on_options = options | {"source_nan_to_num": True}
        on = _source(True, stream_info, rdata, cell_mask, on_options, source_dtype)
        for a, b in zip(off, on, strict=True):
            _same(a, b)


def test_nan_to_num_is_used(monkeypatch):
    calls = []
    nan_to_num_ = torch.nan_to_num_
    monkeypatch.setattr(
        torch, "nan_to_num_", lambda *a, **k: calls.append(1) or nan_to_num_(*a, **k)
    )
    rdata = _geo_inf(np.random.default_rng(0))
    all_cells = np.ones(NUM_CELLS, dtype=bool)
    _source(True, _stream_info("geo_inf"), rdata, all_cells, {"source_nan_to_num": True}, None)
    assert calls
