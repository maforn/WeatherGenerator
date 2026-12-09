# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""`target_nan_first_value`: StreamData.target_nan answers False from a first value that is not
NaN instead of concatenating the target tokens.

The batch check of MultiStreamDataSampler.__iter__ (batch.is_nan) calls target_nan for every
stream of the target sample. With the option, the answer must be the same as without it: the
same type, dtype, shape and value, or the same exception. The one difference is on tokens that
torch.cat cannot join (widths that differ, 0-d tensors), which the loader never builds.
"""

import numpy as np
import pytest
import torch

from weathergen.datasets.multi_stream_data_sampler import MultiStreamDataSampler
from weathergen.datasets.stream_data import StreamData

NUM_CELLS = 12 * 4**3
NAN = float("nan")
E = torch.tensor([])


def _f32(*shape, seed=0):
    return torch.from_numpy(np.random.default_rng(seed).standard_normal(shape, dtype=np.float32))


def _nans(*shape, dtype=torch.float32):
    return torch.full(shape, NAN, dtype=dtype)


def _bits(*words):
    return torch.from_numpy(np.array(words, dtype=np.uint32).view(np.float32))


def _nan_except_last():
    t = _nans(30, 3)
    t[-1, -1] = 1.0
    return t


def _first_nan():
    t = _f32(50, 3)
    t[0, 0] = NAN
    return t


def _first_row_nan():
    t = _f32(50, 3)
    t[0] = NAN
    return t


def _storage_first_nan():
    t = _f32(4, 6)
    t[0] = NAN
    return t[1:]


CASES = {
    "placeholders only": lambda: [E, E, E],
    "one placeholder": lambda: [E],
    "(0, C)": lambda: [E, torch.zeros(0, 81)],
    "(5, 0)": lambda: [E, torch.zeros(5, 0)],
    "(5, 0) alone": lambda: [torch.zeros(5, 0)],
    "one row": lambda: [E, _f32(1, 81), E],
    "one value": lambda: [torch.tensor([[3.0]])],
    "one NaN row": lambda: [E, _nans(1, 81), E],
    "all NaN": lambda: [E, _nans(7, 4), _nans(2, 4)],
    "first NaN, rest not": lambda: [E, _first_nan(), _nans(3, 3)],
    "first row NaN": lambda: [E, _first_row_nan()],
    "only the last tensor not NaN": lambda: [E, _nans(7, 4), _f32(2, 4)],
    "only the last value not NaN": lambda: [E, _nan_except_last()],
    "NaN payloads": lambda: [E, _bits(0x7FC00001, 0xFFC00000, 0x7F800001, 0xFFFFFFFF).view(2, 2)],
    "NaN payload first": lambda: [E, torch.cat([_bits(0x7F800001), _f32(3)]).view(2, 2)],
    "inf first": lambda: [E, torch.tensor([[float("inf"), NAN]])],
    "-0.0 first": lambda: [E, torch.tensor([[-0.0, NAN]])],
    "subnormal first": lambda: [E, torch.cat([_bits(1), _nans(1)]).view(1, 2)],
    "fp64": lambda: [E, _f32(9, 3).double()],
    "fp64 NaN": lambda: [E, _nans(9, 3, dtype=torch.float64)],
    "bf16": lambda: [E, _f32(9, 3).to(torch.bfloat16)],
    "bf16 NaN": lambda: [E, _nans(9, 3, dtype=torch.bfloat16)],
    "fp16 NaN": lambda: [E, _nans(9, 3, dtype=torch.float16)],
    "fp32 and fp64": lambda: [E, _nans(2, 3), _f32(2, 3).double()],
    "int": lambda: [E, torch.arange(6).reshape(2, 3)],
    "int alone": lambda: [torch.arange(6, dtype=torch.int32).reshape(2, 3)],
    "1-D values": lambda: [_f32(4), _nans(3)],
    "1-D NaN": lambda: [_nans(4), _nans(3)],
    "3-D": lambda: [E, _nans(2, 3, 4), _f32(2, 3, 4)],
    "strided": lambda: [E, _f32(3, 4)[:, ::2]],
    "strided, first NaN": lambda: [E, _first_nan()[:, ::2]],
    "transposed": lambda: [E, _first_row_nan().t()],
    "view whose storage starts with NaN": lambda: [E, _storage_first_nan()],
    "no tokens": lambda: [],
    "widths differ, all NaN": lambda: [E, _nans(3, 4), _nans(2, 5)],
}
# torch.cat raises on these; with the option a value that is not NaN answers first
CAT_RAISES = {
    "widths differ": lambda: [E, _f32(3, 4), _f32(2, 5)],
    "0-d": lambda: [torch.tensor(1.0)],
}


def _stream_data(tokens, first_value):
    stream_data = StreamData(0, 1, 1, NUM_CELLS, target_nan_first_value=first_value)
    stream_data.target_tokens = tokens
    return stream_data


def _outcome(tokens, first_value):
    try:
        out = _stream_data(tokens, first_value).target_nan()
    except Exception as e:
        return ("raises", type(e), str(e))
    if isinstance(out, torch.Tensor):
        return (torch.Tensor, out.dtype, tuple(out.shape), out.device, out.item())
    return (type(out), out)


def _bytes(tokens):
    return [
        (t, t.dtype, tuple(t.shape), t.stride(), t.contiguous().view(-1).view(torch.uint8))
        for t in tokens
    ]


def _unchanged(tokens, before):
    assert len(tokens) == len(before)
    for t, (t0, dtype, shape, stride, data) in zip(tokens, before, strict=True):
        assert t is t0 and t.dtype == dtype and tuple(t.shape) == shape and t.stride() == stride
        assert torch.equal(t.contiguous().view(-1).view(torch.uint8), data)


@pytest.mark.parametrize("case", CASES)
def test_same_answer(case):
    tokens = CASES[case]()
    before = _bytes(tokens)
    assert _outcome(list(tokens), True) == _outcome(list(tokens), False)
    _unchanged(tokens, before)


@pytest.mark.parametrize("case", CAT_RAISES)
def test_only_difference_where_cat_raises(case):
    tokens = CAT_RAISES[case]()
    assert _outcome(tokens, False)[:2] == ("raises", RuntimeError)
    assert _outcome(tokens, True) == (torch.Tensor, torch.bool, (), torch.device("cpu"), False)


def test_era5_target_size():
    tokens = [E, _f32(542_080, 81, seed=1), _f32(542_080, 81, seed=2)]
    before = _bytes(tokens)
    expected = (torch.Tensor, torch.bool, (), torch.device("cpu"), False)
    assert _outcome(tokens, True) == _outcome(tokens, False) == expected
    _unchanged(tokens, before)


@pytest.mark.parametrize("first_value", [False, True])
def test_cat_only_without_a_first_value(first_value, monkeypatch):
    cats = []
    cat = torch.cat
    monkeypatch.setattr(torch, "cat", lambda *a, **k: cats.append(1) or cat(*a, **k))
    assert _stream_data([E, _nans(3, 4), _f32(2, 4)], first_value).target_nan().item() is False
    assert len(cats) == (0 if first_value else 1)
    assert _stream_data([E, _nans(3, 4)], first_value).target_nan().item() is True
    assert len(cats) == (1 if first_value else 2)


def test_option_is_off_by_default():
    assert StreamData(0, 1, 1, NUM_CELLS).target_nan_first_value is False


@pytest.mark.parametrize("first_value", [False, True])
def test_sampler_passes_the_option(first_value, monkeypatch):
    sampler = MultiStreamDataSampler.__new__(MultiStreamDataSampler)
    sampler.num_healpix_cells, sampler.source_dtype, sampler.output_offset = NUM_CELLS, None, 0
    sampler.target_nan_first_value = first_value
    sampler.source_cast_threads, sampler.target_coords_dtypes = 0, {}
    for name in ("_build_stream_data_input", "_build_stream_data_output"):
        monkeypatch.setattr(MultiStreamDataSampler, name, lambda self, modes, data, *a: data)
    args = (None, 0, 0, {"name": "s"}, 1, [], [], [], [], None, None)
    stream_data = sampler._build_stream_data(*args)
    assert stream_data.target_nan_first_value is first_value
