# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""`source_cast_threads`: StreamData.add_source converts the source tokens to the source dtype on
threads, each on a range of elements. The tokens must have the same dtype, shape and bytes as
with one `.to`: float32 and float64 tokens with NaN of several payloads, inf, -0.0, denormals,
rounding ties and values that round to inf, to bfloat16 and float16, from 1 element to many
ranges, given as one tensor (source_direct_build) or as cells. The ranges start at multiples of
CAST_RANGE_ELEMENTS. More torch threads, strided tokens, tokens in the source dtype and no source
dtype keep the one call.
"""

import numpy as np
import pytest
import torch

from weathergen.datasets import stream_data
from weathergen.datasets.stream_data import (
    CAST_RANGE_ELEMENTS,
    StreamData,
    _cast_ranges,
    _cast_threads,
)
from weathergen.train.utils import TRAIN

NUM_CELLS = 12
# NaN (quiet, negative with payload, signalling), inf, -inf, -0.0, denormals, halfway cases of
# bfloat16, the largest float32
SPECIAL = np.array(
    [0x7FC00000, 0xFFC00001, 0x7F800001, 0x7FBFFFFF, 0x7F800000, 0xFF800000, 0x80000000]
    + [0x00000001, 0x807FFFFF, 0x3F808000, 0x3F818000, 0x7F7FFFFF],
    dtype=np.uint32,
).view(np.float32)


@pytest.fixture(autouse=True)
def one_torch_thread():
    """as in the workers: the threaded cast runs only with one torch thread"""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def _tokens(shape, dtype=torch.float32):
    rng = np.random.default_rng(0)
    a = (rng.standard_normal(shape) * 10).astype(np.float32)
    mask = rng.uniform(size=shape) < 0.05
    a[mask] = rng.choice(SPECIAL, mask.sum())
    return torch.from_numpy(a).to(dtype)


def _same(a, b):
    """Same dtype, shape and bytes (NaN payloads and signed zeros included)."""
    assert a.dtype == b.dtype and a.shape == b.shape
    equal = torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8))
    assert equal, "bytes differ"


def _calls_of_the_threads(monkeypatch):
    calls = []
    threads = stream_data._cast_threads
    monkeypatch.setattr(
        stream_data, "_cast_threads", lambda *args: calls.append(1) or threads(*args)
    )
    return calls


def _add_source(tokens, dtype, threads):
    data = StreamData(0, 1, 1, NUM_CELLS, source_dtype=dtype, source_cast_threads=threads)
    data.add_source(TRAIN, 0, None, torch.zeros(NUM_CELLS, dtype=torch.int32), tokens, False)
    return data.source_tokens_cells[0]


@pytest.mark.parametrize("threads", [2, 3, 4, 8])
@pytest.mark.parametrize("num", [1, 4095, 4096, 4097, 3 * 4096 + 5, 2**20 + 3])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("src_dtype", [torch.float32, torch.float64])
def test_same_bytes_as_one_cast(src_dtype, dtype, num, threads):
    tokens = _tokens(num, src_dtype)
    _same(stream_data._cast_threads(tokens, dtype, threads), tokens.to(dtype))


@pytest.mark.parametrize("as_cells", [False, True], ids=["tensor", "cells"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_add_source_gives_the_same_tokens(dtype, as_cells, monkeypatch):
    calls = _calls_of_the_threads(monkeypatch)
    tokens = _tokens((NUM_CELLS, 25, 64, 25))

    def build(threads):
        cells = list(tokens.unbind()) if as_cells else tokens.flatten(0, 1)
        return _add_source(cells, dtype, threads)

    expected = build(0)
    assert not calls
    _same(build(4), expected)
    assert calls == [1]


@pytest.mark.parametrize("num", [0, 1, 4096, 4097, 7 * 4096, 7 * 4096 + 1, 10**7 + 3])
@pytest.mark.parametrize("threads", [2, 3, 4, 8])
def test_ranges_start_at_multiples_and_cover_the_elements(threads, num):
    """what the exactness of the cast on ranges rests on: each element in the same part of the
    kernel (vector body or scalar tail) as in one call"""
    starts, ends = _cast_ranges(num, threads)
    assert [0, *ends] == [*starts, num] or (num == 0 and not starts)
    assert all(a % 4096 == 0 for a in starts)
    assert len(starts) <= threads
    assert num <= threads * CAST_RANGE_ELEMENTS or len(starts) == threads


@pytest.mark.parametrize("num", [4097, 3 * 4096 + 5, 2**20 + 3])
@pytest.mark.parametrize("threads", [2, 3, 4])
def test_fp64_nan_needs_the_alignment(threads, num):
    """fp64 -> bf16 writes other NaN bytes in the scalar tail than in the vector body on x86
    (wg-review), so only ranges where one call has its vector body give the same bytes"""
    rng = np.random.default_rng(num)
    bits = rng.integers(0x7FF0000000000001, 0x7FFFFFFFFFFFFFFF, num, dtype=np.uint64)
    bits[rng.uniform(size=num) < 0.5] |= np.uint64(1 << 63)
    tokens = torch.from_numpy(bits.view(np.float64))
    _same(_cast_threads(tokens, torch.bfloat16, threads), tokens.to(torch.bfloat16))


@pytest.mark.parametrize(
    "case", ["two_torch_threads", "one_thread", "strided", "same_dtype", "no_dtype"]
)
def test_other_cases_keep_the_one_call(case, monkeypatch):
    calls = _calls_of_the_threads(monkeypatch)
    tokens = _tokens((300, 64, 25))
    dtype, threads = torch.bfloat16, 4
    if case == "one_thread":
        threads = 1
    elif case == "strided":
        tokens = tokens[:, ::2]
    elif case == "same_dtype":
        tokens = tokens.to(dtype)
    elif case == "no_dtype":
        dtype = None
    torch.set_num_threads(2 if case == "two_torch_threads" else 1)
    out = _add_source(tokens, dtype, threads)
    _same(out, tokens if dtype is None else tokens.to(dtype))
    assert not calls
    assert case not in ("same_dtype", "no_dtype") or out is tokens


def test_option_is_off_by_default():
    assert StreamData(0, 1, 1, NUM_CELLS, source_dtype=torch.bfloat16).source_cast_threads == 0
