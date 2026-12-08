# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""`get_batch_gc_pause`: the cyclic garbage collector is paused while MultiStreamDataSampler's
__iter__ builds a batch (_get_batch). The batches, real tokens and source tokens of HEALPix 5
windows through TokenizerMasking, and the random draws must be the same with and without it. With
it no collection runs inside _get_batch; without it some do, so the windows are large enough to
tell. The collector is on again after each batch, stays off if it was off, and is on again after an
exception. Off by default, read by the sampler.
"""

import gc
import types

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from weathergen.common.io import IOReaderData
from weathergen.datasets.multi_stream_data_sampler import MultiStreamDataSampler, gc_paused
from weathergen.datasets.tokenizer_masking import TokenizerMasking
from weathergen.train.utils import TRAIN

HL, NUM_POINTS, NUM_BATCHES = 5, 20_000, 3
NUM_CELLS = 12 * 4**HL
T0 = np.datetime64("2021-03-01T06:00", "ns")
TIME_WIN = (T0, T0 + np.timedelta64(6, "h"))
INFO = {
    "name": "S",
    "token_size": 8,
    "stream_id": 0,
    "tokenize_spacetime": False,
    "train_source_channels": ["c0", "c1", "c2"],
    "diagnostic": False,
}


class _Batch:
    def __init__(self, parts):
        self.parts = parts

    def sources_empty(self):
        return False

    def is_nan(self):
        return False

    def targets_empty(self):
        return False


class _Build:
    """_get_batch: draws a window from the sampler's generator and tokenizes it; records whether the
    collector was on and how many collections ran meanwhile"""

    def __init__(self, sampler, error=None):
        self.sampler, self.error, self.enabled, self.passes = sampler, error, [], []
        self.tokenizer = TokenizerMasking(HL, types.SimpleNamespace(stage=TRAIN))
        self._passes = 0

    def _count(self, phase, info):
        self._passes += phase == "start"

    def __call__(self, idx, num_forecast_steps):
        if self.error is not None:
            raise self.error
        rng = self.sampler.rng
        coords = np.column_stack(
            (rng.uniform(-90, 90, NUM_POINTS), rng.uniform(-180, 180, NUM_POINTS))
        ).astype(np.float32)
        rdata = IOReaderData(
            coords,
            rng.standard_normal((NUM_POINTS, 2)).astype(np.float32),
            rng.standard_normal((NUM_POINTS, 3)).astype(np.float32),
            T0 + rng.integers(0, 6 * 3600, NUM_POINTS) * np.timedelta64(1, "s"),
        )
        mask = torch.from_numpy(rng.random(NUM_CELLS) < 0.5)
        self._passes = 0
        gc.callbacks.append(self._count)
        try:
            self.enabled.append(gc.isenabled())
            tokens = self.tokenizer.get_tokens_windows(INFO, [rdata], True)
            source = self.tokenizer.get_source(INFO, rdata, tokens[0], TIME_WIN, mask)
        finally:
            gc.callbacks.remove(self._count)
        self.passes.append(self._passes)
        return _Batch((tokens, source))


def _sampler(pause, error=None):
    sampler = MultiStreamDataSampler.__new__(MultiStreamDataSampler)
    sampler.get_batch_gc_pause, sampler.release_yielded_batch = pause, True
    sampler.loader_worker_num_threads, sampler.batch_size, sampler.len = 0, 1, NUM_BATCHES
    sampler.mode_cfg = {"training_mode": ["masking"], "with_targets": True}
    sampler.worker_workset = lambda: (0, NUM_BATCHES)
    sampler.reset = lambda: (np.arange(NUM_BATCHES), np.zeros(NUM_BATCHES, dtype=int))
    sampler.rng = np.random.default_rng(0)
    sampler._get_batch = _Build(sampler, error)
    return sampler


def _leaves(obj):
    if isinstance(obj, list | tuple):
        return [x for o in obj for x in _leaves(o)]
    if isinstance(obj, torch.Tensor):
        x = obj.contiguous()
        if x.dtype == torch.bfloat16:
            x = x.view(torch.int16)
        return [(str(obj.dtype), tuple(obj.shape), obj.stride(), x.numpy().tobytes())]
    if isinstance(obj, np.ndarray):  # noqa: TID251
        return [(obj.dtype.str, obj.shape, np.ascontiguousarray(obj).tobytes())]
    return [repr(obj)]


def _run(pause):
    sampler = _sampler(pause)
    enabled_after = []
    leaves = []
    for batch in sampler:
        enabled_after.append(gc.isenabled())
        leaves.append(_leaves(batch.parts))
    return sampler, leaves, enabled_after


@pytest.fixture
def gc_on():
    assert gc.isenabled()
    yield
    gc.enable()


def test_same_batches_and_no_collection_inside(gc_on):
    off, leaves_off, after_off = _run(False)
    on, leaves_on, after_on = _run(True)
    assert leaves_on == leaves_off
    assert on.rng.bit_generator.state == off.rng.bit_generator.state
    assert off._get_batch.enabled == [True] * NUM_BATCHES
    assert min(off._get_batch.passes) > 0
    assert on._get_batch.enabled == [False] * NUM_BATCHES
    assert on._get_batch.passes == [0] * NUM_BATCHES
    assert after_on == after_off == [True] * NUM_BATCHES
    assert gc.isenabled()


def test_stays_off_if_it_was_off(gc_on):
    gc.disable()
    sampler, _, after = _run(True)
    assert sampler._get_batch.enabled == [False] * NUM_BATCHES
    assert after == [False] * NUM_BATCHES
    assert not gc.isenabled()


def test_on_again_after_an_exception(gc_on):
    sampler = _sampler(True, ValueError("read failed"))
    with pytest.raises(ValueError, match="read failed"):
        next(iter(sampler))
    assert gc.isenabled()


@pytest.mark.parametrize("enabled", [True, False])
def test_gc_paused(gc_on, enabled):
    if not enabled:
        gc.disable()
    with gc_paused(False):
        assert gc.isenabled() is enabled
    assert gc.isenabled() is enabled
    with gc_paused(True):
        assert not gc.isenabled()
    assert gc.isenabled() is enabled


@pytest.mark.parametrize("flag", [None, False, True])
def test_the_sampler_reads_the_flag(flag):
    cf = {"with_mixed_precision": False, "streams": {}}
    if flag is not None:
        cf["get_batch_gc_pause"] = flag
    sampler = MultiStreamDataSampler.__new__(MultiStreamDataSampler)
    # the small config stops __init__ at cf.rank, after the option is read
    with pytest.raises(AttributeError, match="rank"):
        sampler.__init__(OmegaConf.create(cf), {}, TRAIN)
    assert sampler.get_batch_gc_pause is bool(flag)
