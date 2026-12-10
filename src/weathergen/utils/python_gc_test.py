# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import gc
import os
import weakref
from unittest.mock import patch

import pytest
from omegaconf import OmegaConf

from weathergen.utils import python_gc
from weathergen.utils.performance import nvtx_wrap
from weathergen.utils.python_gc import GcConfig, GcControl


@pytest.fixture(autouse=True)
def restore_gc():
    callbacks, threshold = list(gc.callbacks), gc.get_threshold()
    child_thresholds = python_gc._forked_child_thresholds
    yield
    gc.callbacks[:] = callbacks
    gc.set_threshold(*threshold)
    gc.unfreeze()
    python_gc._forked_child_thresholds = child_thresholds


def test_defaults_change_nothing():
    cfg = GcConfig.from_config(OmegaConf.create({}))
    assert cfg == GcConfig()
    callbacks, threshold = list(gc.callbacks), gc.get_threshold()
    frozen = gc.get_freeze_count()
    control = GcControl(cfg)
    control.install()
    control.before_training()
    assert list(control.steps(iter([(0, "a"), (1, "b")]))) == [(0, "a"), (1, "b")]
    assert gc.callbacks == callbacks
    assert gc.get_threshold() == threshold
    assert gc.get_freeze_count() == frozen


def test_flat_keys_are_read():
    cf = OmegaConf.create(
        {
            "python_gc_nvtx_ranges": True,
            "python_gc_log_stats": True,
            "python_gc_collect_every": 5,
            "python_gc_break_nvtx_cycles": True,
            "rank": 3,
        }
    )
    control = GcControl.from_config(cf)
    assert control.cfg == GcConfig(
        nvtx_ranges=True, log_stats=True, collect_every=5, break_nvtx_cycles=True
    )
    assert control.rank == 3


def test_python_gc_freeze_is_ignored_with_a_warning(caplog):
    """The freeze is train_gc_freeze's (Trainer.train); python_gc_freeze freezes nothing."""
    cf = OmegaConf.create({"python_gc_freeze": True, "python_gc_collect_every": 1})
    control = GcControl.from_config(cf)
    assert control.cfg == GcConfig(collect_every=1)
    assert "python_gc_freeze is ignored: train_gc_freeze" in caplog.text
    # CPython 3.12 moves immortal objects into the permanent generation on every collection
    gc.collect()
    frozen = gc.get_freeze_count()
    control.install()
    control.before_training()
    list(control.steps(iter([(0, None)])))
    assert gc.get_freeze_count() == frozen


def test_nested_section_is_ignored_with_a_warning(caplog):
    cf = OmegaConf.create({"python_gc": {"freeze": True, "collect_every": 5}})
    assert GcConfig.from_config(cf) == GcConfig()
    assert "python_gc section is ignored" in caplog.text


def test_stats_count_collections_per_step():
    control = GcControl(GcConfig(log_stats=True))
    control.install()
    control.before_training()
    seen = []
    for _bidx, _ in control.steps(iter([(0, None), (1, None)])):
        gc.collect()
        seen.append((control.stats.count[2], control.stats.collected[2] >= 0))
    assert seen == [(1, True), (1, True)], "one full collection per step, reset after each"


def test_collect_every_takes_gen2_off_automatic_and_collects_at_the_step_end():
    control = GcControl(GcConfig(collect_every=2))
    control.install()
    control.before_training()
    assert gc.get_threshold()[2] == 2**31 - 1
    with patch("gc.collect", wraps=gc.collect) as collect:
        list(control.steps(iter([(i, None) for i in range(5)])))
    assert collect.call_count == 2, "after steps 2 and 4"


def test_no_second_collection_in_a_step_that_had_one():
    """train_gc_collect_every_step collects at the end of the loop body, right before."""
    control = GcControl(GcConfig(collect_every=1))
    control.install()
    control.before_training()
    trainer_collect = gc.collect
    manual = []

    def collect():
        manual.append(control.steps_done)
        return trainer_collect()

    with patch("gc.collect", side_effect=collect):
        for bidx, _ in control.steps(iter([(i, None) for i in range(4)])):
            if bidx != 2:  # step 2 is skipped for a loss spike, before the trainer's collection
                trainer_collect()
    assert manual == [3], "only after the third step"


def _in_forked_child(fn):
    """fn() in a forked child process (as a data loader worker is started), its repr back."""
    read, write = os.pipe()
    pid = os.fork()
    if pid == 0:  # the child
        try:
            os.write(write, repr(fn()).encode())
        finally:
            os._exit(0)
    os.close(write)
    with os.fdopen(read) as pipe:
        out = pipe.read()
    os.waitpid(pid, 0)
    return out


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.parametrize("collect_every", [0, 1])
def test_forked_children_keep_automatic_full_collections(collect_every):
    """The data loader workers fork after before_training: they get the thresholds of before it
    (they never run the manual collection), while the training process keeps gen 2 off
    automatic. get_batch_gc_pause still pauses the collector in them while a batch is built."""
    from weathergen.datasets.multi_stream_data_sampler import gc_paused

    threshold = gc.get_threshold()
    control = GcControl(GcConfig(collect_every=collect_every))
    control.install()
    control.before_training()
    raised = (*threshold[:2], 2**31 - 1)
    assert gc.get_threshold() == (raised if collect_every else threshold)

    def worker():
        with gc_paused(True):
            paused = not gc.isenabled()
        return gc.get_threshold(), paused, gc.isenabled()

    assert _in_forked_child(worker) == repr((threshold, True, True))
    assert gc.get_threshold() == (raised if collect_every else threshold)


def test_nvtx_ranges_are_skipped_without_cuda():
    with patch("torch.cuda.is_available", return_value=False):
        GcControl(GcConfig(nvtx_ranges=True)).install()
    assert all(getattr(cb, "__name__", "") != "_nvtx_callback" for cb in gc.callbacks)


class _Batch:
    def to_device(self):
        return "moved"


@pytest.mark.parametrize("once", [False, True])
def test_nvtx_wrap_once_breaks_the_reference_cycle(once):
    gc.disable()
    try:
        with patch("torch.cuda.nvtx.range_push"), patch("torch.cuda.nvtx.range_pop"):
            batch = _Batch()
            nvtx_wrap(batch, "to_device", "to_device", once=once)
            assert batch.to_device() == "moved"
            ref = weakref.ref(batch)
            del batch
            assert (ref() is None) == once, "without once, only the collector frees it"
    finally:
        gc.enable()
