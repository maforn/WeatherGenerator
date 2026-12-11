# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import contextlib
import gc
import re
import weakref
from unittest.mock import patch

import pytest
import torch
from omegaconf import OmegaConf

# the trainer imports the model, which needs flash-attn (not in the cpu extra)
pytest.importorskip("flash_attn")

import weathergen.train.trainer as trainer_module  # noqa: E402
from weathergen.train import profiling_trainer  # noqa: E402
from weathergen.train.profiling_trainer import ProfilingTrainer  # noqa: E402
from weathergen.train.trainer import Trainer  # noqa: E402
from weathergen.utils import performance  # noqa: E402
from weathergen.utils.profiling import ProfilingConfig  # noqa: E402
from weathergen.utils.python_gc import GcConfig, GcControl  # noqa: E402


def _validate_and_record(stage: str, profiling_cfg: ProfilingConfig) -> list[str]:
    """Run ProfilingTrainer.validate with Trainer.validate stubbed, return what happened."""
    events = []

    @contextlib.contextmanager
    def fake_snapshot_session(cf):
        events.append("snapshot_start")
        yield
        events.append("snapshot_end")

    trainer = ProfilingTrainer(OmegaConf.create({"metrics": 1}), profiling_cfg)
    trainer.cf = OmegaConf.create({"stage": stage})
    with (
        patch.object(Trainer, "validate", lambda *args: events.append("validate")),
        patch.object(profiling_trainer, "memory_snapshot_session", fake_snapshot_session),
    ):
        trainer.validate(0, None, 1)
    return events


@pytest.mark.parametrize("stop_after_profiling", [False, True])
def test_inference_is_recorded_in_memory_snapshot(stop_after_profiling):
    profiling_cfg = ProfilingConfig(
        enabled=True, memory_snapshot=True, stop_after_profiling=stop_after_profiling
    )

    events = _validate_and_record("inference", profiling_cfg)

    assert events == ["snapshot_start", "validate", "snapshot_end"]


def test_inference_memory_snapshot_needs_profiling_enabled():
    profiling_cfg = ProfilingConfig(enabled=False, memory_snapshot=True)

    assert _validate_and_record("inference", profiling_cfg) == ["validate"]


def test_training_validation_has_no_memory_snapshot():
    profiling_cfg = ProfilingConfig(enabled=True, memory_snapshot=True)

    assert _validate_and_record("train", profiling_cfg) == ["validate"]


def test_profiling_only_training_run_skips_validation():
    profiling_cfg = ProfilingConfig(enabled=True, memory_snapshot=True, stop_after_profiling=True)

    assert _validate_and_record("train", profiling_cfg) == []


class _FakeBatch:
    def to_device(self, device):
        pass

    def to_device_for_chunked_inference(self, device, loss_steps):
        pass

    def to_device_for_output_chunk(self, device, target_steps):
        pass


class _FakeCallable:
    def forward(self, *args):
        pass

    def compute(self, *args):
        pass


def _fake_validation_step(trainer, *args):
    """What Trainer.validate calls per batch, in order, without targets."""
    for _bidx, batch in trainer.validation_batches(iter([_FakeBatch()])):
        batch.to_device_for_chunked_inference(None, [0])
        trainer.target_and_aux_calculators_val["physical"].compute()
        for chunk in ([0], [1]):
            batch.to_device_for_output_chunk(None, chunk)
            trainer.model.forward()
            trainer_module.write_output()


def _annotated_inference_ranges(num_validations: int) -> list[list[str]]:
    """The nvtx ranges opened by each of `num_validations` stubbed inference validations."""
    ranges = []

    @contextlib.contextmanager
    def fake_nvtx_range(name):
        ranges.append(name)
        yield

    def write_output(*args):
        pass

    profiling_cfg = ProfilingConfig(enabled=True, nvtx_annotate=True)
    with (
        patch.object(performance, "nvtx_range", fake_nvtx_range),
        patch.object(trainer_module, "write_output", write_output),
        patch.object(Trainer, "validate", _fake_validation_step),
    ):
        trainer = ProfilingTrainer(OmegaConf.create({"metrics": 1}), profiling_cfg)
        trainer.cf = OmegaConf.create({"stage": "inference"})
        trainer.model = _FakeCallable()
        trainer.target_and_aux_calculators_val = {"physical": _FakeCallable()}

        per_validation = []
        for _ in range(num_validations):
            trainer.validate(0, None, 1)
            per_validation.append(ranges.copy())
            ranges.clear()
            # patched only while validating
            assert trainer_module.write_output is write_output
    return per_validation


def test_inference_validation_steps_are_nvtx_annotated():
    (ranges,) = _annotated_inference_ranges(1)

    chunk = ["to_device_for_output_chunk", "forward", "write_output"]
    assert ranges == [
        "validation",
        "next_batch",
        "batch_0",
        "to_device_for_chunked_inference",
        "target_aux:physical",
        *chunk,
        *chunk,
        "next_batch",  # the exhausted loader
    ]


def test_repeated_validation_is_annotated_once():
    first, second = _annotated_inference_ranges(2)

    assert second == first


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _step_timing_trainer(enabled: bool, clock: _Clock) -> None:
    """A trainer whose loader waits 0.25 s per batch and whose steps take 1 s on `clock`."""
    train_logging = OmegaConf.create({"terminal": 2, "metrics": 3})
    trainer = ProfilingTrainer(train_logging, ProfilingConfig(enabled=True))
    trainer.cf = OmegaConf.create({"rank": 2})
    trainer.devices = ["cuda:0"]  # read for the NVML fields, where CUDA is available
    trainer.step_timing = enabled

    def slow_batches():
        for i in range(4):
            clock.now += 0.25
            yield i

    # the same chain as in train_batches, without the other wrappers
    batches = trainer._timed_wait(slow_batches()) if enabled else slow_batches()
    for _bidx, _batch in trainer._with_step_timing(enumerate(batches)):
        clock.now += 1.0


def test_step_timing_logs_one_line_per_step(caplog, monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(profiling_trainer.time, "perf_counter", clock)

    with caplog.at_level("INFO", logger=profiling_trainer.logger.name):
        _step_timing_trainer(True, clock)

    lines = [r.getMessage() for r in caplog.records if "Step time rank" in r.getMessage()]
    assert len(lines) == 4
    assert lines[0].startswith("Step time rank 2 batch 0: wait_ms=250.0 step_ms=1000.0 ")
    # log steps: batch % 2 == 0 or batch % 3 == 0
    assert [" log=1 " in line for line in lines] == [True, False, True, True]
    assert all(" period_ms=1250.0 " in line for line in lines)


def test_step_timing_line_ends_with_the_process_memory(caplog, monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(profiling_trainer.time, "perf_counter", clock)
    fields = {"process_gib": 13.0, "non_pytorch_gib": 1.5}
    monkeypatch.setattr(ProfilingTrainer, "_process_memory_fields", lambda self: fields)

    with caplog.at_level("INFO", logger=profiling_trainer.logger.name):
        _step_timing_trainer(True, clock)

    lines = [r.getMessage() for r in caplog.records if "Step time rank" in r.getMessage()]
    assert all(line.endswith(" process_gib=13.00 non_pytorch_gib=1.50") for line in lines)


# `STEP_LINE` of `perf-summary steps` (tools/perf-summary/perf-summary in the JSC
# weathergenerator-experiments repository), verbatim: the step lines must keep matching it
_PERF_SUMMARY_STEP_LINE = re.compile(
    r"Step time rank (\d+) batch \d+: wait_ms=([\d.]+) step_ms=[\d.]+ "
    r"period_ms=([\d.]+) log=\d max_alloc_gib=([\d.]+) max_reserved_gib=([\d.]+)"
    r"(?: process_gib=([\d.]+) non_pytorch_gib=([\d.]+))?"
)


@pytest.mark.parametrize("nvml", [False, True])
def test_step_lines_parse_with_perf_summary(caplog, monkeypatch, nvml):
    clock = _Clock()
    monkeypatch.setattr(profiling_trainer.time, "perf_counter", clock)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)  # allocator peaks 0.00
    fields = {"process_gib": 13.0, "non_pytorch_gib": 1.5} if nvml else {}
    monkeypatch.setattr(ProfilingTrainer, "_process_memory_fields", lambda self: fields)

    with caplog.at_level("INFO", logger=profiling_trainer.logger.name):
        _step_timing_trainer(True, clock)

    matches = [_PERF_SUMMARY_STEP_LINE.search(m) for m in caplog.messages]
    matches = [m for m in matches if m is not None]
    assert len(matches) == 4
    # rank, wait_ms, period_ms, max_alloc_gib, max_reserved_gib, process_gib, non_pytorch_gib
    process = ("13.00", "1.50") if nvml else (None, None)
    assert all(m.groups() == ("2", "250.0", "1250.0", "0.00", "0.00", *process) for m in matches)


def test_memory_after_setup_is_logged_once_with_step_timing(caplog, monkeypatch):
    gib = 1024**3
    trainer = ProfilingTrainer(OmegaConf.create({"metrics": 1}), ProfilingConfig())
    trainer.cf = OmegaConf.create({"rank": 1, "general": {"istep": 0}})
    trainer.devices = ["cuda:0"]
    trainer.step_timing = True
    monkeypatch.setattr(trainer, "_log_metrics", lambda *args: None)
    monkeypatch.setattr(
        trainer, "_process_memory_fields", lambda: {"process_gib": 6.0, "non_pytorch_gib": 1.5}
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (89 * gib, 95 * gib))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 4 * gib)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 4.5 * gib)

    with (
        caplog.at_level("INFO", logger=profiling_trainer.logger.name),
        patch.object(Trainer, "train", lambda *args: None),
    ):
        trainer.train(0)
        trainer.train(1)

    lines = [m for m in caplog.messages if m.startswith("GPU memory after setup")]
    assert lines == [
        "GPU memory after setup rank 1: allocated_gib=4.00 reserved_gib=4.50 process_gib=6.00 "
        "non_pytorch_gib=1.50 free_gib=89.00 total_gib=95.00"
    ]


def test_step_timing_is_off_by_default(caplog):
    clock = _Clock()

    with caplog.at_level("INFO", logger=profiling_trainer.logger.name):
        _step_timing_trainer(False, clock)

    assert not [r for r in caplog.records if "Step time rank" in r.getMessage()]


class _TrainingBatch:
    def pin_memory(self):
        return self

    def to_device(self, *args):
        pass


@pytest.mark.parametrize("break_nvtx_cycles", [False, True])
def test_break_nvtx_cycles_drops_the_batch_wrappers_after_the_step(break_nvtx_cycles):
    trainer = ProfilingTrainer(
        OmegaConf.create({"metrics": 1}), ProfilingConfig(enabled=True, nvtx_annotate=True)
    )
    trainer.gc_control = GcControl(GcConfig(break_nvtx_cycles=break_nvtx_cycles))
    gc.disable()
    try:
        with patch.object(performance, "nvtx_range", lambda name: contextlib.nullcontext()):
            steps = trainer._with_nvtx(iter([(0, _TrainingBatch())]))
            _bidx, batch = next(steps)
            assert {"pin_memory", "to_device"} <= vars(batch).keys(), "wrapped in the step"
            batch.to_device(None)
            list(steps)  # the step is done
        wrapped = {"pin_memory", "to_device"} & vars(batch).keys()
        assert wrapped == (set() if break_nvtx_cycles else {"pin_memory", "to_device"})
        ref = weakref.ref(batch)
        del batch
        assert (ref() is None) == break_nvtx_cycles, "without, only the collector frees it"
    finally:
        gc.enable()


def _train_and_record_wall_time(monkeypatch, num_mini_epochs: int) -> list[dict]:
    """Run ProfilingTrainer.train with Trainer.train stubbed, return the logged metrics."""
    logged = []
    clock = iter([110.0, 150.0, 160.0, 175.0])
    trainer = ProfilingTrainer(OmegaConf.create({"metrics": 1}), ProfilingConfig())
    trainer.cf = OmegaConf.create({"general": {"istep": 0}})
    monkeypatch.setattr(trainer, "_log_metrics", lambda stage, m, istep: logged.append(m))
    monkeypatch.setattr(profiling_trainer, "_process_start_time", lambda: 100.0)
    monkeypatch.setattr(profiling_trainer.time, "time", lambda: next(clock))
    with patch.object(Trainer, "train", lambda *args: None):
        for mini_epoch in range(num_mini_epochs):
            trainer.train(mini_epoch)
    return logged


def test_train_logs_startup_once_and_wall_time_per_mini_epoch(monkeypatch):
    monkeypatch.delenv("SLURM_JOB_START_TIME", raising=False)

    logged = _train_and_record_wall_time(monkeypatch, num_mini_epochs=2)

    assert logged == [
        {"performance.time.startup_s": 10.0},
        {"performance.time.train_s": 40.0, "performance.time.elapsed_s": 50.0},
        {"performance.time.train_s": 15.0, "performance.time.elapsed_s": 75.0},
    ]


def test_train_logs_startup_since_slurm_job_start(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_START_TIME", "70")

    logged = _train_and_record_wall_time(monkeypatch, num_mini_epochs=1)

    assert logged[0] == {
        "performance.time.startup_s": 10.0,
        "performance.time.job_startup_s": 40.0,
    }
