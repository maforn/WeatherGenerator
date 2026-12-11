# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""`prefetch_to_device` in Trainer.train: the batches are pinned (memory_pinning) and copied
(`to_device`, with the arguments of source_tokens_in_mixed_precision and source_tokens_on_cpu) by
the prefetch thread instead of the training loop, the loop trains on the same batches in the same
order with the same weights as without the key, and the thread is stopped when train() returns.
A linear model and stub batches stand in for the model and the data loader, as in
test_python_gc_train.py (CPU: the same thread and queue, without CUDA streams).
"""

import threading
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

# the trainer imports the model, which needs flash-attn (not in the cpu extra)
pytest.importorskip("flash_attn")

import weathergen.train.trainer as trainer_module  # noqa: E402
from weathergen.train.trainer import Trainer  # noqa: E402

NUM_STEPS = 4


class _Batch:
    def __init__(self, idx, log):
        self.idx = idx
        self.x = torch.randn(4, 3, generator=torch.Generator().manual_seed(idx))
        self.log = log

    def pin_memory(self):
        self.log.append(("pin", self.idx, threading.current_thread().name))
        return self

    def to_device(self, *args, **kwargs):
        self.log.append(("to_device", self.idx, threading.current_thread().name, args, kwargs))
        return self

    def get_source_samples(self):
        self.log.append(("forward", self.idx, threading.current_thread().name))
        return self.x

    def get_output_idxs(self):
        return None


class _Model(torch.nn.Linear):
    def forward(self, model_params, samples_or_output, forecast_steps):
        return super().forward(samples_or_output)


def _train(options, monkeypatch, num_steps=NUM_STEPS):
    """Weights after the steps and the log of the batches' calls; the loop ends after
    `num_steps` batches (as the nsys capture-only mode ends it)"""
    torch.manual_seed(0)
    model = _Model(3, 1)
    log = []
    trainer = Trainer(OmegaConf.create({"terminal": 1, "metrics": 1, "checkpoint": 100}))
    trainer.cf = OmegaConf.create(
        {
            "freeze_modules": "",
            "data_loading": {"memory_pinning": True},
            "with_mixed_precision": False,
            "local_rank": 0,
            "general": {"istep": 0},
            "source_tokens_in_mixed_precision": True,
            "source_tokens_on_cpu": True,
            **options,
        }
    )
    trainer.device = torch.device("cpu")
    trainer.mixed_precision_dtype = torch.bfloat16
    trainer.model = model
    trainer.optimizers = [torch.optim.SGD(model.parameters(), lr=0.1)]
    trainer.lr_schedulers = []
    trainer.data_loader = [_Batch(i, log) for i in range(NUM_STEPS)]
    trainer.dataset = SimpleNamespace(advance=lambda: None)
    trainer.target_and_aux_calculators = {}
    trainer.target_and_aux_calculators_val = {}
    trainer.loss_calculator = SimpleNamespace(compute_loss=lambda preds, **_: preds.square().mean())
    trainer.loss_spike_cfg = OmegaConf.create({"enabled": False})
    trainer.training_cfg = OmegaConf.create({"optimizer": {"grad_clip": 1.0}})
    trainer.log_grad_norms = False
    trainer.collapse_monitor = SimpleNamespace(
        should_compute=lambda _: False, should_log=lambda _: False
    )
    trainer.world_size_original = 1
    trainer.batch_size_per_gpu = 1

    monkeypatch.setattr(trainer_module, "extract_batch_metadata", lambda _: None)
    monkeypatch.setattr(trainer, "_log", lambda _: None)
    monkeypatch.setattr(trainer, "_log_terminal", lambda *_: None)
    train_batches = trainer.train_batches

    def first_batches(dataset_iter):
        for bidx, batch in train_batches(dataset_iter):
            yield bidx, batch
            if bidx + 1 == num_steps:
                return

    monkeypatch.setattr(trainer, "train_batches", first_batches)
    threads_before = set(threading.enumerate())
    trainer.train(0)
    # the prefetch thread is stopped when train() returns
    assert not [t for t in set(threading.enumerate()) - threads_before if t.is_alive()]
    return [p.detach().clone() for p in model.parameters()], log


@pytest.mark.parametrize("off", [{}, {"prefetch_to_device": False}], ids=["missing", "False"])
def test_prefetch_to_device(monkeypatch, off):
    weights_off, log_off = _train(off, monkeypatch)
    weights_on, log_on = _train({"prefetch_to_device": True}, monkeypatch)

    assert all(torch.equal(a, b) for a, b in zip(weights_off, weights_on, strict=True))
    for log in (log_off, log_on):
        # the same batches in the same order
        assert [e[1] for e in log if e[0] == "forward"] == list(range(NUM_STEPS))
        # each batch pinned, then copied once, before its step, with the loop's arguments
        for idx in range(NUM_STEPS):
            calls = [e for e in log if e[1] == idx]
            assert [e[0] for e in calls] == ["pin", "to_device", "forward"]
            args, kwargs = calls[1][3:]
            assert (args, kwargs) in [
                ((torch.device("cpu"), torch.bfloat16, True), {}),
                ((torch.device("cpu"),), {"source_dtype": torch.bfloat16, "source_on_cpu": True}),
            ]
    main = threading.current_thread().name
    assert {e[2] for e in log_off} == {main}
    # with the key: pinned and copied in the prefetch thread, trained on in the loop
    assert {e[2] for e in log_on if e[0] in ("pin", "to_device")} == {"batch-prefetch"}
    assert {e[2] for e in log_on if e[0] == "forward"} == {main}


def test_prefetch_thread_stopped_when_the_loop_ends_early(monkeypatch):
    """The loop takes 2 of the 4 batches: the thread, which may have copied the third and waits
    to copy the fourth, is stopped when train() returns (the assertion in _train)."""
    weights_off, log_off = _train({}, monkeypatch, num_steps=2)
    weights_on, log_on = _train({"prefetch_to_device": True}, monkeypatch, num_steps=2)
    assert all(torch.equal(a, b) for a, b in zip(weights_off, weights_on, strict=True))
    assert [e[1] for e in log_on if e[0] == "forward"] == [0, 1]
    # at most one batch copied but not taken
    assert [e[1] for e in log_on if e[0] == "to_device"] in ([0, 1], [0, 1, 2])
