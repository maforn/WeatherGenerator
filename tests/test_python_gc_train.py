# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""The `python_gc_*` keys in Trainer.train with `train_gc_freeze` and `train_gc_collect_every_step`:
the freeze is train_gc_freeze's (python_gc_freeze freezes nothing), both the freeze and the raised
gen-2 threshold are in place when the data loader starts, a step that had train_gc_collect_every_
step's collection gets no second one, and the weights are those without any of the keys. A linear
model and stub batches stand in for the model and the data loader, as in test_train_gc_freeze.py.
"""

import gc
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

# the trainer imports the model, which needs flash-attn (not in the cpu extra)
pytest.importorskip("flash_attn")

import weathergen.train.trainer as trainer_module  # noqa: E402
from weathergen.train.trainer import Trainer  # noqa: E402
from weathergen.utils import python_gc  # noqa: E402
from weathergen.utils.python_gc import GcControl  # noqa: E402

NUM_STEPS = 3


class _Batch:
    def __init__(self, x):
        self.x = x

    def to_device(self, *args):
        pass

    def get_source_samples(self):
        return self.x

    def get_output_idxs(self):
        return None


class _Model(torch.nn.Linear):
    def forward(self, model_params, samples_or_output, forecast_steps):
        return super().forward(samples_or_output)


class _Loader(list):
    """Records the frozen objects and the gc thresholds when the training loop starts it"""

    def __iter__(self):
        self.frozen = gc.get_freeze_count()
        self.threshold = gc.get_threshold()
        return super().__iter__()


@pytest.fixture(autouse=True)
def restore_gc():
    callbacks, threshold = list(gc.callbacks), gc.get_threshold()
    child_thresholds = python_gc._forked_child_thresholds
    yield
    gc.callbacks[:] = callbacks
    gc.set_threshold(*threshold)
    gc.unfreeze()
    python_gc._forked_child_thresholds = child_thresholds


def _train(options, monkeypatch):
    """Weights after the steps, and the loader with what it recorded"""
    torch.manual_seed(0)
    model = _Model(3, 1)
    trainer = Trainer(OmegaConf.create({"terminal": 1, "metrics": 1, "checkpoint": 100}))
    trainer.cf = OmegaConf.create(
        {
            "freeze_modules": "",
            "data_loading": {},
            "with_mixed_precision": False,
            "local_rank": 0,
            "general": {"istep": 0},
            **options,
        }
    )
    # as Trainer.init does
    trainer.gc_control = GcControl.from_config(trainer.cf)
    trainer.gc_control.install()
    trainer.mixed_precision_dtype = torch.bfloat16
    trainer.model = model
    trainer.optimizers = [torch.optim.SGD(model.parameters(), lr=0.1)]
    trainer.lr_schedulers = []
    trainer.data_loader = _Loader(_Batch(torch.randn(4, 3)) for _ in range(NUM_STEPS))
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
    # CPython 3.12 moves immortal objects into the permanent generation on every collection
    gc.collect()
    trainer.data_loader.frozen_before = gc.get_freeze_count()
    trainer.train(0)
    return [p.detach().clone() for p in model.parameters()], trainer.data_loader


def _gc_lines(caplog):
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("Python GC rank")]


@pytest.mark.parametrize("collect_every_step", [False, True])
def test_with_train_gc_options(monkeypatch, caplog, collect_every_step):
    weights_off, _ = _train({}, monkeypatch)
    gc.unfreeze()
    gc_keys = {"python_gc_collect_every": 1, "python_gc_log_stats": True}
    options = {"train_gc_freeze": True, "train_gc_collect_every_step": collect_every_step}
    with caplog.at_level("INFO", logger=python_gc.logger.name):
        weights_on, loader = _train(options | gc_keys, monkeypatch)

    assert all(torch.equal(a, b) for a, b in zip(weights_off, weights_on, strict=True))
    # train_gc_freeze's freeze and the raised gen-2 threshold, before the data loader starts
    assert loader.frozen > loader.frozen_before
    assert loader.threshold[2] == 2**31 - 1
    steps = [line for line in _gc_lines(caplog) if " batch " in line]
    assert len(steps) == NUM_STEPS
    if collect_every_step:
        # train_gc_collect_every_step's collection at the end of each step replaces the manual one
        assert all("no manual gc.collect(), the step had a full collection" in s for s in steps)
    else:
        assert all("; manual gc.collect() " in s for s in steps)


def test_python_gc_freeze_freezes_nothing(monkeypatch, caplog):
    _, loader = _train({"python_gc_freeze": True}, monkeypatch)
    assert loader.frozen == loader.frozen_before
    assert "python_gc_freeze is ignored: train_gc_freeze does the same" in caplog.text
