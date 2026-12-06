"""`zero_grad_after_step`: Trainer.train frees the gradients after each optimizer step, and the
weights after the steps are the same as without the option. A linear model and stub batches stand
in for the model and the data loader.
"""

from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

# the trainer imports the model, which needs flash-attn (not in the cpu extra)
pytest.importorskip("flash_attn")

import weathergen.train.trainer as trainer_module  # noqa: E402
from weathergen.train.trainer import Trainer  # noqa: E402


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


def _train(zero_grad_after_step, monkeypatch):
    """Weights after 3 steps, and per step whether the gradients were freed after the step"""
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
            "zero_grad_after_step": zero_grad_after_step,
        }
    )
    trainer.mixed_precision_dtype = torch.bfloat16
    trainer.model = model
    trainer.optimizers = [torch.optim.SGD(model.parameters(), lr=0.1)]
    trainer.lr_schedulers = []
    trainer.data_loader = [_Batch(torch.randn(4, 3)) for _ in range(3)]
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

    freed = []
    monkeypatch.setattr(trainer_module, "extract_batch_metadata", lambda _: None)
    monkeypatch.setattr(trainer, "_log", lambda _: None)
    monkeypatch.setattr(
        trainer,
        "_log_terminal",
        lambda *_: freed.append(all(p.grad is None for p in model.parameters())),
    )
    trainer.train(0)
    return [p.detach().clone() for p in model.parameters()], freed


def test_same_weights_and_gradients_freed(monkeypatch):
    weights_off, freed_off = _train(False, monkeypatch)
    weights_on, freed_on = _train(True, monkeypatch)

    assert freed_off == [False] * 3
    assert freed_on == [True] * 3
    assert all(torch.equal(a, b) for a, b in zip(weights_off, weights_on, strict=True))
