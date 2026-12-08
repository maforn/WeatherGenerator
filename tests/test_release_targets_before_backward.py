"""`release_targets_before_backward`: Trainer.train frees the target tokens and coordinates, the
predictions and the targets before the backward, with the same losses, outputs, gradients and
weights as without the option. A small model and batches of StreamData stand in for the model and
the data loader.
"""

import weakref
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.checkpoint import checkpoint

# the trainer imports the model, which needs flash-attn (not in the cpu extra)
pytest.importorskip("flash_attn")

from weathergen.datasets.batch import ModelBatch, SampleMetaData  # noqa: E402
from weathergen.datasets.stream_data import StreamData  # noqa: E402
from weathergen.model.model import ModelOutput  # noqa: E402
from weathergen.train.target_and_aux_module_base import (  # noqa: E402
    PhysicalTargetAndAux,
    TargetAndAuxModuleBase,
)
from weathergen.train.trainer import Trainer  # noqa: E402
from weathergen.train.utils import TRAIN  # noqa: E402


def _batch():
    """One stream, one source and one target sample, one forecast step"""
    source = StreamData(0, 1, 1, 1)
    source.add_source(TRAIN, 0, None, torch.tensor([4]), torch.randn(4, 3), False)
    source.add_target_coords(
        TRAIN, 0, None, None, torch.randn(4, 2), torch.tensor([4]), None, False
    )
    target = StreamData(0, 1, 1, 1)
    target.add_target_values(TRAIN, 0, torch.randn(4, 1), None, None, None, False)
    batch = ModelBatch(["s"], 1, 1, 0, 1)
    batch.add_source_stream(0, "s", source, SampleMetaData({}))
    batch.add_target_stream(0, "s", target, SampleMetaData({}))
    return batch


class _Model(torch.nn.Module):
    """The backward reads the source tokens from the batch again, as the encoder's checkpoint"""

    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Linear(3, 2)
        self.head = torch.nn.Linear(4, 1)

    def _embed(self, batch):
        return self.embed(batch.samples[0].streams_data["s"].source_tokens_cells[0])

    def forward(self, model_params, samples_or_output, forecast_steps):
        tokens = checkpoint(self._embed, samples_or_output, use_reentrant=False)
        coords = torch.cat([samples_or_output.samples[0].streams_data["s"].target_coords[0]])
        output = ModelOutput(forecast_steps, forecast_steps[0], samples_or_output)
        output.add_physical_prediction(0, "s", (self.head(torch.cat([tokens, coords], 1)),))
        output.add_latent_prediction(0, "latent_state", tokens)
        return output


def _trainer(release, monkeypatch):
    record = {k: [] for k in ("alive", "losses", "outputs", "grads", "monitored")}
    torch.manual_seed(0)
    model = _Model()
    trainer = Trainer(OmegaConf.create({"terminal": 1, "metrics": 1, "checkpoint": 100}))
    trainer.cf = OmegaConf.create(
        {
            "freeze_modules": "",
            "data_loading": {},
            "with_mixed_precision": False,
            "local_rank": 0,
            "general": {"istep": 0},
            "release_targets_before_backward": release,
        }
    )
    trainer.device = torch.device("cpu")
    trainer.mixed_precision_dtype = torch.bfloat16
    trainer.model = model
    trainer.optimizers = [torch.optim.SGD(model.parameters(), lr=0.1)]
    trainer.lr_schedulers = []
    trainer.data_loader = [_batch() for _ in range(3)]
    trainer.dataset = SimpleNamespace(advance=lambda: None)
    trainer.target_and_aux_calculators = {"physical": PhysicalTargetAndAux(None, None)}
    trainer.target_and_aux_calculators_val = {}

    def compute_loss(preds, targets_and_aux, **_):
        pred = preds.physical[0]["s"][0]
        target = targets_and_aux["physical"].physical[0]["s"]["target"][0]
        coords = preds.batch_samples.samples[0].streams_data["s"].target_coords[0]
        refs = [weakref.ref(t) for t in (target, coords, pred, preds.latent[0]["latent_state"])]
        loss = (pred - target).square().mean()
        # runs first in the backward
        loss.register_hook(lambda _: record["alive"].append([r() is not None for r in refs]))
        record["losses"].append(loss.detach().clone())
        record["outputs"].append(pred.detach().clone())
        return loss

    trainer.loss_calculator = SimpleNamespace(compute_loss=compute_loss)
    trainer.loss_spike_cfg = OmegaConf.create({"enabled": False})
    trainer.training_cfg = OmegaConf.create(
        {"losses": {"physical": {"loss_fcts": {}}}, "optimizer": {"grad_clip": 1.0}}
    )
    trainer.log_grad_norms = False
    # the collapse metrics are computed in step 1 only
    trainer.collapse_monitor = SimpleNamespace(
        should_compute=lambda istep: istep == 1,
        should_log=lambda _: False,
        _compute_collapse_metrics=lambda *args: record["monitored"].append(
            [args[-2].physical[0]["s"][0], args[-1]["physical"].physical[0]["s"]["target"][0]]
        ),
    )
    trainer.world_size_original = 1
    trainer.batch_size_per_gpu = 1

    monkeypatch.setattr(trainer, "_log", lambda _: None)
    monkeypatch.setattr(
        trainer,
        "_log_terminal",
        lambda *_: record["grads"].append([p.grad.clone() for p in model.parameters()]),
    )
    return trainer, record


def _train(release, monkeypatch):
    trainer, record = _trainer(release, monkeypatch)
    trainer.train(0)
    record["weights"] = [p.detach().clone() for p in trainer.model.parameters()]
    return record


def _flat(x):
    return [x] if isinstance(x, torch.Tensor) else [t for v in x for t in _flat(v)]


def test_release_targets_keeps_the_source_tokens():
    batch = _batch()
    source = batch.get_source_sample(0).streams_data["s"]
    target = batch.get_target_sample(0).streams_data["s"]
    source_tokens = source.source_tokens_cells[0]

    batch.release_targets()

    for stream_data in (source, target):
        assert stream_data.target_tokens[0].numel() == 0
        assert stream_data.target_coords[0].numel() == 0
        assert stream_data.target_coords_lens[0].numel() == 0
    assert source.source_tokens_cells[0] is source_tokens


def test_same_results_and_targets_freed_before_backward(monkeypatch):
    off = _train(False, monkeypatch)
    on = _train(True, monkeypatch)

    # alive at the start of each backward: target tokens and coordinates, prediction, latent state
    assert off["alive"] == [[True] * 4] * 3
    assert on["alive"] == [[False] * 4, [True] * 4, [False] * 4]
    assert len(on["monitored"]) == 1
    for key in ("losses", "outputs", "grads", "weights", "monitored"):
        pairs = zip(_flat(off[key]), _flat(on[key]), strict=True)
        assert all(torch.equal(a, b) for a, b in pairs), key


def test_ignored_with_other_target_calculators(monkeypatch, caplog):
    trainer, record = _trainer(True, monkeypatch)
    trainer.target_and_aux_calculators_val = {"teacher": TargetAndAuxModuleBase(None, None)}
    trainer.train(0)

    assert record["alive"] == [[True] * 4] * 3
    assert "release_targets_before_backward is ignored" in caplog.text
