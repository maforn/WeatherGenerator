# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""`decoder_checkpoint_outer`: one checkpoint around each call of the decoder.

A stand-in decoder with a checkpoint and dropout per block, as TargetPredictionEngineClassic,
runs through Model._run_decoder with the option off and on: the outputs and the gradients of
the inputs and weights must be the same bytes, and with the option on the backward reruns the
decoder once more (the outer recompute) before the per-block recomputes, except for the last
decoder call of the forward. The input tensors must
reach checkpoint as positional arguments: it keeps the CUDA RNG state (dropout) only for those.
"""

import types

import torch
from omegaconf import OmegaConf
from torch.utils.checkpoint import checkpoint

import weathergen.model.model as model_module
from weathergen.model.model import Model


class Decoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList(
            torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.Dropout(0.5)) for _ in range(3)
        )
        self.calls = 0

    def forward(self, latent, output):
        self.calls += 1
        x = output + latent.mean(0)
        for block in self.blocks:
            x = x + checkpoint(block, x, use_reentrant=False)
        return x


def run(outer, last_call=False):
    torch.manual_seed(0)
    decoder = Decoder()
    latent = torch.randn(4, 16, requires_grad=True)
    output = torch.randn(64, 16, requires_grad=True)
    model = types.SimpleNamespace(
        cf=OmegaConf.create({"decoder_checkpoint_outer": outer}),
        _decoder_checkpointed=Model._decoder_checkpointed,
    )
    out = Model._run_decoder(model, decoder, latent=latent, output=output, last_call=last_call)
    out.square().sum().backward()
    grads = [latent.grad, output.grad] + [p.grad for p in decoder.parameters()]
    return out, grads, decoder.calls


def test_same_outputs_and_gradients():
    out_off, grads_off, _ = run(False)
    out_on, grads_on, _ = run(True)
    assert torch.equal(out_off, out_on)
    for g_off, g_on in zip(grads_off, grads_on, strict=True):
        assert torch.equal(g_off, g_on)


def test_backward_reruns_the_decoder():
    assert run(False)[2] == 1
    assert run(True)[2] == 2
    # the last decoder call of the forward is not checkpointed
    assert run(True, last_call=True)[2] == 1


def test_tensors_are_positional(monkeypatch):
    positional = []

    def recording_checkpoint(fn, *args, **kwargs):
        positional.extend(args)
        return checkpoint(fn, *args, **kwargs)

    monkeypatch.setattr(model_module, "checkpoint", recording_checkpoint)
    run(True)
    assert sum(isinstance(a, torch.Tensor) for a in positional) == 2
