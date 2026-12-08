# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""`embed_readout_norm_in_checkpoint`: the final norm of each channel inside the checkpoint of
its unembedding.

A StreamEmbedTransformer (unembed_mode 'block', dropout on, SDPA stand-in for flash-attn) runs
inside one checkpoint as in the encoder, under CPU bf16 autocast, with its patches in 1 chunk or
in 4 chunks with a checkpoint each, for two steps with an optimizer step between. With the option
the output and every gradient must be the same bytes as without, and the final norm of a
channel must run once more per step: its recompute in the backward of the channel's unembedding.
"""

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from weathergen.model import attention
from weathergen.model.embeddings import StreamEmbedTransformer


def _attention(qs, ks, vs, softcap=0.0, dropout_p=0.0):
    # stand-in for flash_attn_func on the CPU, layout (batch, seq, heads, dim)
    out = torch.nn.functional.scaled_dot_product_attention(
        qs.transpose(1, 2), ks.transpose(1, 2), vs.transpose(1, 2)
    )
    return out.transpose(1, 2)


def run(num_chunks, norm_in_checkpoint):
    torch.manual_seed(0)
    embed = StreamEmbedTransformer(
        "channels",
        num_tokens=2,
        token_size=4,
        num_channels=4,
        dim_embed=8,
        dim_out=16,
        num_blocks=2,
        num_heads=2,
        dropout_rate=0.1,
        unembed_mode="block",
        num_chunks=num_chunks,
        checkpoint_chunks=True,
        readout_norm_in_checkpoint=norm_in_checkpoint,
    )
    calls = []
    embed.ln_final[0].register_forward_hook(lambda *_: calls.append(1))
    optimizer = torch.optim.SGD(embed.parameters(), lr=0.1)
    steps = []
    for _ in range(2):
        calls.clear()
        x_in = torch.randn(7, 4, 4, dtype=torch.bfloat16)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = checkpoint(embed, x_in, use_reentrant=False)
        out.float().square().sum().backward()
        grads = {n: p.grad.clone() for n, p in embed.named_parameters()}
        steps.append((out, grads, len(calls)))
        optimizer.step()
        optimizer.zero_grad()
    return steps


@pytest.mark.parametrize("num_chunks", [1, 4])
def test_same_outputs_and_gradients(monkeypatch, num_chunks):
    monkeypatch.setattr(attention, "flash_attn_func", _attention)
    off, on = run(num_chunks, False), run(num_chunks, True)
    for (out_off, grads_off, calls_off), (out_on, grads_on, calls_on) in zip(off, on, strict=True):
        assert torch.equal(out_off, out_on)
        for name, grad in grads_off.items():
            assert torch.equal(grad, grads_on[name]), name
        # the forward and the outer recompute; with the option also the channel's recompute
        assert (calls_off, calls_on) == (2, 3)
