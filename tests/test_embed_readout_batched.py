# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""embed_readout_batched: the 'block' readout of the stream embedding as one batched matmul
gives the per-channel loop's output and gradients (CPU, float32, dropout off)."""

import inspect

import pytest
import torch

# the model imports flash-attn (not in the cpu extra)
pytest.importorskip("flash_attn")

from weathergen.model import engines  # noqa: E402
from weathergen.model.embeddings import StreamEmbedTransformer  # noqa: E402

NUM_TOKENS, TOKEN_SIZE, NUM_CHANNELS, DIM_EMBED, DIM_OUT = 5, 3, 5, 16, 6


def make(norm_type, batched):
    torch.manual_seed(0)
    m = StreamEmbedTransformer(
        mode="channels",
        num_tokens=NUM_TOKENS,
        token_size=TOKEN_SIZE,
        num_channels=NUM_CHANNELS,
        dim_embed=DIM_EMBED,
        dim_out=DIM_OUT,
        num_blocks=1,
        num_heads=2,
        dropout_final_rate=0.0,
        norm_type=norm_type,
        unembed_mode="block",
        readout_batched=batched,
    )
    # non-trivial affine parameters, different per channel
    with torch.no_grad():
        for ln in m.ln_final:
            ln.weight.uniform_(0.5, 1.5)
            if getattr(ln, "bias", None) is not None:
                ln.bias.uniform_(-0.5, 0.5)
    return m


@pytest.mark.parametrize("norm_type", ["LayerNorm", "RMSNorm"])
def test_batched_readout_matches_loop(norm_type):
    loop = make(norm_type, False)
    batched = make(norm_type, True)
    batched.load_state_dict(loop.state_dict())
    assert batched.readout_batched and not loop.readout_batched

    x = torch.randn(7, NUM_CHANNELS, DIM_EMBED)
    x_loop = x.clone().requires_grad_(True)
    x_batched = x.clone().requires_grad_(True)
    out_loop = loop._readout(x_loop)
    out_batched = batched._readout(x_batched)
    assert out_batched.shape == out_loop.shape == (7, NUM_TOKENS, DIM_OUT)
    torch.testing.assert_close(out_batched, out_loop, rtol=1e-5, atol=1e-5)

    g = torch.randn_like(out_loop)
    out_loop.backward(g)
    out_batched.backward(g)
    torch.testing.assert_close(x_batched.grad, x_loop.grad, rtol=1e-5, atol=1e-5)
    params_loop = dict(loop.named_parameters())
    for name, p in batched.named_parameters():
        if not name.startswith(("ln_final", "unembed")):
            continue
        assert p.grad is not None, name
        torch.testing.assert_close(p.grad, params_loop[name].grad, rtol=1e-5, atol=1e-5)


def test_off_by_default():
    m = StreamEmbedTransformer(
        mode="channels",
        num_tokens=NUM_TOKENS,
        token_size=TOKEN_SIZE,
        num_channels=NUM_CHANNELS,
        dim_embed=DIM_EMBED,
        dim_out=DIM_OUT,
        num_blocks=1,
        num_heads=2,
        unembed_mode="block",
    )
    assert m.readout_batched is False


def test_engine_reads_the_flag():
    code = inspect.getsource(engines.EmbeddingEngine.__init__)
    assert 'readout_batched=self.cf.get("embed_readout_batched", False)' in code
