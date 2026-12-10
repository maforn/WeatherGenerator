# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""embed_readout_batched: the 'block' readout of the stream embedding as one batched matmul
gives the per-channel loop's output and gradients (CPU, float32, dropout off), alone and with
embed_readout_norm_in_checkpoint, whose per-channel norm-in-checkpoint it includes."""

import inspect

import pytest
import torch

# the model imports flash-attn (not in the cpu extra)
pytest.importorskip("flash_attn")

from torch.utils.checkpoint import checkpoint  # noqa: E402

from weathergen.model import attention, engines  # noqa: E402
from weathergen.model.embeddings import StreamEmbedTransformer  # noqa: E402

NUM_TOKENS, TOKEN_SIZE, NUM_CHANNELS, DIM_EMBED, DIM_OUT = 5, 3, 5, 16, 6


def make(norm_type, batched, norm_in_checkpoint=False):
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
        readout_norm_in_checkpoint=norm_in_checkpoint,
    )
    # non-trivial affine parameters, different per channel
    with torch.no_grad():
        for ln in m.ln_final:
            ln.weight.uniform_(0.5, 1.5)
            if getattr(ln, "bias", None) is not None:
                ln.bias.uniform_(-0.5, 0.5)
    return m


@pytest.mark.parametrize("norm_in_checkpoint", [False, True])
@pytest.mark.parametrize("norm_type", ["LayerNorm", "RMSNorm"])
def test_batched_readout_matches_loop(norm_type, norm_in_checkpoint):
    loop = make(norm_type, False, norm_in_checkpoint)
    batched = make(norm_type, True, norm_in_checkpoint)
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


def _attention(qs, ks, vs, softcap=0.0, dropout_p=0.0):
    # stand-in for flash_attn_func on the CPU, layout (batch, seq, heads, dim)
    out = torch.nn.functional.scaled_dot_product_attention(
        qs.transpose(1, 2), ks.transpose(1, 2), vs.transpose(1, 2)
    )
    return out.transpose(1, 2)


def run_steps(batched, norm_in_checkpoint, num_chunks):
    """Two steps as in test_embed_readout_norm_in_checkpoint: the embedding inside one checkpoint
    as in the encoder, CPU bf16 autocast, dropout on, an optimizer step between. Also counts the
    calls of the batched readout and of the first channel's norm module per step."""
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
        readout_batched=batched,
    )
    calls = {"batched": 0, "norm": 0}
    readout_block_batched = embed._readout_block_batched

    def count_batched(x):
        calls["batched"] += 1
        return readout_block_batched(x)

    def count_norm(*_):
        calls["norm"] += 1

    embed._readout_block_batched = count_batched
    embed.ln_final[0].register_forward_hook(count_norm)
    optimizer = torch.optim.SGD(embed.parameters(), lr=0.1)
    steps = []
    for _ in range(2):
        calls.update(batched=0, norm=0)
        x_in = torch.randn(7, 4, 4, dtype=torch.bfloat16)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = checkpoint(embed, x_in, use_reentrant=False)
        out.float().square().sum().backward()
        grads = {n: p.grad.clone() for n, p in embed.named_parameters()}
        steps.append((out, grads, dict(calls)))
        optimizer.step()
        optimizer.zero_grad()
    return steps


@pytest.mark.parametrize("num_chunks", [1, 4])
def test_batched_with_norm_in_checkpoint(monkeypatch, num_chunks):
    """Both flags: the batched readout runs (the per-channel norm modules never do) and is
    recomputed in its own checkpoint; the same bytes as the batched readout alone, and in the
    first step the per-channel readout with the norm in its checkpoint up to bf16 rounding (the
    float32 equality is test_batched_readout_matches_loop; after a step the rounding grows)."""
    monkeypatch.setattr(attention, "flash_attn_func", _attention)
    loop_nic = run_steps(False, True, num_chunks)
    batched = run_steps(True, False, num_chunks)
    both = run_steps(True, True, num_chunks)
    for step, (
        (out_l, grads_l, calls_l),
        (out_b, grads_b, calls_b),
        (out, grads, calls),
    ) in enumerate(zip(loop_nic, batched, both, strict=True)):
        # the forward, the outer recompute and the recompute of its own checkpoint
        assert calls == calls_b == {"batched": 3, "norm": 0}
        assert calls_l == {"batched": 0, "norm": 3}
        assert out.dtype == out_l.dtype == torch.bfloat16
        assert torch.equal(out, out_b)
        for name, grad in grads_b.items():
            assert torch.equal(grads[name], grad), name
        if step == 0:
            torch.testing.assert_close(out, out_l)  # bf16 tolerances
            for name, grad in grads_l.items():
                # bf16 rounding of baddbmm against the per-channel matmuls in the backward
                assert (grads[name] - grad).abs().max() <= 3e-2 * grad.abs().max(), name
