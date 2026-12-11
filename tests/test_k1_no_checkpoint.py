# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""K1: `ae_global_blocks_no_checkpoint` and `assimilate_local_no_checkpoint`.

`ae_global_blocks_no_checkpoint`: the global assimilation engine runs its blocks without their
own checkpoints; the checkpoint around the whole engine (EncoderModule.forward) stays, so the
backward rebuilds the blocks once instead of twice. `assimilate_local_no_checkpoint`: no
checkpoint around `assimilate_local` (local engine, local-to-global adapter, query aggregation);
the checkpoints inside it stay. Activation checkpointing changes no value: with every setting
the output and all gradients must be the same bytes as with both keys off (dropout on).

The encoder test runs the real `EncoderModule.forward`, `assimilate_local`, chunk loop, query
aggregation and global engine (small, HEALPix level 1, one sample) with SDPA stand-ins for
flash-attn, a linear stand-in for the stream embedding, and Andres's checkpoint options
(`ae_local_checkpoint_outer`, `ae_adapter_kv_positional`, `checkpoint_per_block`) off and on.
It also records which tensors the forward keeps for the backward, which is how the keys interact
with those options.
"""

import collections
import weakref
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.checkpoint import checkpoint

from weathergen.model import attention
from weathergen.model.encoder import EncoderModule
from weathergen.model.engines import (
    GlobalAssimilationEngine,
    Local2GlobalAssimilationEngine,
    LocalAssimilationEngine,
    QueryAggregationEngine,
)

LEVEL = 1
CELLS = 12 * 4**LEVEL
D_LOCAL, D_GLOBAL = 16, 32


def _sdpa(q, k, v, softcap=0.0, dropout_p=0.0):
    # stand-in for flash_attn_func on the CPU, layout (batch, tokens, heads, dim)
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    out = torch.nn.functional.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)
    return out.transpose(1, 2)


def _varlen(qs, ks, vs, cu_q, cu_k, max_q, max_k, softcap=0.0, dropout_p=0.0):
    # stand-in for flash_attn_varlen_func on the CPU, layout (tokens, heads, dim)
    cu_q, cu_k = cu_q.tolist(), cu_k.tolist()
    outs = []
    for q0, q1, k0, k1 in zip(cu_q[:-1], cu_q[1:], cu_k[:-1], cu_k[1:], strict=True):
        q, k, v = (t.transpose(0, 1) for t in (qs[q0:q1], ks[k0:k1], vs[k0:k1]))
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)
        outs.append(out.transpose(0, 1))
    return torch.cat(outs)


@pytest.fixture(autouse=True)
def flash_on_cpu(monkeypatch):
    monkeypatch.setattr(attention, "flash_attn_func", _sdpa)
    monkeypatch.setattr(attention, "flash_attn_varlen_func", _varlen)


def _config(**options):
    return OmegaConf.create(
        {
            "healpix_level": LEVEL,
            "ae_local_dim_embed": D_LOCAL,
            "ae_local_num_blocks": 2,
            "ae_local_num_heads": 2,
            "ae_local_dropout_rate": 0.1,
            "ae_local_with_qk_lnorm": True,
            "ae_local_num_queries": 1,
            "ae_local_queries_per_cell": False,
            "ae_adapter_embed": 8,
            "ae_adapter_num_heads": 2,
            "ae_adapter_with_residual": True,
            "ae_adapter_with_qk_lnorm": True,
            "ae_adapter_dropout_rate": 0.1,
            "ae_aggregation_num_blocks": 1,
            "ae_aggregation_num_heads": 2,
            "ae_aggregation_att_dense_rate": 1.0,
            "ae_aggregation_dropout_rate": 0.1,
            "ae_aggregation_with_qk_lnorm": True,
            "ae_aggregation_mlp_hidden_factor": 2,
            "ae_global_dim_embed": D_GLOBAL,
            "ae_global_num_blocks": 2,
            "ae_global_num_heads": 2,
            "ae_global_att_dense_rate": 1.0,
            "ae_global_dropout_rate": 0.1,
            "ae_global_with_qk_lnorm": True,
            "ae_global_mlp_hidden_factor": 2,
            "with_flash_attention": True,
            "attention_dtype": "fp32",
            "norm_type": "LayerNorm",
            "norm_eps": 1e-4,
            "mlp_norm_eps": 1e-5,
            "latent_noise_kl_weight": 0.0,
            **options,
        }
    )


####################################################################################################
# the global assimilation engine under the checkpoint of EncoderModule.forward (as in the
# hackathon stack's checkpointing_test.py)


def _run_global(outer: bool, **options):
    torch.manual_seed(0)
    engine = GlobalAssimilationEngine(_config(**options), num_healpix_cells=4)
    engine.train()
    counts = collections.Counter()
    for i, block in enumerate(engine.ae_global_blocks):
        block.register_forward_pre_hook(lambda m, a, i=i: counts.update([i]))
    x = torch.randn(1, 8, D_GLOBAL, generator=torch.Generator().manual_seed(1), requires_grad=True)
    torch.manual_seed(123)  # dropout stream
    if outer:
        out, _ = checkpoint(engine, x, use_reentrant=False)
    else:
        out, _ = engine(x)
    grad = torch.randn(out.shape, generator=torch.Generator().manual_seed(2))
    (out * grad).sum().backward()
    grads = {n: p.grad.clone() for n, p in engine.named_parameters()}
    grads["x"] = x.grad.clone()
    n = len(engine.ae_global_blocks)
    return out.detach(), grads, [counts[i] for i in range(n)]


@pytest.mark.parametrize("outer", [True, False])
@pytest.mark.parametrize("no_checkpoint", [None, False, True])
def test_global_blocks_bitwise_equal_and_forward_counts(outer, no_checkpoint):
    ref_out, ref_grads, ref_counts = _run_global(outer=True)
    options = {} if no_checkpoint is None else {"ae_global_blocks_no_checkpoint": no_checkpoint}
    out, grads, counts = _run_global(outer, **options)
    assert torch.equal(out, ref_out)
    assert grads.keys() == ref_grads.keys()
    for name, g in grads.items():
        assert torch.equal(g, ref_grads[name]), name
    n = len(counts)
    # off (key missing or False): forward, the recompute of the engine's checkpoint and the
    # recompute of each block's own; the last block is not rebuilt by the engine's recompute
    # (early stop: nothing after it is needed)
    assert ref_counts == [3] * (n - 1) + [2]
    expected = {
        (True, False): [3] * (n - 1) + [2],
        (True, True): [2] * n,  # K1: only the engine's recompute
        (False, False): [2] * n,
        (False, True): [1] * n,
    }[(outer, bool(no_checkpoint))]
    assert counts == expected


####################################################################################################
# EncoderModule.forward with the real local assimilation, aggregation and global engine


class Encoder(torch.nn.Module):
    """The parts of EncoderModule that its forward uses, with a stand-in stream embedding."""

    forward = EncoderModule.forward
    assimilate_local = EncoderModule.assimilate_local
    assimilate_local_project_chunked = EncoderModule.assimilate_local_project_chunked
    _ae_local_checkpointed = EncoderModule._ae_local_checkpointed
    interpolate_latents = EncoderModule.interpolate_latents
    aggregation_engine_unmasked = EncoderModule.aggregation_engine_unmasked

    def __init__(self, cf):
        super().__init__()
        self.cf = cf
        self.num_healpix_cells = CELLS
        self.num_register_tokens, self.num_class_tokens = 1, 1
        self.num_aux_tokens = 2
        self.tap_local2global = False
        self.embed_engine = Embed()
        self.ae_local_engine = LocalAssimilationEngine(cf)
        self.ae_local_global_engine = Local2GlobalAssimilationEngine(cf)
        self.q_cells = torch.nn.Parameter(torch.rand(1, 1, D_GLOBAL) / D_GLOBAL)
        self.q_aux = torch.nn.Parameter(torch.rand(1, self.num_aux_tokens, D_GLOBAL) / D_GLOBAL)
        self.ae_aggregation_engine = QueryAggregationEngine(cf, CELLS)
        self.ae_global_engine = GlobalAssimilationEngine(cf, CELLS)
        self.ln = torch.nn.LayerNorm(D_GLOBAL, elementwise_affine=False)


class Embed(torch.nn.Module):
    """Stand-in for the EmbeddingEngine: the batch's source tokens through one Linear."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(8, D_LOCAL)

    def forward(self, batch, pe_embed):
        return self.linear(batch.source) + pe_embed[0]


class Batch(SimpleNamespace):
    def __len__(self):
        return 1  # samples

    def get_num_steps(self):
        return 1  # input steps


def _run_encoder(**options):
    torch.manual_seed(0)
    encoder = Encoder(_config(**options))
    encoder.train()

    # runs started (pre-hooks: a recompute stops early, inside the forward of the module that
    # makes the last tensor it has to rebuild)
    calls = collections.Counter()
    kept = collections.defaultdict(list)  # weak references to tensors made in the forward
    forward = [True]  # (the recomputes in the backward make new tensors)

    def count(module, name):
        module.register_forward_pre_hook(lambda *_: calls.update([name]))

    def keep(module, name):
        def hook(module, args, out):
            if forward[0]:
                kept[name].append(weakref.ref(out))

        module.register_forward_hook(hook)

    assimilate_local = encoder.assimilate_local

    def counted_assimilate_local(*args):
        calls["assimilate_local"] += 1
        return assimilate_local(*args)

    encoder.assimilate_local = counted_assimilate_local
    count(encoder.ae_local_engine, "local_engine")
    # the local engine's output per chunk: the adapter's keys and values
    keep(encoder.ae_local_engine, "local_tokens")
    blocks = encoder.ae_local_engine.ae_local_blocks
    for i, block in enumerate(blocks):
        count(block, f"local_block{i}")
        if i < len(blocks) - 1:
            # the input of the next block (of the next checkpoint, with checkpoint_per_block
            # every second one)
            keep(block, "local_block_outputs")
    for i, block in enumerate(encoder.ae_local_global_engine.ae_adapter):
        count(block, f"adapter_block{i}")
    for i, block in enumerate(encoder.ae_aggregation_engine.ae_aggregation_blocks):
        count(block, f"aggregation_block{i}")
    for i, block in enumerate(encoder.ae_global_engine.ae_global_blocks):
        count(block, f"global_block{i}")

    g = torch.Generator().manual_seed(1)
    cell_lens = torch.randint(0, 6, (CELLS,), generator=g, dtype=torch.int32)
    q_cells_lens = torch.ones(CELLS + 1, dtype=torch.int32)
    q_cells_lens[0] = 0
    batch = Batch(
        source=torch.randn(int(cell_lens.sum()), 8, generator=g),
        tokens_lens=cell_lens.reshape(1, 1, 1, CELLS),
    )
    model_params = SimpleNamespace(
        pe_embed=torch.randn(1, D_LOCAL, generator=g),
        pe_global=torch.randn(CELLS, 1, D_GLOBAL, generator=g),
        q_cells_lens=q_cells_lens,
        rope_coords=None,
        rope_cell_coords=None,
    )

    torch.manual_seed(123)  # dropout stream
    out, _, _ = encoder(model_params, batch)
    forward[0] = False
    forward_calls = dict(calls)
    alive = {name: [ref() is not None for ref in refs] for name, refs in kept.items()}
    (out * torch.randn(out.shape, generator=g)).sum().backward()
    grads = {n: p.grad for n, p in encoder.named_parameters()}
    total_calls = dict(calls)
    return out.detach(), grads, forward_calls, total_calls, alive


ANDRES_OFF = {}
ANDRES_ON = {  # as in config/optimizations.yml
    "ae_local_checkpoint_outer": True,
    "ae_adapter_kv_positional": True,
    "checkpoint_per_block": True,
}
K1 = {"ae_global_blocks_no_checkpoint": True, "assimilate_local_no_checkpoint": True}


@pytest.mark.parametrize("andres", [ANDRES_OFF, ANDRES_ON], ids=["andres off", "andres on"])
@pytest.mark.parametrize(
    "k1",
    [
        {"ae_global_blocks_no_checkpoint": False, "assimilate_local_no_checkpoint": False},
        {"ae_global_blocks_no_checkpoint": True},
        {"assimilate_local_no_checkpoint": True},
        K1,
    ],
    ids=["explicit off", "global blocks", "assimilate_local", "K1"],
)
def test_encoder_bitwise_equal(andres, k1):
    ref_out, ref_grads, ref_fwd, _, _ = _run_encoder(**andres)
    out, grads, fwd, _, _ = _run_encoder(**andres, **k1)
    assert fwd == ref_fwd  # the forward itself runs each part once either way
    assert torch.equal(out, ref_out)
    assert grads.keys() == ref_grads.keys()
    for name, g in grads.items():
        assert torch.equal(g, ref_grads[name]), name


@pytest.mark.parametrize("andres", [ANDRES_OFF, ANDRES_ON], ids=["andres off", "andres on"])
def test_encoder_forward_counts(andres):
    """Runs per step of each part (forward plus recomputes in the backward), off and with K1."""
    _, _, fwd, off, _ = _run_encoder(**andres)
    _, _, _, on, _ = _run_encoder(**andres, **K1)
    chunks = fwd["local_engine"]
    assert chunks == 2  # two chunks of cells (HEALPix level <= 5)
    # assimilate_local: forward and the recompute of its checkpoint; K1: forward only
    assert (off["assimilate_local"], on["assimilate_local"]) == (2, 1)
    # the local engine, per chunk: forward, the recompute of assimilate_local's checkpoint and,
    # with ae_local_checkpoint_outer, the recompute of the chunk's own checkpoint; K1 drops the
    # first recompute only, so with ae_local_checkpoint_outer the engine still runs twice
    local_outer = andres.get("ae_local_checkpoint_outer", False)
    assert off["local_engine"] == (3 if local_outer else 2) * chunks
    # every part of the local assimilation (engine, its blocks, adapter, aggregation) runs once
    # less with K1: the recompute of assimilate_local's checkpoint; their own recomputes stay
    for name in off:
        if name.startswith(("local", "adapter", "aggregation")):
            assert on[name] == off[name] - fwd[name], name
    # global blocks: forward, the recompute of the engine's checkpoint and of the block's own (the
    # last block is not rebuilt by the engine's recompute: nothing after it is needed); K1:
    # forward and the engine's recompute
    global_blocks = sorted(name for name in off if name.startswith("global"))
    assert [off[name] for name in global_blocks] == [3, 3, 3, 2]
    assert [on[name] for name in global_blocks] == [2, 2, 2, 2]


@pytest.mark.parametrize(
    "andres, k1, local_tokens, local_block_outputs",
    [
        # off: the checkpoint around assimilate_local frees everything made inside it after the
        # forward (the checkpoints inside save their inputs through its hooks)...
        (ANDRES_OFF, {}, True, False),
        # ...except tensors passed to an inner checkpoint by keyword: the adapter's keys and
        # values (the local tokens) are kept, unless ae_adapter_kv_positional
        (ANDRES_ON, {}, False, False),
        # K1: the inputs of the checkpoints inside assimilate_local are kept until the backward:
        # the local tokens (with or without ae_adapter_kv_positional) and the inputs of the local
        # engine's blocks, unless ae_local_checkpoint_outer puts the engine of each chunk under
        # one checkpoint
        (ANDRES_OFF, K1, True, True),
        (ANDRES_ON, K1, True, False),
        ({**ANDRES_ON, "ae_local_checkpoint_outer": False}, K1, True, True),
    ],
    ids=[
        "off",
        "andres on",
        "K1",
        "K1 andres on",
        "K1 andres on without ae_local_checkpoint_outer",
    ],
)
def test_encoder_tensors_kept_for_the_backward(andres, k1, local_tokens, local_block_outputs):
    alive = _run_encoder(**andres, **k1)[4]
    assert alive["local_tokens"] == [local_tokens] * 2
    assert any(alive["local_block_outputs"]) == local_block_outputs
