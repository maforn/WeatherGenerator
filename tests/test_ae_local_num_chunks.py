# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""`ae_local_num_chunks`: the local assimilation in more chunks of cells.

The chunk loop of EncoderModule runs the real local engine and local-to-global adapter (small,
dropout off) with an SDPA stand-in for flash-attn's varlen attention, one sequence per cell. Two
samples of 48 cells (HEALPix level 1): some cells empty and a block of 6 empty cells, or one sample
with tokens in 2 cells only (as a spoofed source) next to a full one, so that a chunk spans both
samples. 8 chunks per sample must give the global tokens and gradients of the default 2 chunks,
and the local engine must run 8 times per sample whatever cells are empty. On two FSDP ranks
(gloo), one of them with 2 cells with tokens, both ranks must make the same number of calls.
"""

import datetime
import os

import pytest
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.distributed.fsdp import fully_shard
from torch.utils.checkpoint import checkpoint

from weathergen.model import attention
from weathergen.model.attention import (
    MultiCrossAttentionHeadVarlenSlicedQ,
    MultiSelfAttentionHeadVarlen,
)
from weathergen.model.encoder import EncoderModule
from weathergen.model.engines import Local2GlobalAssimilationEngine, LocalAssimilationEngine
from weathergen.model.layers import MLP

LEVEL, SAMPLES = 1, 2
CELLS = 12 * 4**LEVEL


def _varlen(qs, ks, vs, cu_q, cu_k, max_q, max_k, softcap=0.0, dropout_p=0.0):
    # stand-in for flash_attn_varlen_func on the CPU, layout (tokens, heads, dim)
    cu_q, cu_k = cu_q.tolist(), cu_k.tolist()
    outs = []
    for q0, q1, k0, k1 in zip(cu_q[:-1], cu_q[1:], cu_k[:-1], cu_k[1:], strict=True):
        q, k, v = (t.transpose(0, 1) for t in (qs[q0:q1], ks[k0:k1], vs[k0:k1]))
        outs.append(torch.nn.functional.scaled_dot_product_attention(q, k, v).transpose(0, 1))
    return torch.cat(outs)


class Encoder(torch.nn.Module):
    # the parts of EncoderModule that the chunk loop uses
    assimilate_local_project_chunked = EncoderModule.assimilate_local_project_chunked
    _ae_local_checkpointed = EncoderModule._ae_local_checkpointed
    interpolate_latents = EncoderModule.interpolate_latents

    def __init__(self, cf):
        super().__init__()
        self.cf = cf
        self.num_healpix_cells = CELLS
        self.ae_local_engine = LocalAssimilationEngine(cf)
        self.ae_local_global_engine = Local2GlobalAssimilationEngine(cf)

    def forward(self, *args):
        # as EncoderModule.forward: one checkpoint around the whole local assimilation
        return checkpoint(self.assimilate_local_project_chunked, *args, use_reentrant=False)[0]


def _config(**options):
    return OmegaConf.create(
        {
            "healpix_level": LEVEL,
            "ae_local_dim_embed": 16,
            "ae_local_num_blocks": 2,
            "ae_local_num_heads": 2,
            "ae_local_dropout_rate": 0.0,
            "ae_local_with_qk_lnorm": True,
            "ae_local_num_queries": 1,
            "ae_global_dim_embed": 32,
            "ae_adapter_embed": 8,
            "ae_adapter_num_heads": 2,
            "ae_adapter_with_residual": True,
            "ae_adapter_with_qk_lnorm": True,
            "ae_adapter_dropout_rate": 0.0,
            "with_flash_attention": True,
            "attention_dtype": "fp32",
            "norm_type": "LayerNorm",
            "norm_eps": 1e-4,
            "mlp_norm_eps": 1e-5,
            "latent_noise_kl_weight": 0.0,
            **options,
        }
    )


def _cell_lens(layout):
    g = torch.Generator().manual_seed(1)
    if layout == "random":
        cell_lens = torch.randint(0, 6, (SAMPLES * CELLS,), generator=g, dtype=torch.int32)
        cell_lens[12:18] = 0  # a whole chunk of 8 equal ones in the first sample
        return cell_lens
    cell_lens = torch.zeros(SAMPLES * CELLS, dtype=torch.int32)
    full, sparse, cells = {"full_first": (0, 1, (40, 47)), "full_second": (1, 0, (0, 5))}[layout]
    cell_lens[full * CELLS : (full + 1) * CELLS] = 3
    cell_lens[[sparse * CELLS + c for c in cells]] = 1
    return cell_lens


def _run(cf, layout="random"):
    torch.manual_seed(0)
    encoder = Encoder(cf)
    calls = []
    encoder.ae_local_engine.register_forward_hook(lambda *_: calls.append(1))

    g = torch.Generator().manual_seed(1)
    cell_lens = _cell_lens(layout)
    tokens = torch.randn(int(cell_lens.sum()), 16, generator=g, requires_grad=True)
    tokens_global = torch.randn(SAMPLES * CELLS, 1, 32, generator=g, requires_grad=True)
    q_cells_lens = torch.ones(CELLS + 1, dtype=torch.int32)
    q_cells_lens[0] = 0

    out, _ = encoder.assimilate_local_project_chunked(
        tokens, tokens_global, cell_lens, q_cells_lens
    )
    num_calls = len(calls)
    (out * torch.randn(out.shape, generator=g)).sum().backward()
    grads = {n: p.grad for n, p in encoder.named_parameters()}
    return out, tokens.grad, tokens_global.grad, grads, num_calls


@pytest.mark.parametrize("layout", ["random", "full_first", "full_second"])
@pytest.mark.parametrize("outer", [False, True])
def test_ae_local_num_chunks(monkeypatch, outer, layout):
    monkeypatch.setattr(attention, "flash_attn_varlen_func", _varlen)
    off = _run(_config(ae_local_checkpoint_outer=outer), layout)
    on = _run(_config(ae_local_checkpoint_outer=outer, ae_local_num_chunks=8), layout)

    assert (off[-1], on[-1]) == ({"random": 4}.get(layout, 3), 8 * SAMPLES)
    for a, b in zip(off[:3], on[:3], strict=True):
        torch.testing.assert_close(a, b)
    assert off[3].keys() == on[3].keys()
    for name, grad in off[3].items():
        torch.testing.assert_close(grad, on[3][name], msg=name)


def _rank(rank, store, out):
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        "gloo",
        init_method=f"file://{store}",
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=60),
    )
    attention.flash_attn_varlen_func = _varlen
    torch.set_num_threads(1)
    torch.manual_seed(0)
    encoder = Encoder(_config(ae_local_checkpoint_outer=True, ae_local_num_chunks=8))
    shard_types = (MLP, MultiSelfAttentionHeadVarlen, MultiCrossAttentionHeadVarlenSlicedQ)
    for engine in (encoder.ae_local_engine, encoder.ae_local_global_engine):
        for module in engine.modules():
            if isinstance(module, shard_types):  # as init_model_and_shard
                fully_shard(module)
    fully_shard(encoder)
    calls = []
    encoder.ae_local_engine.register_forward_hook(lambda *_: calls.append(1))

    g = torch.Generator().manual_seed(1)
    cell_lens = torch.randint(1, 6, (SAMPLES * CELLS,), generator=g, dtype=torch.int32)
    if rank == 1:  # tokens in 2 cells only, fewer than the 16 chunks
        cell_lens[:] = 0
        cell_lens[[3, 30]] = 1
    tokens = torch.randn(int(cell_lens.sum()), 16, generator=g)
    tokens_global = torch.randn(SAMPLES * CELLS, 1, 32, generator=g)
    q_cells_lens = torch.ones(CELLS + 1, dtype=torch.int32)
    q_cells_lens[0] = 0
    out_global = encoder(tokens, tokens_global, cell_lens, q_cells_lens)
    num_calls = len(calls)  # the backward runs them again (checkpoint)
    out_global.square().sum().backward()
    torch.save({"calls": num_calls, "out": out_global.detach()}, f"{out}_{rank}.pt")
    dist.destroy_process_group()


def test_ae_local_num_chunks_same_calls_on_all_ranks(tmp_path, monkeypatch):
    # the ranks stay on the CPU also on a node with GPUs (FSDP would pick CUDA, one GPU for both)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    out = tmp_path / "rank"
    torch.multiprocessing.spawn(_rank, args=(tmp_path / "store", out), nprocs=2, join=True)
    results = [torch.load(f"{out}_{rank}.pt") for rank in range(2)]
    assert [r["calls"] for r in results] == [2, 2]
    assert all(torch.isfinite(r["out"]).all() for r in results)
