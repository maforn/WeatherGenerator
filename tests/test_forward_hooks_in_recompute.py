# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""`forward_hooks_in_recompute` must leave FSDP's state as a plain backward does.

The local engine runs once per chunk of cells, each in its own checkpoint
(ae_local_checkpoint_outer, checkpoint_per_block), with its blocks as FSDP units as in
init_model_and_shard, on two gloo ranks. After every backward FSDP's forward root must be
cleared again (else the next forward skips the root's pre-forward, which orders the first
all-gathers after the optimizer step), and the losses and weights after two SGD steps must be
the same bytes as without the outer checkpoint.
"""

import datetime
import os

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

LEVEL = 1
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
    # the parts of EncoderModule that the local assimilation uses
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


def _config(outer):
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
            "checkpoint_per_block": True,
            "ae_local_checkpoint_outer": outer,
        }
    )


def _rank(rank, store, out, outer):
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
    encoder = Encoder(_config(outer))
    shard_types = (MLP, MultiSelfAttentionHeadVarlen, MultiCrossAttentionHeadVarlenSlicedQ)
    for engine in (encoder.ae_local_engine, encoder.ae_local_global_engine):
        for module in engine.modules():
            if isinstance(module, shard_types):  # as init_model_and_shard
                fully_shard(module)
    fully_shard(encoder)
    optimizer = torch.optim.SGD(encoder.parameters(), lr=1e-2)
    state = encoder._get_fsdp_state()._state_ctx

    g = torch.Generator().manual_seed(1 + rank)
    q_cells_lens = torch.ones(CELLS + 1, dtype=torch.int32)
    q_cells_lens[0] = 0
    roots, losses = [], []
    for _ in range(2):
        cell_lens = torch.randint(1, 6, (CELLS,), generator=g, dtype=torch.int32)
        tokens = torch.randn(int(cell_lens.sum()), 16, generator=g)
        tokens_global = torch.randn(CELLS, 1, 32, generator=g)
        out_global = encoder(tokens, tokens_global, cell_lens, q_cells_lens)
        loss = (out_global * torch.randn(out_global.shape, generator=g)).sum()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        roots.append(state.iter_forward_root is None)
        losses.append(loss.detach())
    weights = {n: p.full_tensor() for n, p in encoder.named_parameters()}
    torch.save({"roots": roots, "losses": losses, "weights": weights}, f"{out}_{rank}.pt")
    dist.destroy_process_group()


def _spawn(tmp_path, outer):
    out = tmp_path / f"outer_{outer}"
    args = (tmp_path / f"store_{outer}", out, outer)
    torch.multiprocessing.spawn(_rank, args=args, nprocs=2, join=True)
    return [torch.load(f"{out}_{rank}.pt") for rank in range(2)]


def test_forward_hooks_in_recompute(tmp_path, monkeypatch):
    # the ranks stay on the CPU also on a node with GPUs (FSDP would pick CUDA, one GPU for both)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    off, on = _spawn(tmp_path, False), _spawn(tmp_path, True)

    for rank in range(2):
        assert on[rank]["roots"] == [True, True] == off[rank]["roots"]  # root cleared
        assert all(map(torch.equal, off[rank]["losses"], on[rank]["losses"]))
        for name, weight in off[rank]["weights"].items():
            assert torch.equal(weight, on[rank]["weights"][name]), name
