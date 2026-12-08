# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""`fsdp_shard_embeds`: each stream embedding as its own FSDP unit.

Two ranks (gloo on the CPU, spawned processes) embed three streams as the encoder does, inside
one checkpoint: a StreamEmbedTransformer in chunks with a checkpoint per chunk (as the
performance configuration), a StreamEmbedLinear and an Identity (diagnostic stream). The ranks
embed different numbers of patches, one of them as few as a spoofed source. With the option the
loss and every gradient must be the same bytes as with the embeddings in the root FSDP group,
and right after the forward the embedding weights must be sharded again, while the root keeps
its own weights gathered.
"""

import datetime
import gc
import os

import torch
import torch.distributed as dist
from torch.distributed.fsdp import OffloadPolicy, fully_shard, register_fsdp_forward_method
from torch.distributed.tensor import DTensor
from torch.utils.checkpoint import checkpoint

from weathergen.model import attention
from weathergen.model.embeddings import StreamEmbedLinear, StreamEmbedTransformer
from weathergen.model.model_interface import shard_stream_embeds

PATCHES = ((6, 5), (2, 2))  # (transformer, linear) patches per rank


def _attention(qs, ks, vs, softcap=0.0, dropout_p=0.0):
    # stand-in for flash_attn_func on the CPU, layout (batch, seq, heads, dim)
    out = torch.nn.functional.scaled_dot_product_attention(
        qs.transpose(1, 2), ks.transpose(1, 2), vs.transpose(1, 2)
    )
    return out.transpose(1, 2).float()


class EmbedEngine(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embeds = torch.nn.ModuleDict(
            {
                "geo": StreamEmbedTransformer(
                    "channels", 3, 4, 5, 8, 16, 1, 2, num_chunks=2, checkpoint_chunks=True
                ),
                "obs": StreamEmbedLinear(12, 16),
                "diagnostic": torch.nn.Identity(),
            }
        )


class Root(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_engine = EmbedEngine()
        self.head = torch.nn.Linear(16, 1)

    def _embed(self, x_geo, x_obs):
        embeds = self.embed_engine.embeds
        return torch.cat([embeds["geo"](x_geo).flatten(0, 1), embeds["obs"](x_obs).flatten(0, 1)])

    def forward(self, x_geo, x_obs):
        tokens = checkpoint(self._embed, x_geo, x_obs, use_reentrant=False)
        return self.head(tokens).square().mean()


def _run(rank, world_size, store, out, shard):
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        "gloo",
        init_method=f"file://{store}",
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(seconds=60),
    )
    attention.flash_attn_func = _attention
    torch.manual_seed(0)
    root = Root()
    if shard:
        shard_stream_embeds(root.embed_engine, OffloadPolicy())
    fully_shard(root)
    for embed in root.embed_engine.embeds.values():  # as init_model_and_shard
        for method in ("forward_channels", "forward_columns"):
            if hasattr(embed, method):
                register_fsdp_forward_method(embed, method)

    torch.manual_seed(1 + rank)
    n_geo, n_obs = PATCHES[rank]
    loss = root(torch.randn(n_geo, 4, 5), torch.randn(n_obs, 3, 4))
    sharded = {
        name: isinstance(getattr(root.embed_engine.embeds[name], attr).weight, DTensor)
        for name, attr in (("geo", "unembed"), ("obs", "layer"))
    }
    sharded["root"] = isinstance(root.head.weight, DTensor)
    loss.backward()
    grads = {n: p.grad.full_tensor() for n, p in root.named_parameters()}
    losses = [torch.zeros(()) for _ in range(world_size)]
    dist.all_gather(losses, loss.detach())
    if rank == 0:
        torch.save({"losses": losses, "grads": grads, "sharded": sharded}, out)
    # the FSDP state (in reference cycles) holds the process group: free it so that
    # destroy_process_group() stops the gloo threads, which abort the rank if alive at exit
    del root, loss
    gc.collect()
    dist.destroy_process_group()


def _spawn(tmp_path, shard):
    out = tmp_path / f"shard_{shard}.pt"
    args = (2, tmp_path / f"store_{shard}", out, shard)
    torch.multiprocessing.spawn(_run, args=args, nprocs=2, join=True)
    return torch.load(out)


def test_fsdp_shard_embeds(tmp_path, monkeypatch):
    # the ranks stay on the CPU also on a node with GPUs (FSDP would pick CUDA, one GPU for both)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    off, on = _spawn(tmp_path, False), _spawn(tmp_path, True)

    assert off["sharded"] == {"geo": False, "obs": False, "root": False}
    assert on["sharded"] == {"geo": True, "obs": True, "root": False}
    assert all(torch.equal(a, b) for a, b in zip(off["losses"], on["losses"], strict=True))
    assert off["grads"].keys() == on["grads"].keys()
    for name, grad in off["grads"].items():
        assert torch.equal(grad, on["grads"][name]), name
