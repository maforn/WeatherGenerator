# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""`fsdp_shard_embeds`: each stream embedding as its own FSDP unit, and
`fsdp_shard_embeds_bf16`: the linear ones with bf16 weights.

Two ranks (gloo on the CPU, spawned processes) embed four streams as the encoder does, inside
one checkpoint: a StreamEmbedTransformer in chunks with a checkpoint per chunk (as the
performance configuration), a StreamEmbedLinear, a second one that runs twice in the step and an
Identity (diagnostic stream). The ranks embed different numbers of patches, one of them as few
as a spoofed source. Over two steps with an optimizer step between them, the losses and every
gradient must be the same bytes as with the embeddings in the root FSDP group, and both ranks
must make the same all-gathers and reduce-scatters. Right after the forward the embedding
weights must be sharded again, while the root keeps its own weights gathered. Under bf16
autocast, with `fsdp_shard_embeds_bf16` the linear embeddings must run on bf16 weights (the
autocast casts of the fp32 ones) and the transformer on fp32 weights.
"""

import datetime
import functools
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

PATCHES = ((6, 5, 3), (2, 2, 2))  # (transformer, linear, linear run twice) patches per rank
SHAPES = ((4, 5), (3, 4), (2, 3))  # patch shapes, the same order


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
                "twice": StreamEmbedLinear(6, 16),
                "diagnostic": torch.nn.Identity(),
            }
        )


class Root(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_engine = EmbedEngine()
        self.head = torch.nn.Linear(16, 1)

    def _embed(self, x_geo, x_obs, x_twice):
        embeds = self.embed_engine.embeds
        tokens = [embeds["geo"](x_geo), embeds["obs"](x_obs)]
        tokens += [embeds["twice"](x) for x in x_twice.tensor_split(2)]
        return torch.cat([t.flatten(0, 1) for t in tokens])

    def forward(self, *xs):
        tokens = checkpoint(self._embed, *xs, use_reentrant=False)
        return self.head(tokens).square().mean()


def _log_collectives():
    # the all-gathers and reduce-scatters FSDP makes, in order
    log = []
    all_gather, reduce_scatter = dist.all_gather_into_tensor, dist.reduce_scatter_tensor

    def logged_all_gather(output_tensor, input_tensor, **kwargs):
        log.append(("all_gather", input_tensor.dtype, input_tensor.numel()))
        return all_gather(output_tensor, input_tensor, **kwargs)

    def logged_reduce_scatter(output, input, **kwargs):
        log.append(("reduce_scatter", input.dtype, input.numel()))
        return reduce_scatter(output, input, **kwargs)

    dist.all_gather_into_tensor = logged_all_gather
    dist.reduce_scatter_tensor = logged_reduce_scatter
    return log


def _run(rank, world_size, store, out, mode, mixed_precision):
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        "gloo",
        init_method=f"file://{store}",
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(seconds=60),
    )
    attention.flash_attn_func = _attention
    collectives = _log_collectives()
    torch.manual_seed(0)
    root = Root()
    if mode != "root":
        shard_stream_embeds(root.embed_engine, OffloadPolicy(), linear_bf16=mode == "bf16")
    fully_shard(root)
    embeds = root.embed_engine.embeds
    for embed in embeds.values():  # as init_model_and_shard
        for method in ("forward_channels", "forward_columns"):
            if hasattr(embed, method):
                register_fsdp_forward_method(embed, method)

    # the weights each embedding runs on, at every call (forward and recompute)
    layers = {"geo": embeds["geo"].embed} | {name: embeds[name].layer for name in ("obs", "twice")}
    weights = []

    def record(name, module, args):
        weights.append((name, layers[name].weight.detach().clone()))

    for name in layers:
        embeds[name].register_forward_pre_hook(functools.partial(record, name))

    optimizer = torch.optim.SGD(root.parameters(), lr=0.1)
    torch.manual_seed(1 + rank)
    losses, grads, sharded = [], [], []
    for _ in range(2):
        xs = [torch.randn(n, *shape) for n, shape in zip(PATCHES[rank], SHAPES, strict=True)]
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=mixed_precision):
            loss = root(*xs)
        sharded.append({name: isinstance(layer.weight, DTensor) for name, layer in layers.items()})
        sharded[-1]["root"] = isinstance(root.head.weight, DTensor)
        loss.backward()
        losses.append(loss.detach())
        grads.append({n: p.grad.full_tensor() for n, p in root.named_parameters()})
        optimizer.step()
        optimizer.zero_grad()
    result = {"losses": losses, "grads": grads, "sharded": sharded, "weights": weights}
    torch.save(result | {"collectives": collectives}, f"{out}_{rank}.pt")
    # the FSDP state (in reference cycles) holds the process group: free it so that
    # destroy_process_group() stops the gloo threads, which abort the rank if alive at exit
    layers.clear()
    del root, embeds, loss, optimizer
    gc.collect()
    dist.destroy_process_group()


def _spawn(tmp_path, mode, mixed_precision):
    out = tmp_path / f"{mode}_{mixed_precision}"
    args = (2, tmp_path / f"store_{mode}_{mixed_precision}", out, mode, mixed_precision)
    torch.multiprocessing.spawn(_run, args=args, nprocs=2, join=True)
    return [torch.load(f"{out}_{rank}.pt") for rank in range(2)]


def _assert_ranks(ranks, embeds_sharded):
    # after each forward: the embeddings sharded as their own units, the root gathered; and
    # both ranks made the same collectives
    sharded = dict.fromkeys(("geo", "obs", "twice"), embeds_sharded) | {"root": False}
    for rank in ranks:
        assert rank["sharded"] == [sharded, sharded]
    assert ranks[0]["collectives"] == ranks[1]["collectives"]


def _assert_same_steps(a, b):
    # the same losses and fp32 gradients, on both ranks and both steps
    for rank_a, rank_b in zip(a, b, strict=True):
        assert all(map(torch.equal, rank_a["losses"], rank_b["losses"]))
        for grads_a, grads_b in zip(rank_a["grads"], rank_b["grads"], strict=True):
            assert grads_a.keys() == grads_b.keys()
            for name, grad in grads_a.items():
                assert grad.dtype == grads_b[name].dtype == torch.float32, name
                assert torch.equal(grad, grads_b[name]), name


def test_fsdp_shard_embeds(tmp_path, monkeypatch):
    # the ranks stay on the CPU also on a node with GPUs (FSDP would pick CUDA, one GPU for both)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    off, on = _spawn(tmp_path, "root", False), _spawn(tmp_path, "shard", False)

    _assert_ranks(off, False)
    _assert_ranks(on, True)
    _assert_same_steps(off, on)


def test_fsdp_shard_embeds_bf16(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    off, on, bf16 = (_spawn(tmp_path, mode, True) for mode in ("root", "shard", "bf16"))

    _assert_ranks(off, False)
    _assert_ranks(on, True)
    _assert_ranks(bf16, True)
    _assert_same_steps(off, on)
    _assert_same_steps(off, bf16)

    # the same collectives as with fsdp_shard_embeds, the linear embeddings' all-gathers in bf16
    shard_log, bf16_log = on[0]["collectives"], bf16[0]["collectives"]
    assert [(op, n) for op, _, n in shard_log] == [(op, n) for op, _, n in bf16_log]
    assert {dtype for _, dtype, _ in shard_log} == {torch.float32}
    assert ("all_gather", torch.bfloat16) in {(op, dtype) for op, dtype, _ in bf16_log}

    # the linear embeddings run on the bf16 casts of the fp32 weights, the transformer on those
    for rank_off, rank_bf16 in zip(off, bf16, strict=True):
        for (name, weight), (name_bf16, weight_bf16) in zip(
            rank_off["weights"], rank_bf16["weights"], strict=True
        ):
            dtype = torch.float32 if name == "geo" else torch.bfloat16
            assert name == name_bf16
            assert weight_bf16.dtype == dtype, name
            assert torch.equal(weight_bf16, weight.to(dtype)), name
