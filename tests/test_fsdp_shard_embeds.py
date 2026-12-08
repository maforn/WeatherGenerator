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
from torch.distributed.fsdp._fully_shard import _fsdp_param_group
from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup
from torch.distributed.fsdp._fully_shard._fsdp_state import FSDPState
from torch.distributed.tensor import DTensor
from torch.utils.checkpoint import checkpoint

from weathergen.model import attention
from weathergen.model.embeddings import StreamEmbedLinear, StreamEmbedTransformer
from weathergen.model.model_interface import shard_stream_embeds

PATCHES = ((6, 5), (2, 2))  # (transformer, linear) patches per rank
STEPS_PATCHES = ((6, 5), (1, 2))  # rank 1: one geo patch, obs as a spoofed source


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


class Partial(torch.nn.Module):
    # an embedding with a parameter that it uses only on some steps
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(12, 16)
        self.offset = torch.nn.Parameter(torch.zeros(16))
        self.use_offset = True

    def forward(self, x):
        x = self.layer(x.flatten(-2, -1)).unsqueeze(0)
        return x + self.offset if self.use_offset else x


class RootWithPartial(Root):
    def __init__(self):
        super().__init__()
        self.embed_engine.embeds["partial"] = Partial()

    def _embed(self, x_geo, x_obs):
        tokens = super()._embed(x_geo, x_obs)
        # last, so its backward runs first: its offset gets its gradient before the recompute
        partial = self.embed_engine.embeds["partial"](x_obs).flatten(0, 1)
        return torch.cat([tokens, partial])


def _log_fsdp(log):
    """Log FSDP's all-gathers and reduce-scatters (by their first parameter), the pre- and
    post-backward of the units and the final callback."""

    def wrap(owner, name, label):
        original = getattr(owner, name)

        def wrapped(first, *args, **kwargs):
            log.append((name, label(first)))
            return original(first, *args, **kwargs)

        setattr(owner, name, wrapped)

    wrap(_fsdp_param_group, "foreach_all_gather", lambda fsdp_params: fsdp_params[0]._param_fqn)
    wrap(_fsdp_param_group, "foreach_reduce", lambda fsdp_params: fsdp_params[0]._param_fqn)
    wrap(FSDPParamGroup, "pre_backward", lambda group: group._module_fqn)
    wrap(FSDPParamGroup, "post_backward", lambda group: group._module_fqn)
    wrap(FSDPState, "_root_post_backward_final_callback", lambda state: "")


def _run_steps(rank, store, out, early_reduce):
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        "gloo",
        init_method=f"file://{store}",
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=60),
    )
    attention.flash_attn_func = _attention
    log = []
    _log_fsdp(log)
    torch.manual_seed(0)
    root = RootWithPartial()
    shard_stream_embeds(root.embed_engine, OffloadPolicy(), early_reduce)
    fully_shard(root)
    for embed in root.embed_engine.embeds.values():  # as init_model_and_shard
        for method in ("forward_channels", "forward_columns"):
            if hasattr(embed, method):
                register_fsdp_forward_method(embed, method)
    optimizer = torch.optim.SGD(root.parameters(), lr=0.1)

    torch.manual_seed(1 + rank)
    n_geo, n_obs = STEPS_PATCHES[rank]
    steps = []
    for step in range(2):
        log.clear()
        root.embed_engine.embeds["partial"].use_offset = step == 1
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = root(torch.randn(n_geo, 4, 5), torch.randn(n_obs, 3, 4))
        loss.backward()
        grads = {n: p.grad.full_tensor() for n, p in root.named_parameters() if p.grad is not None}
        steps.append({"loss": loss.detach(), "grads": grads, "log": list(log)})
        optimizer.step()
        optimizer.zero_grad()
    weights = {n: p.full_tensor() for n, p in root.named_parameters()}
    torch.save({"steps": steps, "weights": weights}, f"{out}_{rank}.pt")
    # the FSDP state (in reference cycles) holds the process group: free it so that
    # destroy_process_group() stops the gloo threads, which abort the rank if alive at exit
    del root, embed, loss, optimizer
    gc.collect()
    dist.destroy_process_group()


def _spawn_steps(tmp_path, early_reduce):
    out = tmp_path / f"steps_{early_reduce}"
    args = (tmp_path / f"store_steps_{early_reduce}", out, early_reduce)
    torch.multiprocessing.spawn(_run_steps, args=args, nprocs=2, join=True)
    return [torch.load(f"{out}_{rank}.pt") for rank in range(2)]


def test_fsdp_shard_embeds_early_reduce(tmp_path, monkeypatch):
    """`fsdp_shard_embeds_early_reduce`: two steps under CPU autocast with an SGD step between,
    on ranks with different numbers of patches (rank 1: one geo patch, so no chunks, and two obs
    patches as a spoofed source). Losses, gradients and weights must be the same bytes as
    without the option, and both ranks must make the same FSDP calls in the same order. Each
    embedding must be resharded and reduced once per step, in the backward before the final
    callback. Only partial on step 0 is left to the final callback: its offset gets no
    gradient there."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    late, early = _spawn_steps(tmp_path, False), _spawn_steps(tmp_path, True)

    for run in (late, early):
        assert [s["log"] for s in run[0]["steps"]] == [s["log"] for s in run[1]["steps"]]
    for rank in range(2):
        for a, b in zip(late[rank]["steps"], early[rank]["steps"], strict=True):
            assert torch.equal(a["loss"], b["loss"])
            assert a["grads"].keys() == b["grads"].keys()
            for name, grad in a["grads"].items():
                assert torch.equal(grad, b["grads"][name]), name
        for name, weight in late[rank]["weights"].items():
            assert torch.equal(weight, early[rank]["weights"][name]), name

    embeds = "embed_engine.embeds."
    callback = ("_root_post_backward_final_callback", "")
    for step, s in enumerate(early[0]["steps"]):
        log = s["log"]
        for unit in ("geo", "obs", "partial"):
            calls = [i for i, event in enumerate(log) if event == ("post_backward", embeds + unit)]
            assert len(calls) == 1 and log[calls[0] + 1][0] == "foreach_reduce", (step, unit)
            in_backward = unit != "partial" or step == 1
            assert (calls[0] < log.index(callback)) == in_backward, (step, unit)
        # obs runs its backward before geo: it is resharded before the backward of geo starts
        obs_done = log.index(("post_backward", embeds + "obs"))
        assert obs_done < log.index(("pre_backward", embeds + "geo"))
