"""checkpoint_layers under FSDP2: per-layer, per-block and nested checkpoints, with and without an
outer checkpoint around the whole engine (fe_checkpoint_per_step, which calls
forward_hooks_in_recompute as Model does), give the gradients of the same FSDP model without
any checkpoint, in float32 and with bf16 mixed precision (inputs cast to bf16 by FSDP, under
autocast as in the trainer).

The engine runs several times per step (forecast steps). In the backward FSDP skips the
pre-forward hook (all-gather, input cast) of modules already in their backward from a later
step; the recompute of an earlier step then ran on sharded weights ("got mixed torch.Tensor and
DTensor") or on float32 inputs (after the float32 norm). Runs on CPU with two gloo ranks.
"""

import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

# flash_attn is GPU-only; skip entire module if not available (e.g. macOS)
pytest.importorskip("flash_attn", reason="flash_attn required (GPU-only)")

from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402

from weathergen.model.attention import MultiSelfAttentionHead  # noqa: E402
from weathergen.model.engines import checkpoint_layers, forward_hooks_in_recompute  # noqa: E402
from weathergen.model.layers import MLP  # noqa: E402

DIM, NUM_BLOCKS, NUM_STEPS, WORLD = 16, 6, 2, 2


class Attention(MultiSelfAttentionHead):
    """Stands in for the attention layer (it starts a block in checkpoint_layers) on CPU."""

    def __init__(self):
        torch.nn.Module.__init__(self)
        self.proj = torch.nn.Linear(DIM, DIM)

    def forward(self, x, **kwargs):
        return x + torch.tanh(self.proj(x))


class Float32Norm(torch.nn.Module):
    """Stands in for fe_layer_norm_after_blocks: a parameter-free norm that autocast runs in
    float32, so the next block gets a float32 input that its FSDP hook casts to bf16."""

    def forward(self, x, **kwargs):
        return torch.nn.functional.layer_norm(x.float(), x.shape[-1:])


class Engine(torch.nn.Module):
    def __init__(self, per_block, blocks_per_checkpoint, nested):
        super().__init__()
        self.blocks = torch.nn.ModuleList()
        for i in range(NUM_BLOCKS):
            self.blocks.append(Attention())
            self.blocks.append(MLP(DIM, DIM, with_residual=True))
            if i == 2:
                self.blocks.append(Float32Norm())
        self.per_block, self.n, self.nested = per_block, blocks_per_checkpoint, nested

    def forward(self, x):
        if self.per_block is None:  # reference: no checkpoint
            for block in self.blocks:
                x = block(x)
            return x
        return checkpoint_layers(
            self.blocks, self.per_block, x, blocks_per_checkpoint=self.n, nested=self.nested
        )


class Model(torch.nn.Module):
    def __init__(self, outer, *args):
        super().__init__()
        self.engine, self.outer = Engine(*args), outer

    def _step_checkpointed(self, x):
        forward_hooks_in_recompute(self.engine)
        return self.engine(x)

    def forward(self, x):
        for _ in range(NUM_STEPS):
            if self.outer:
                x = checkpoint(self._step_checkpointed, x, use_reentrant=False)
            else:
                x = self.engine(x)
        return x


# (outer checkpoint, per_block, blocks_per_checkpoint, nested)
LAYOUTS = [
    (False, False, 1, False),
    (False, True, 2, False),
    (True, False, 1, False),
    (True, True, 1, False),
    (True, True, 2, False),
    (False, True, 2, True),
    (True, True, 2, True),
    (True, True, 3, True),
    (True, True, 4, True),
]


def _sharded_grads(layout, x, reshard_after_forward, mp_policy):
    torch.manual_seed(0)
    model = Model(*layout)
    for module in model.engine.blocks:
        if isinstance(module, Float32Norm):
            continue
        fully_shard(module, reshard_after_forward=reshard_after_forward, mp_policy=mp_policy)
    fully_shard(model, mp_policy=mp_policy)
    # bf16 as in the trainer: FSDP mixed precision under autocast
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=mp_policy.param_dtype is not None):
        y = model(x.clone().requires_grad_())
    y.float().square().sum().backward()
    return [p.grad.full_tensor() for p in model.parameters()]


def _worker(rank, port, layout, reshard_after_forward, bf16, errors):
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD
    )
    try:
        mp_policy = (
            MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
            if bf16
            else MixedPrecisionPolicy()
        )
        x = torch.randn(8, DIM, generator=torch.Generator().manual_seed(1))
        reference = _sharded_grads((False, None, 1, False), x, reshard_after_forward, mp_policy)
        grads = _sharded_grads(layout, x, reshard_after_forward, mp_policy)
        for g, r in zip(grads, reference, strict=True):
            torch.testing.assert_close(g, r)
    except Exception as e:  # noqa: BLE001 - reported to the parent process
        errors.append(f"rank {rank}: {type(e).__name__}: {str(e).splitlines()[0][:200]}")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("bf16", [False, True])
@pytest.mark.parametrize("reshard_after_forward", [False, True])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_checkpoint_layers_fsdp(layout, reshard_after_forward, bf16):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    with mp.Manager() as manager:
        errors = manager.list()
        mp.spawn(_worker, args=(port, layout, reshard_after_forward, bf16, errors), nprocs=WORLD)
        assert not list(errors), "\n".join(errors)
