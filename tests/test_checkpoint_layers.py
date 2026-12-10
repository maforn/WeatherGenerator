"""checkpoint_layers under FSDP2: per-layer, per-block and nested checkpoints, with and without an
outer checkpoint around the whole engine (fe_checkpoint_per_step), give the gradients of the
plain, uncheckpointed model.

The engine runs several times per step (forecast steps). Before the fix in _run_layers, an outer
checkpoint over single-layer checkpoints failed in the first backward with "got mixed
torch.Tensor and DTensor": the outer recompute ran a layer whose weights the backward of the
later forecast step had already resharded. Runs on CPU with two gloo ranks.
"""

import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

# flash_attn is GPU-only; skip entire module if not available (e.g. macOS)
pytest.importorskip("flash_attn_interface", reason="flash_attn required (GPU-only)")

from torch.distributed.fsdp import fully_shard  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402

from weathergen.model.attention import MultiSelfAttentionHead  # noqa: E402
from weathergen.model.engines import checkpoint_layers  # noqa: E402
from weathergen.model.layers import MLP  # noqa: E402

DIM, NUM_BLOCKS, NUM_STEPS, WORLD = 16, 6, 2, 2


class Attention(MultiSelfAttentionHead):
    """Stands in for the attention layer (it starts a block in checkpoint_layers) on CPU."""

    def __init__(self):
        torch.nn.Module.__init__(self)
        self.proj = torch.nn.Linear(DIM, DIM)

    def forward(self, x, *args):
        return x + torch.tanh(self.proj(x))


class Engine(torch.nn.Module):
    def __init__(self, per_block, blocks_per_checkpoint, nested):
        super().__init__()
        self.blocks = torch.nn.ModuleList()
        for _ in range(NUM_BLOCKS):
            self.blocks.append(Attention())
            self.blocks.append(MLP(DIM, DIM, with_residual=True))
        self.kwargs = dict(blocks_per_checkpoint=blocks_per_checkpoint)
        if nested:
            self.kwargs["nested"] = True
        self.per_block = per_block

    def forward(self, x):
        return checkpoint_layers(self.blocks, self.per_block, x, **self.kwargs)


class Model(torch.nn.Module):
    def __init__(self, outer, *args):
        super().__init__()
        self.engine, self.outer = Engine(*args), outer

    def forward(self, x):
        for _ in range(NUM_STEPS):
            x = checkpoint(self.engine, x, use_reentrant=False) if self.outer else self.engine(x)
        return x


# (outer checkpoint, per_block, blocks_per_checkpoint, nested)
LAYOUTS = [
    (False, False, 1, False),
    (True, False, 1, False),
    (True, True, 1, False),
    (True, True, 2, False),
    (False, True, 2, True),
    (True, True, 2, True),
    (True, True, 3, True),
    (True, True, 4, True),
]


def _grads(model, x):
    model(x).square().sum().backward()
    return [
        p.grad.full_tensor() if hasattr(p.grad, "full_tensor") else p.grad
        for p in model.parameters()
    ]


def _worker(rank, port, layout, reshard_after_forward, errors):
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD
    )
    try:
        x = torch.randn(8, DIM, generator=torch.Generator().manual_seed(1))
        torch.manual_seed(0)
        reference = _grads(Model(False, False, 1, False), x.clone().requires_grad_())

        torch.manual_seed(0)
        model = Model(*layout)
        for module in model.engine.blocks:
            fully_shard(module, reshard_after_forward=reshard_after_forward)
        fully_shard(model)
        grads = _grads(model, x.clone().requires_grad_())
        for g, r in zip(grads, reference, strict=True):
            torch.testing.assert_close(g, r)
    except Exception as e:  # noqa: BLE001 - reported to the parent process
        errors.append(f"rank {rank}: {type(e).__name__}: {e}")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("reshard_after_forward", [False, True])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_checkpoint_layers_fsdp(layout, reshard_after_forward):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    with mp.Manager() as manager:
        errors = manager.list()
        mp.spawn(_worker, args=(port, layout, reshard_after_forward, errors), nprocs=WORLD)
        assert not list(errors), "\n".join(errors)
