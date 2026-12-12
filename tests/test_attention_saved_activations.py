"""MultiSelfAttentionHead.saved_activations (fe_offload_attention_keep) under AsyncCpuOffload:
"flash_inputs" and "proj_outputs" give the gradients of the layer without offload and without
selection, bitwise, in float32 and under bf16 autocast, with and without 2D RoPE; and they keep
exactly the tensors they name.

Runs on CPU: flash attention is replaced by an autograd function that saves what flash_attn_func
saves (q, k, v, the output with padding, logsumexp) and returns a view of the output, and the
host copies by clones.
"""

import math

import pytest
import torch

pytest.importorskip("flash_attn", reason="flash_attn required (GPU-only)")

import weathergen.model.attention as attention  # noqa: E402
from weathergen.model.activation_offload import AsyncCpuOffload  # noqa: E402

B, S, DIM, HEADS = 1, 24, 32, 4


def _attend(q, k, v):
    qh, kh, vh = (t.transpose(1, 2).float() for t in (q, k, v))  # (B, H, S, D)
    scores = qh @ kh.transpose(-1, -2) / math.sqrt(q.shape[-1])
    lse = torch.logsumexp(scores, dim=-1)
    out = (torch.softmax(scores, dim=-1) @ vh).transpose(1, 2).to(q.dtype)
    return out, lse


class _Flash(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        out, lse = _attend(q, k, v)
        out_padded = out.contiguous()
        ctx.save_for_backward(q, k, v, out_padded, lse)
        return out_padded[..., : q.shape[-1]]

    @staticmethod
    def backward(ctx, grad):
        q, k, v, _, _ = ctx.saved_tensors
        with torch.enable_grad():
            inputs = [t.detach().requires_grad_() for t in (q, k, v)]
            out, _ = _attend(*inputs)
            return torch.autograd.grad(out, inputs, grad)


def _flash_attn_func(q, k, v, softcap=0.0, dropout_p=0.0):
    return _Flash.apply(q, k, v)


@pytest.fixture(autouse=True)
def cpu_stand_ins(monkeypatch):
    monkeypatch.setattr(attention, "flash_attn_func", _flash_attn_func)
    packs = []
    monkeypatch.setattr(AsyncCpuOffload, "_worth_copying", lambda self, t: t.numel() > 0)

    def to_host(self, t):
        packs.append((tuple(t.shape), t.dtype))
        return t.detach().clone(), None

    monkeypatch.setattr(AsyncCpuOffload, "_copy_to_host", to_host)
    monkeypatch.setattr(AsyncCpuOffload, "_copy_to_device", lambda self, cpu, copied, dev: cpu)
    return packs


def _run(keep, bf16, rope, offload):
    torch.manual_seed(0)
    layer = attention.MultiSelfAttentionHead(
        DIM,
        HEADS,
        with_2d_rope=rope,
        attention_dtype=torch.bfloat16 if bf16 else torch.float32,
    )
    layer.saved_activations = keep
    gen = torch.Generator().manual_seed(1)
    x = torch.randn(B, S, DIM, generator=gen)
    # the residual stream reaches the layer in bf16 (FSDP casts the inputs), as in the trainer
    x = x.to(torch.bfloat16 if bf16 else torch.float32).requires_grad_()
    coords = torch.rand(B, S, 2, generator=gen) if rope else None
    with (
        AsyncCpuOffload()
        if offload
        else torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t)
    ):
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
            y = layer(x, coords=coords)
    y.float().square().sum().backward()
    return [x.grad] + [p.grad for p in layer.parameters()]


@pytest.mark.parametrize("rope", [False, True])
@pytest.mark.parametrize("bf16", [False, True])
@pytest.mark.parametrize("keep", ["flash_inputs", "proj_outputs"])
def test_same_gradients(keep, bf16, rope, cpu_stand_ins):
    reference = _run(None, bf16, rope, offload=False)
    grads = _run(keep, bf16, rope, offload=True)
    for g, r in zip(grads, reference, strict=True):
        torch.testing.assert_close(g, r, rtol=0, atol=0)


@pytest.mark.parametrize("rope", [False, True])
@pytest.mark.parametrize("bf16", [False, True])
@pytest.mark.parametrize("keep", [None, "flash_inputs", "proj_outputs"])
def test_kept_tensors(keep, bf16, rope, cpu_stand_ins):
    """Latent-sized tensors copied to the host: the input, q, k, v (after RoPE, or the projection
    outputs) and the flash output for the two selections, each once; more without."""
    _run(keep, bf16, rope, offload=True)
    latent = [p for p in cpu_stand_ins if math.prod(p[0]) == B * S * DIM]
    if keep is None:
        assert len(latent) > 5, latent
    else:
        assert len(latent) == 5, latent
        low = torch.bfloat16 if bf16 else torch.float32
        assert all(dtype == low for _, dtype in latent), latent


# --- under FSDP2, in the forecast-engine hybrid (fe_offload_attention), two forecast steps ---

NUM_BLOCKS, NUM_STEPS, WORLD = 3, 2, 2


def _engine_grads(keep, bf16, offload):
    """Gradients of 3 blocks (real attention, MLP), FSDP2 units with reshard, run twice; with
    `offload` through checkpoint_layers(offload_attention=True) and `keep`."""
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    from weathergen.model.engines import checkpoint_layers
    from weathergen.model.layers import MLP

    torch.manual_seed(0)
    blocks = torch.nn.ModuleList()
    for _ in range(NUM_BLOCKS):
        att = attention.MultiSelfAttentionHead(
            DIM,
            HEADS,
            with_2d_rope=True,
            attention_dtype=torch.bfloat16 if bf16 else torch.float32,
        )
        att.saved_activations = keep if offload else None
        blocks.extend([att, MLP(DIM, DIM, with_residual=True)])
    mp_policy = (
        MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        if bf16
        else MixedPrecisionPolicy()
    )
    for block in blocks:
        fully_shard(block, reshard_after_forward=True, mp_policy=mp_policy)
    root = torch.nn.Module()
    root.blocks = blocks
    fully_shard(root, mp_policy=mp_policy)
    gen = torch.Generator().manual_seed(1)
    x = torch.randn(B, S, DIM, generator=gen).requires_grad_()
    coords = torch.rand(B, S, 2, generator=gen)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
        y = x
        for _ in range(NUM_STEPS):
            if offload:
                y = checkpoint_layers(blocks, False, y, offload_attention=True, coords=coords)
            else:
                for block in blocks:
                    y = block(y, coords=coords)
    y.float().square().sum().backward()
    return [x.grad] + [p.grad.full_tensor() for p in root.parameters()]


def _fsdp_worker(rank, port, keep, bf16, errors):
    import torch.distributed as dist

    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD
    )
    try:
        mp = pytest.MonkeyPatch()
        packs = cpu_stand_ins.__wrapped__(mp)
        reference = _engine_grads(None, bf16, offload=False)
        grads = _engine_grads(keep, bf16, offload=True)
        for g, r in zip(grads, reference, strict=True):
            torch.testing.assert_close(g, r)
        assert packs, "nothing offloaded"
    except Exception as e:  # noqa: BLE001 - reported to the parent process
        errors.append(f"rank {rank}: {type(e).__name__}: {str(e).splitlines()[0][:200]}")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("bf16", [False, True])
@pytest.mark.parametrize("keep", [None, "flash_inputs", "proj_outputs"])
def test_fsdp_hybrid(keep, bf16):
    import os
    import socket

    import torch.multiprocessing as tmp

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    with tmp.Manager() as manager:
        errors = manager.list()
        tmp.spawn(_fsdp_worker, args=(port, keep, bf16, errors), nprocs=WORLD)
        assert not list(errors), "\n".join(errors)
