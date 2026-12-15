# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
"""Activation-checkpointing policy: which checkpoints of the model are active.

The model checkpoints at two nested levels (all non-reentrant):

  outer   a whole engine in `EncoderModule.forward` (embedding, local assimilation with the
          local-to-global adapter and the query aggregation, global assimilation)
  blocks  every block inside an engine (and the stream embedding, decoder, forecasting engine)

A block inside an outer checkpoint runs its forward three times per step (forward, outer
recompute, block recompute): the outer recompute only exists to rebuild the block inputs.
Switching an outer checkpoint off keeps those inter-block tensors in memory and saves one forward
of the engine in the backward pass. Checkpointing never changes values: with any setting the
outputs and gradients are bitwise equal (dropout RNG state is preserved by `checkpoint`).

A region can also be set to `offload` instead of true/false: no recompute, and the tensors the
region saves for the backward pass go to host memory (pinned) during the forward and come back
during the backward (`torch.autograd.graph.save_on_cpu`). On Grace Hopper the host is reached
over NVLink-C2C. Values are unchanged (the same tensors are saved, only where they live differs).
Don't offload a region that sits inside an active outer checkpoint: the outer recompute would
offload the same tensors again.

A region can also be set to `selective` (selective activation checkpointing, PyTorch >= 2.5): it is
checkpointed, but the outputs of the expensive operations (matrix multiplies and flash attention,
`SAVED_OPS`) are kept, so the backward recomputes only the cheap ones (norms, activations,
element-wise). Memory between plain checkpointing and none; most of the recompute time is saved.
Values are unchanged.

Config section (all keys optional, all default to true = the behaviour without this section):

  activation_checkpointing:
    outer_engines: true          # or false, or offload, or selective, or a dict per region
    blocks: true                 # or false, or offload, or selective, or a dict per region
"""

from collections.abc import Mapping
from functools import partial

import torch
from torch.utils.checkpoint import (
    CheckpointPolicy as SacPolicy,
)
from torch.utils.checkpoint import (
    checkpoint,
    create_selective_checkpoint_contexts,
)

OFFLOAD = "offload"
OFFLOAD_ASYNC = "offload_async"
SELECTIVE = "selective"
_ASYNC_MIN_NUMEL = 1 << 16  # smaller saved tensors stay on the GPU (copy overhead > memory saved)


class _AsyncCpuOffload(torch.autograd.graph.saved_tensors_hooks):
    """Like `save_on_cpu(pin_memory=True)`, but each device-to-host copy runs on a side stream, so
    it overlaps with the forward compute instead of blocking it. The GPU tensor is freed once its
    copy is done (`record_stream`); in the backward the copy back waits only for its own copy."""

    _streams: dict = {}

    def __init__(self):
        def pack(t):
            if not t.is_cuda or t.numel() < _ASYNC_MIN_NUMEL:
                return t
            side = self._streams.setdefault(t.device, torch.cuda.Stream(t.device))
            side.wait_stream(torch.cuda.current_stream(t.device))
            cpu = torch.empty(t.size(), dtype=t.dtype, layout=t.layout, pin_memory=True)
            with torch.cuda.stream(side):
                cpu.copy_(t, non_blocking=True)
            t.record_stream(side)
            return (t.device, cpu, side.record_event())

        def unpack(packed):
            if isinstance(packed, torch.Tensor):
                return packed
            device, cpu, copied = packed
            torch.cuda.current_stream(device).wait_event(copied)
            return cpu.to(device, non_blocking=True)

        super().__init__(pack, unpack)


def _saved_ops():
    """Operations whose outputs selective checkpointing keeps instead of recomputing."""
    aten = torch.ops.aten
    ops = {aten.mm.default, aten.addmm.default, aten.bmm.default, aten.baddbmm.default}
    ops.add(aten._scaled_mm.default)
    # flash-attn >= 2.6 registers its kernels as torch custom ops (only if flash_attn is imported)
    fa = getattr(torch.ops, "flash_attn", None)
    for name in ("_flash_attn_forward", "_flash_attn_varlen_forward"):
        op = getattr(fa, name, None) if fa is not None else None
        if op is not None:
            ops.add(op.default)
    return ops


def _sac_policy(ctx, op, *args, **kwargs):
    return SacPolicy.MUST_SAVE if op in _sac_policy.saved else SacPolicy.PREFER_RECOMPUTE


_sac_policy.saved = None

OUTER_REGIONS = ("embedding", "assimilate_local", "global_assimilation")
BLOCK_REGIONS = (
    "embedding",  # stream embedding: embed, layers, readout
    "local_assimilation",
    "local2global",
    "aggregation",
    "global_assimilation",
    "forecasting",
    "prediction",  # decoder (target prediction engine)
    "target_coords",  # embedding of the target coordinates
    "latent_head",
)


def _mode(value, what: str):
    """True, False, OFFLOAD or SELECTIVE from a config value (bool, or a string from a dotlist)."""
    if isinstance(value, str):
        v = value.strip().lower()
        if v in (OFFLOAD, OFFLOAD_ASYNC, SELECTIVE):
            return v
        if v in ("true", "false"):
            return v == "true"
        raise ValueError(
            f"activation_checkpointing.{what}: use true, false, {OFFLOAD}, {OFFLOAD_ASYNC} or "
            f"{SELECTIVE}: {value!r}"
        )
    return bool(value)


def _resolve(value, regions: tuple[str, ...], what: str) -> dict:
    if isinstance(value, bool | str):
        return dict.fromkeys(regions, _mode(value, what))
    if value is None:
        return dict.fromkeys(regions, True)
    if not isinstance(value, Mapping) and not hasattr(value, "items"):
        raise ValueError(f"activation_checkpointing.{what} must be a bool or a mapping: {value!r}")
    out = dict.fromkeys(regions, True)
    for k, v in value.items():
        if k not in out:
            raise ValueError(
                f"activation_checkpointing.{what}: unknown region {k!r}, use {regions}"
            )
        out[k] = _mode(v, f"{what}.{k}")
    return out


class CheckpointPolicy:
    """Resolved switches of the `activation_checkpointing` config section."""

    def __init__(self, outer_engines=True, blocks=True):
        self._outer = _resolve(outer_engines, OUTER_REGIONS, "outer_engines")
        self._blocks = _resolve(blocks, BLOCK_REGIONS, "blocks")

    @classmethod
    def from_config(cls, cf) -> "CheckpointPolicy":
        section = cf.get("activation_checkpointing", None) if cf is not None else None
        if section is None:
            return cls()
        unknown = set(section.keys()) - {"outer_engines", "blocks"}
        if unknown:
            raise ValueError(f"activation_checkpointing: unknown keys {sorted(unknown)}")
        return cls(section.get("outer_engines", True), section.get("blocks", True))

    def outer(self, region: str):
        return self._outer[region]

    def blocks(self, region: str):
        return self._blocks[region]


def maybe_checkpoint(enabled, function, *args, **kwargs):
    """`checkpoint(function, ...)` (non-reentrant) if enabled; with `enabled == "selective"` the
    same, keeping the outputs of `_saved_ops()`; with `enabled == "offload"` the plain call with
    the saved tensors kept in host memory; else the plain call."""
    if enabled == SELECTIVE:
        if _sac_policy.saved is None:
            _sac_policy.saved = _saved_ops()
        kwargs["use_reentrant"] = False
        kwargs["context_fn"] = partial(create_selective_checkpoint_contexts, _sac_policy)
        return checkpoint(function, *args, **kwargs)
    if enabled in (OFFLOAD, OFFLOAD_ASYNC):
        kwargs.pop("use_reentrant", None)
        if not torch.is_grad_enabled():
            return function(*args, **kwargs)
        if enabled == OFFLOAD_ASYNC and torch.cuda.is_available():
            with _AsyncCpuOffload():
                return function(*args, **kwargs)
        with torch.autograd.graph.save_on_cpu(pin_memory=torch.cuda.is_available()):
            return function(*args, **kwargs)
    if enabled:
        kwargs.setdefault("use_reentrant", False)
        return checkpoint(function, *args, **kwargs)
    kwargs.pop("use_reentrant", None)
    return function(*args, **kwargs)
