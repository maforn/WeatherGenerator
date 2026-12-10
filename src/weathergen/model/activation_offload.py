# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
"""Saved tensors in pinned host memory instead of GPU memory.

`AsyncCpuOffload` is the `_AsyncCpuOffload` of `weathergen/model/checkpointing.py` on
`alejandro/exp/fe-offload-sac` (2bc6d79d, atrigueros), with two additions: a tensor saved
several times in one context (e.g. the `coords` every checkpoint of an engine keeps for its
recompute) is copied to the host once, and parameters (and views of them) stay on the GPU (FSDP
gathers them again for the backward; a host copy would only cost transfers).

Around non-reentrant `torch.utils.checkpoint` calls it moves only the checkpoints' inputs: a
checkpoint saves its inputs under the hooks around it and everything inside it under its own
hooks (see Florian Scheidl's O6 note), so the activations are still recomputed in the backward,
from inputs that come back from host memory.
"""

import weakref

import torch

_MIN_NUMEL = 1 << 16  # smaller saved tensors stay on the GPU (copy overhead > memory saved)


class AsyncCpuOffload(torch.autograd.graph.saved_tensors_hooks):
    """Like `save_on_cpu(pin_memory=True)`, but each device-to-host copy runs on a side stream, so
    it overlaps with the forward compute instead of blocking it. The GPU tensor is freed once its
    copy is done (`record_stream`); in the backward the copy back waits only for its own copy (no
    prefetch: the backward waits for each tensor when it needs it)."""

    _streams: dict = {}

    def __init__(self, min_numel: int = _MIN_NUMEL):
        self.min_numel = min_numel
        # id(tensor) -> (weakref to it, its version, packed copy): a tensor saved again is not
        # copied again; the weakref and the version guard against a reused id or an in-place
        # change in between
        self._seen: dict = {}
        super().__init__(self._pack, self._unpack)

    def _worth_copying(self, t: torch.Tensor) -> bool:
        return t.is_cuda and t.numel() >= self.min_numel

    def _offloadable(self, t: torch.Tensor) -> bool:
        # not a parameter or a view of one (F.linear saves weight.t())
        param = isinstance(t, torch.nn.Parameter) or isinstance(t._base, torch.nn.Parameter)
        return self._worth_copying(t) and not param

    def _copy_to_host(self, t: torch.Tensor):
        side = self._streams.setdefault(t.device, torch.cuda.Stream(t.device))
        side.wait_stream(torch.cuda.current_stream(t.device))
        cpu = torch.empty(t.size(), dtype=t.dtype, layout=t.layout, pin_memory=True)
        with torch.cuda.stream(side):
            cpu.copy_(t, non_blocking=True)
        t.record_stream(side)
        return (t.device, cpu, side.record_event())

    def _copy_to_device(self, packed) -> torch.Tensor:
        device, cpu, copied = packed
        torch.cuda.current_stream(device).wait_event(copied)
        return cpu.to(device, non_blocking=True)

    def _pack(self, t: torch.Tensor):
        if not self._offloadable(t):
            return t
        hit = self._seen.get(id(t))
        if hit is not None and hit[0]() is t and hit[1] == t._version:
            return hit[2]
        packed = self._copy_to_host(t)
        self._seen[id(t)] = (weakref.ref(t), t._version, packed)
        return packed

    def _unpack(self, packed) -> torch.Tensor:
        if isinstance(packed, torch.Tensor):
            return packed
        return self._copy_to_device(packed)
