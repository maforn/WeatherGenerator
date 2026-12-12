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
`alejandro/exp/fe-offload-sac` (2bc6d79d, atrigueros), with these additions:
- one host copy per tensor: a tensor saved several times in one context (e.g. the `coords` every
  checkpoint of an engine keeps) and views covering all of a tensor (e.g. the attention output,
  saved by flash attention and, flattened, by the output projection) are copied once; in the
  backward the copy back is shared until its last user has it;
- parameters and views of them (`F.linear` saves `weight.t()`) stay on the GPU (FSDP gathers
  them again for the backward; a host copy would only cost transfers).

Around non-reentrant `torch.utils.checkpoint` calls it moves only the checkpoints' inputs: a
checkpoint saves its inputs under the hooks around it and everything inside it under its own
hooks (see Florian Scheidl's O6 note), so the activations are still recomputed in the backward,
from inputs that come back from host memory.

`RecomputeInBackward` is selective recomputation that works with the offload: inside it, saved
tensors marked with `mark` are not stored at all; the backward rebuilds them from inputs that the
surrounding `AsyncCpuOffload` stores. PyTorch's selective checkpointing
(`create_selective_checkpoint_contexts`) cannot be used for this: it keeps the outputs it saves in
a cache of its own, on the GPU, which no saved-tensor hook sees.
"""

import weakref

import torch

_MIN_NUMEL = 1 << 16  # smaller saved tensors stay on the GPU (copy overhead > memory saved)

_active: list["AsyncCpuOffload"] = []  # the AsyncCpuOffload contexts entered, innermost last


class _HostCopy:
    """One tensor in pinned host memory, shared by every saved tensor that uses it."""

    __slots__ = ("cpu", "copied", "device", "users", "_device_copy", "_left")

    def __init__(self, cpu, copied, device):
        self.cpu, self.copied, self.device = cpu, copied, device
        self.users = 0  # saved tensors packed onto this copy
        self._device_copy = None
        self._left = 0  # users that have not unpacked it yet in this backward


class AsyncCpuOffload(torch.autograd.graph.saved_tensors_hooks):
    """Like `save_on_cpu(pin_memory=True)`, but each device-to-host copy runs on a side stream, so
    it overlaps with the forward compute instead of blocking it. The GPU tensor is freed once its
    copy is done (`record_stream`); in the backward the copy back waits only for its own copy (no
    prefetch: the backward waits for each tensor when it needs it)."""

    _streams: dict = {}

    def __init__(self, min_numel: int = _MIN_NUMEL):
        self.min_numel = min_numel
        # id(tensor) -> (weakref to it, its version, its _HostCopy): a tensor saved again is not
        # copied again; the weakref and the version guard against a reused id or an in-place
        # change in between
        self._seen: dict = {}
        super().__init__(self._pack, self._unpack)

    def __enter__(self):
        _active.append(self)
        super().__enter__()
        return self

    def __exit__(self, *exc):
        _active.remove(self)
        return super().__exit__(*exc)

    def _worth_copying(self, t: torch.Tensor) -> bool:
        return t.is_cuda and t.numel() >= self.min_numel

    def _offloadable(self, t: torch.Tensor) -> bool:
        # not a parameter or a view of one (F.linear saves weight.t())
        param = isinstance(t, torch.nn.Parameter) or isinstance(t._base, torch.nn.Parameter)
        return self._worth_copying(t) and not param

    def _copy_to_host(self, t: torch.Tensor):
        side = self._streams.setdefault(t.device, torch.cuda.Stream(t.device))
        side.wait_stream(torch.cuda.current_stream(t.device))
        cpu = torch.empty_strided(
            t.size(), t.stride(), dtype=t.dtype, layout=t.layout, pin_memory=True
        )
        with torch.cuda.stream(side):
            cpu.copy_(t, non_blocking=True)
        t.record_stream(side)
        return cpu, side.record_event()

    def _copy_to_device(self, cpu: torch.Tensor, copied, device) -> torch.Tensor:
        torch.cuda.current_stream(device).wait_event(copied)
        return cpu.to(device, non_blocking=True)

    def _host_copy(self, t: torch.Tensor) -> _HostCopy:
        hit = self._seen.get(id(t))
        if hit is not None and hit[0]() is t and hit[1] == t._version:
            return hit[2]
        copy = _HostCopy(*self._copy_to_host(t), t.device)
        self._seen[id(t)] = (weakref.ref(t), t._version, copy)
        return copy

    def _pack(self, t: torch.Tensor):
        if not isinstance(t, torch.Tensor) or not self._offloadable(t):  # e.g. None arguments
            return t
        base = t._base
        if base is not None and base.is_contiguous() and base.numel() == t.numel():
            # a view of all of `base`: share its copy (other views of it may be saved too)
            copy = self._host_copy(base)
            view = (t.size(), t.stride(), t.storage_offset() - base.storage_offset())
        else:
            copy, view = self._host_copy(t), None
        copy.users += 1
        copy._left += 1
        return copy, view

    def _unpack(self, packed) -> torch.Tensor:
        if not isinstance(packed, tuple):  # kept as it was (on the GPU, or not a tensor)
            return packed
        copy, view = packed
        if copy._device_copy is None:
            copy._device_copy = self._copy_to_device(copy.cpu, copy.copied, copy.device)
        t = copy._device_copy
        copy._left -= 1
        if copy._left <= 0:  # the last user: let the device copy go with it
            copy._device_copy, copy._left = None, copy.users
        return t if view is None else t.as_strided(*view)


class _Recipe:
    """How to rebuild a saved tensor in the backward: `fn(*inputs)`, under the autocast state of
    the forward and without autograd. The inputs are packed by the offload context when the
    tensor is first saved (not at all if it never is)."""

    __slots__ = ("fn", "inputs", "packed", "autocast", "users", "_result", "_left")

    def __init__(self, fn, inputs, autocast):
        self.fn, self.inputs, self.autocast = fn, inputs, autocast
        self.packed = None
        self.users = 0
        self._result = None
        self._left = 0


class RecomputeInBackward(torch.autograd.graph.saved_tensors_hooks):
    """Selective recomputation inside an `AsyncCpuOffload` context.

    `mark(t, fn, *inputs)` declares that `t == fn(*inputs)`. A marked tensor that autograd saves
    while this context is active is not stored: the backward rebuilds it as `fn(*inputs)` (once
    for all its users), from inputs that the surrounding `AsyncCpuOffload` stores (each copied
    once, also when other ops save them too). Every other saved tensor goes to the surrounding
    context as before. `fn` must reproduce `t` exactly (same ops, same dtypes, deterministic): it
    runs under the forward's autocast state.

    Without a surrounding `AsyncCpuOffload` it is still correct, but stores the inputs on the GPU.
    """

    def __init__(self):
        self.outer = _active[-1] if _active else None
        self._marks: dict = {}  # id(tensor) -> (weakref to it, its version, its _Recipe)
        super().__init__(self._pack, self._unpack)

    def mark(self, t: torch.Tensor, fn, *inputs: torch.Tensor) -> torch.Tensor:
        device = t.device.type
        autocast = (device, torch.is_autocast_enabled(device), torch.get_autocast_dtype(device))
        self._marks[id(t)] = (weakref.ref(t), t._version, _Recipe(fn, inputs, autocast))
        return t

    def __enter__(self):
        super().__enter__()
        return self

    def __exit__(self, *exc):
        self._marks.clear()  # releases the inputs of tensors that were never saved
        return super().__exit__(*exc)

    def _pack_outer(self, t):
        return self.outer._pack(t) if self.outer is not None else t

    def _unpack_outer(self, packed):
        return self.outer._unpack(packed) if self.outer is not None else packed

    def _pack(self, t: torch.Tensor):
        if not isinstance(t, torch.Tensor):
            return t
        saved, view, hit = t, None, self._marks.get(id(t))
        base = t._base
        if hit is None and base is not None and base.is_contiguous() and base.numel() == t.numel():
            # a view of all of a marked tensor (F.linear on 3D inputs saves a 2D view); the
            # rebuilt tensor is contiguous like the marked one
            hit = self._marks.get(id(base))
            t, view = base, (t.size(), t.stride(), t.storage_offset() - base.storage_offset())
        if hit is not None and hit[0]() is t and hit[1] == t._version:
            recipe = hit[2]
            if recipe.packed is None:
                recipe.packed = [self._pack_outer(i) for i in recipe.inputs]
                recipe.inputs = None
            recipe.users += 1
            recipe._left += 1
            return recipe, view
        return self._pack_outer(saved)

    def _unpack(self, packed) -> torch.Tensor:
        if not (isinstance(packed, tuple) and isinstance(packed[0], _Recipe)):
            return self._unpack_outer(packed)
        recipe, view = packed
        if recipe._result is None:
            device, enabled, dtype = recipe.autocast
            inputs = [self._unpack_outer(i) for i in recipe.packed]
            with torch.no_grad(), torch.autocast(device, dtype=dtype, enabled=enabled):
                recipe._result = recipe.fn(*inputs)
        t = recipe._result
        recipe._left -= 1
        if recipe._left <= 0:
            recipe._result, recipe._left = None, recipe.users
        return t if view is None else t.as_strided(*view)
