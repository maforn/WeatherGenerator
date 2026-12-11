# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Source tokens without their padding rows (`source_tokens_unpadded`)."""

import itertools
from dataclasses import dataclass, replace

import torch
from torch import Tensor
from torch.utils import _pytree as pytree


def bits(tensor: Tensor) -> Tensor:
    """The bit patterns of a floating tensor, as integers of the same size (bitwise comparisons,
    NaN payloads and signed zeros included)"""
    return tensor.view({2: torch.int16, 4: torch.int32, 8: torch.int64}[tensor.element_size()])


@dataclass(eq=False)
class PackedTokens:
    """The (tokens, token_size, channels) source tensor without its padding rows; unpad() gives
    the padded tensor, the same values, dtype and shape.

    The first lens[i] rows of token i are in `rows` (token after token); its other rows are its
    padding row: pad_row with pad_coords[i] in the two local-coordinate columns coords_col and
    coords_col + 1. The data loader workers send these (tokenize_apply_mask_source_direct with
    `packed`), and the stream embedding pads them on the GPU (in each chunk's checkpoint with
    embed_checkpoint_per_chunk).

    rows: (rows, channels)
    lens: (tokens,) int64, always on the CPU (tensor_split reads it)
    pad_coords: (tokens, 2), the local coordinates of each token's padding rows
    pad_row: (channels,), the padding row of all tokens; (tokens, channels) after cat of
        several parts
    lens_device: lens on the device of rows (set by cat, so unpad copies nothing to the GPU),
        or None

    Registered as a pytree node, so torch.utils.checkpoint finds its GPU tensors among the
    arguments of a checkpointed function and restores the GPU random state (dropout) in the
    recompute, as it does for the padded tensor.
    """

    rows: Tensor
    lens: Tensor
    pad_coords: Tensor
    pad_row: Tensor
    coords_col: int
    token_size: int
    lens_device: Tensor | None = None

    @property
    def shape(self) -> torch.Size:
        """shape of the padded tensor"""
        return torch.Size((len(self.lens), self.token_size, self.rows.shape[1]))

    @property
    def dtype(self) -> torch.dtype:
        return self.rows.dtype

    @property
    def device(self) -> torch.device:
        return self.rows.device

    def __len__(self) -> int:
        return len(self.lens)

    def numel(self) -> int:
        """number of elements of the padded tensor"""
        return self.shape.numel()

    @property
    def nbytes(self) -> int:
        """bytes held, not those of the padded tensor"""
        return sum(t.nbytes for t in (self.rows, self.lens, self.pad_coords, self.pad_row))

    def to(self, device=None, dtype=None, non_blocking=False) -> "PackedTokens":
        """Tensor.to of the padded tensor: the floating tensors go to device and dtype, lens
        stays on the CPU"""
        if isinstance(device, torch.dtype):
            device, dtype = None, device

        def move(t):
            return t.to(device=device, dtype=dtype, non_blocking=non_blocking)

        lens_device = self.lens_device if device is None else None
        return replace(
            self,
            rows=move(self.rows),
            pad_coords=move(self.pad_coords),
            pad_row=move(self.pad_row),
            lens_device=lens_device,
        )

    def pin_memory(self) -> "PackedTokens":
        return replace(
            self,
            rows=self.rows.pin_memory(),
            lens=self.lens.pin_memory(),
            pad_coords=self.pad_coords.pin_memory(),
            pad_row=self.pad_row.pin_memory(),
            lens_device=None,
        )

    @staticmethod
    def from_padded(tokens: Tensor, coords_col: int) -> "PackedTokens":
        """A padded (tokens, token_size, channels) tensor with all its rows in `rows`"""
        num_tokens, token_size, num_cols = tokens.shape
        return PackedTokens(
            tokens.reshape(num_tokens * token_size, num_cols),
            torch.full((num_tokens,), token_size, dtype=torch.int64),
            tokens.new_zeros((num_tokens, 2)),
            tokens.new_zeros(num_cols),
            coords_col,
            token_size,
        )

    @staticmethod
    def cat(parts: list, device, dtype) -> "PackedTokens":
        """torch.cat(...).to(dtype) of the padded tensors of parts (PackedTokens, or padded
        tensors) moved to device with Tensor.to(device, non_blocking=True), as PackedTokens: each
        tensor goes to the device first and is cast there, as the padded tensors are"""
        packed = [p for p in parts if isinstance(p, PackedTokens)]
        coords_col, token_size = packed[0].coords_col, packed[0].token_size
        assert all((p.coords_col, p.token_size) == (coords_col, token_size) for p in packed)
        parts = [
            p if isinstance(p, PackedTokens) else PackedTokens.from_padded(p, coords_col)
            for p in parts
        ]

        def cat_moved(tensors):
            return torch.cat([t.to(device, non_blocking=True) for t in tensors])

        if len(parts) == 1:
            pad_row = parts[0].pad_row.to(device, non_blocking=True)
        else:
            # each token's own padding row (comparing them would wait for the GPU)
            pad_row = cat_moved(
                [p.pad_row.expand(len(p), -1) if p.pad_row.dim() == 1 else p.pad_row for p in parts]
            )
        return PackedTokens(
            cat_moved([p.rows for p in parts]),
            torch.cat([p.lens for p in parts]),
            cat_moved([p.pad_coords for p in parts]),
            pad_row,
            coords_col,
            token_size,
            cat_moved([p.lens for p in parts]),
        ).to(dtype=dtype)

    def tensor_split(self, sections: int) -> list["PackedTokens"]:
        """The tokens in the pieces of Tensor.tensor_split(sections) of the padded tensor"""
        num, rest = divmod(len(self), sections)
        token_ends = list(itertools.accumulate(num + (i < rest) for i in range(sections)))
        row_ends = [0, *self.lens.cumsum(0).tolist()]
        pieces = []
        for a, b in zip([0, *token_ends[:-1]], token_ends, strict=True):
            pieces.append(
                PackedTokens(
                    self.rows[row_ends[a] : row_ends[b]],
                    self.lens[a:b],
                    self.pad_coords[a:b],
                    self.pad_row if self.pad_row.dim() == 1 else self.pad_row[a:b],
                    self.coords_col,
                    self.token_size,
                    None if self.lens_device is None else self.lens_device[a:b],
                )
            )
        return pieces

    def unpad(self) -> Tensor:
        """The padded (tokens, token_size, channels) tensor, contiguous, on the device of rows;
        with lens_device set and pad_row there, without waiting for the GPU"""
        num_tokens, token_size, num_cols = self.shape
        device = self.rows.device
        out = torch.empty(self.shape, dtype=self.rows.dtype, device=device)
        pad_row = self.pad_row if self.pad_row.dim() == 1 else self.pad_row.unsqueeze(1)
        out.copy_(pad_row.expand(self.shape))
        out[:, :, self.coords_col : self.coords_col + 2] = self.pad_coords.unsqueeze(1)
        lens = self.lens_device
        if lens is None:
            lens = self.lens.to(device, non_blocking=True)
        # the slot of each row: its token's first slot plus its place among the token's rows
        num_rows = self.rows.shape[0]
        shift = torch.arange(num_tokens, device=device) * token_size - (
            torch.cumsum(lens, 0) - lens
        )
        slots = torch.arange(num_rows, device=device) + torch.repeat_interleave(
            shift, lens, output_size=num_rows
        )
        out.view(-1, num_cols).index_copy_(0, slots, self.rows)
        return out


def padded(x):
    """x.unpad() for PackedTokens, x otherwise"""
    return x.unpad() if isinstance(x, PackedTokens) else x


def _flatten(p: PackedTokens):
    return [p.rows, p.lens, p.pad_coords, p.pad_row, p.lens_device], (p.coords_col, p.token_size)


def _unflatten(children, context) -> PackedTokens:
    rows, lens, pad_coords, pad_row, lens_device = children
    return PackedTokens(rows, lens, pad_coords, pad_row, *context, lens_device)


pytree.register_pytree_node(
    PackedTokens,
    _flatten,
    _unflatten,
    serialized_type_name="weathergen.datasets.packed_tokens.PackedTokens",
)
