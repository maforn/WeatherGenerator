# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import dataclasses
from concurrent.futures import ThreadPoolExecutor

import astropy_healpix as hp
import numpy as np
import torch
from numpy.typing import NDArray

from weathergen.common.io import IOReaderData
from weathergen.datasets.packed_tokens import PackedTokens
from weathergen.train.utils import TRAIN, Stage

# value of NaN entries of the source tokens
SOURCE_MASK_VALUE = 0.0

# the ranges of the threaded cast start at multiples of this many elements, so each element takes
# the kernel path (vector loop or scalar tail) it takes in one call
CAST_RANGE_ELEMENTS = 4096


def _cast_ranges(num_elements: int, num_threads: int) -> tuple[list[int], list[int]]:
    """Starts and ends of at most num_threads ranges that cover the elements, each starting at a
    multiple of CAST_RANGE_ELEMENTS"""
    step = max(1, -(-num_elements // (num_threads * CAST_RANGE_ELEMENTS))) * CAST_RANGE_ELEMENTS
    bounds = list(range(0, num_elements, step)) + [num_elements]
    return bounds[:-1], bounds[1:]


def _cast_threads(tensor: torch.Tensor, dtype: torch.dtype, num_threads: int) -> torch.Tensor:
    """``tensor.to(dtype)`` of a contiguous tensor on num_threads ranges of its elements at once
    (torch ops release the GIL)"""
    out = torch.empty(tensor.shape, dtype=dtype)
    src, dst = tensor.view(-1), out.view(-1)
    with ThreadPoolExecutor(num_threads) as pool:
        list(pool.map(lambda a, b: dst[a:b].copy_(src[a:b]), *_cast_ranges(len(src), num_threads)))
    return out


def _pin_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Pin a tensor to CPU pinned memory.

    Parameters
    ----------
    tensor : torch.Tensor

    Returns
    -------
    torch.Tensor
        The pinned tensor.
    """
    return tensor.pin_memory() if isinstance(tensor, torch.Tensor | PackedTokens) else tensor


def _pin_tensor_list(tensor_list: list) -> list:
    """Pin all tensors in a list to CPU pinned memory.

    Parameters
    ----------
    tensor_list : list
        List of tensors (or other objects) to pin.

    Returns
    -------
    list
        List with all torch.Tensor elements pinned to CPU pinned memory.
    """
    return [_pin_tensor(t) for t in tensor_list]


class StreamData:
    """
    StreamData object that encapsulates all data the model ingests for one batch item
    for one stream.
    """

    def __init__(
        self,
        idx: int,
        input_steps: int,
        output_steps: int,
        healpix_cells: int,
        source_dtype: torch.dtype | None = None,
        source_cast_threads: int = 0,
        target_coords_dtype: torch.dtype | None = None,
        target_nan_first_value: bool = False,
    ) -> None:
        """
        StreamData object

        Parameters
        ----------
        idx: int
            Time index for this sample
        input_steps : int
            Number of input steps
        output_steps : int
            Number of output steps
            Note -- Last input step and first output step always overlap.
        healpix_cells : int
            Number of healpix cells for source
        source_dtype : torch.dtype | None
            If given, the source tokens are converted to it when they are added, i.e. in the
            data loader worker. None keeps them as produced by the tokenizer.
        source_cast_threads : int
            With more than one (and one torch thread), the conversion runs on this many threads
            (`source_cast_threads`)
        target_coords_dtype : torch.dtype | None
            If given, the target coordinates are converted to it when they are added. None keeps
            them as produced by the tokenizer.
        target_nan_first_value : bool
            target_nan answers False from a first value that is not NaN, without concatenating
            the target tokens (`target_nan_first_value`)

        Returns
        -------
        None
        """

        self.mask_value = SOURCE_MASK_VALUE
        self.source_dtype = source_dtype
        self.source_cast_threads = source_cast_threads
        self.target_coords_dtype = target_coords_dtype
        self.target_nan_first_value = target_nan_first_value

        self.input_steps = input_steps
        self.output_steps = output_steps
        self.healpix_cells = healpix_cells

        self.source_is_spoof = [False for _ in range(self.input_steps)]
        self.target_is_spoof = [False for _ in range(self.output_steps)]

        # initialize empty members
        self.sample_idx = idx
        self.target_coords = [torch.tensor([]) for _ in range(output_steps)]
        self.target_coords_raw = [[] for _ in range(output_steps)]
        self.target_times_raw = [np.array([], dtype="datetime64[ns]") for _ in range(output_steps)]
        # this is not directly used but to precompute index in compute_idxs_predict()
        self.target_coords_lens = [
            torch.tensor([0 for _ in range(self.healpix_cells)]) for _ in range(output_steps)
        ]
        self.target_tokens = [torch.tensor([]) for _ in range(output_steps)]
        self.idxs_inv = [torch.tensor([], dtype=torch.int64) for _ in range(output_steps)]

        # source tokens per cell
        self.source_tokens_cells = [None for _ in range(self.input_steps)]
        # length of source tokens per cell (without padding)
        self.source_tokens_lens = [
            torch.zeros(self.healpix_cells, dtype=torch.int32) for _ in range(self.input_steps)
        ]
        # unprocessed source (for logging)
        self.source_raw = [None for _ in range(self.input_steps)]
        # auxiliary data for scatter operation that changes from stream-centric to cell-centric
        # processing after embedding
        self.source_idxs_embed = [torch.tensor([]) for _ in range(self.input_steps)]
        self.source_idxs_embed_pe = [torch.tensor([]) for _ in range(self.input_steps)]

    def pin_memory(self):
        """Pin all tensors in this StreamData object to CPU pinned memory"""

        # Pin target tensors
        self.target_coords = _pin_tensor_list(self.target_coords)
        self.target_coords_lens = _pin_tensor_list(self.target_coords_lens)
        self.target_tokens = _pin_tensor_list(self.target_tokens)
        self.idxs_inv = _pin_tensor_list(self.idxs_inv)
        self.target_coords_raw = _pin_tensor_list(self.target_coords_raw)

        # Pin source tensors
        self.source_tokens_cells = _pin_tensor_list(self.source_tokens_cells)
        self.source_tokens_lens = _pin_tensor_list(self.source_tokens_lens)
        self.source_idxs_embed = _pin_tensor_list(self.source_idxs_embed)

        return self

    def to_device(
        self,
        device: str,
        target_steps: list[int] | None = None,
        include_source: bool = True,
        include_target_coords: bool = True,
        include_target_tokens: bool = True,
        source_dtype: torch.dtype | None = None,
        source_on_cpu: bool = False,
    ) -> None:
        """
        Move data to GPU

        Parameters
        ----------
        device : str
            Device the data is moved/mapped to.
        source_dtype : torch.dtype | None
            If given, the source tokens are converted to it on the device.
        source_on_cpu : bool
            Keep the source tokens in pinned CPU memory; the embedding copies them to the GPU.

        Returns
        -------
        None
        """

        target_steps = list(range(self.output_steps)) if target_steps is None else target_steps
        dv = device
        for step in target_steps:
            if include_target_coords:
                self.target_coords[step] = self.target_coords[step].to(dv, non_blocking=True)
                self.target_coords_lens[step] = self.target_coords_lens[step].to(
                    dv, non_blocking=True
                )
            if include_target_tokens:
                self.target_tokens[step] = self.target_tokens[step].to(dv, non_blocking=True)

        # move to device if source data is present
        if include_source and not np.array([s is None for s in self.source_tokens_cells]).all():
            if source_on_cpu:
                self.source_tokens_cells = [
                    s.to(dtype=source_dtype).pin_memory() for s in self.source_tokens_cells
                ]
            else:
                self.source_tokens_cells = [
                    s.to(dv, dtype=source_dtype, non_blocking=True)
                    for s in self.source_tokens_cells
                ]
            self.source_tokens_lens = [s.to(dv, non_blocking=True) for s in self.source_tokens_lens]

            self.source_idxs_embed = [s.to(dv, non_blocking=True) for s in self.source_idxs_embed]

        return self

    def clear_target_coordinates(self, target_steps: list[int]) -> None:
        """Release decoder coordinates for forecast steps that have been processed."""
        for step in target_steps:
            self.target_coords[step] = torch.empty(0)
            self.target_coords_lens[step] = torch.empty(0, dtype=torch.int32)

    def clear_targets(self) -> None:
        """Release the target tokens and decoder coordinates of all forecast steps."""
        self.clear_target_coordinates(range(self.output_steps))
        for step in range(self.output_steps):
            self.target_tokens[step] = torch.empty(0)

    def add_source(
        self,
        stage: Stage,
        step: int,
        ss_raw: IOReaderData,
        ss_lens: torch.Tensor,
        ss_cells: list,
        is_spoof: bool,
    ) -> None:
        """
        Add data for source for one input.

        Parameters
        ----------
        ss_raw : IOReaderData( dataclass containing coords, geoinfos, data, and datetimes )
        ss_lens : torch.Tensor( number of healpix cells )
        ss_cells : list( number of healpix cells )
            [ torch.Tensor( tokens per cell, token size, number of channels) ]
            or the stacked tensor with NaN already replaced by SOURCE_MASK_VALUE
            (`source_direct_build`), or that tensor as PackedTokens (`source_tokens_unpadded`)

        Returns
        -------
        None
        """

        assert step < self.input_steps

        if stage == TRAIN:
            del ss_raw
            ss_raw = None

        self.source_raw[step] = ss_raw
        self.source_tokens_lens[step] = ss_lens
        if isinstance(ss_cells, torch.Tensor | PackedTokens):
            assert self.mask_value == SOURCE_MASK_VALUE
            self.source_tokens_cells[step] = ss_cells
        else:
            self.source_tokens_cells[step] = torch.stack(ss_cells)

            idx = torch.isnan(self.source_tokens_cells[step])
            self.source_tokens_cells[step][idx] = self.mask_value

        # after the NaN masking, so the values equal those of a cast on the GPU; the tokens are
        # then smaller in shared memory, in host memory and in the host-to-device copy
        packed = self.source_tokens_cells[step]
        if self.source_dtype is not None and isinstance(packed, PackedTokens):
            # the rows as the tensor below (an elementwise cast), then the padding row and the
            # padding coordinates
            rows = packed.rows
            if (
                self.source_cast_threads > 1
                and torch.get_num_threads() == 1
                and rows.dtype != self.source_dtype
                and rows.is_contiguous()
            ):
                rows = _cast_threads(rows, self.source_dtype, self.source_cast_threads)
                packed = dataclasses.replace(packed, rows=rows)
            self.source_tokens_cells[step] = packed.to(dtype=self.source_dtype)
        elif self.source_dtype is not None:
            tokens = self.source_tokens_cells[step]
            if (
                self.source_cast_threads > 1
                and torch.get_num_threads() == 1
                and tokens.dtype != self.source_dtype
                and tokens.is_contiguous()
            ):
                tokens = _cast_threads(tokens, self.source_dtype, self.source_cast_threads)
            self.source_tokens_cells[step] = tokens.to(self.source_dtype)

        self.source_is_spoof[step] = is_spoof

    def add_target(
        self,
        stage: Stage,
        fstep: int,
        targets: list,
        target_coords: torch.Tensor,
        target_coords_per_cell: torch.Tensor,
        target_coords_raw: torch.Tensor,
        times_raw: torch.Tensor,
        idxs_inv: torch.Tensor,
        is_spoof: bool,
    ) -> None:
        """
        Add data for target for one input.

        Parameters
        ----------
        fstep : int
            forecast step
        targets : torch.tensor( number of healpix cells )
            [ torch.tensor( num tokens, channels) ]
              Target data for loss computation
        targets_lens : torch.tensor( number of healpix cells)
            length of targets per cell
        target_coords : list( number of healpix cells)
            [ torch.tensor( points per cell, 105) ]
              target coordinates
        target_times : list( number of healpix cells)
            [ torch.tensor( points per cell) ]
              absolute target times
        idxs_inv:
            Indices to reorder targets back to order in input

        Returns
        -------
        None
        """

        self.target_tokens[fstep] = targets
        self.target_coords[fstep] = target_coords
        self.target_coords_lens[fstep] = target_coords_per_cell
        self.target_times_raw[fstep] = times_raw
        self.target_coords_raw[fstep] = target_coords_raw
        self.idxs_inv[fstep] = idxs_inv
        self.target_is_spoof[fstep] = is_spoof

    def add_target_values(
        self,
        stage: Stage,
        fstep: int,
        targets: list,
        target_coords_raw: torch.Tensor,
        times_raw: torch.Tensor,
        idxs_inv: torch.Tensor,
        is_spoof: bool,
    ) -> None:
        """
        Add data for target for one input.

        Parameters
        ----------
        fstep : int
            forecast step
        targets : torch.tensor( number of healpix cells )
            [ torch.tensor( num tokens, channels) ]
              Target data for loss computation
        targets_lens : torch.tensor( number of healpix cells)
            length of targets per cell
        target_coords : list( number of healpix cells)
            [ torch.tensor( points per cell, 105) ]
              target coordinates
        target_times : list( number of healpix cells)
            [ torch.tensor( points per cell) ]
              absolute target times
        idxs_inv:
            Indices to reorder targets back to order in input

        Returns
        -------
        None
        """

        if stage == TRAIN:
            del idxs_inv
            idxs_inv = None

        self.target_tokens[fstep] = targets
        self.target_times_raw[fstep] = times_raw
        self.target_coords_raw[fstep] = target_coords_raw
        self.idxs_inv[fstep] = idxs_inv

        self.target_is_spoof[fstep] = is_spoof

    def add_target_coords(
        self,
        stage: Stage,
        fstep: int,
        times_raw: NDArray,
        target_coords_raw: torch.Tensor,
        target_coords: torch.Tensor,
        target_coords_per_cell: torch.Tensor,
        idxs_inv: torch.Tensor | None,
        is_spoof: bool,
    ) -> None:
        """
        Add data for target for one input.

        Parameters
        ----------
        fstep : int
            forecast step
        targets : torch.tensor( number of healpix cells )
            [ torch.tensor( num tokens, channels) ]
              Target data for loss computation
        targets_lens : torch.tensor( number of healpix cells)
            length of targets per cell
        target_coords : list( number of healpix cells)
            [ torch.tensor( points per cell, 105) ]
              target coordinates
        target_times : list( number of healpix cells)
            [ torch.tensor( points per cell) ]
              absolute target times
        idxs_inv:
            Indices to reorder targets back to order in input

        Returns
        -------
        None
        """

        if self.target_coords_dtype is not None:
            target_coords = target_coords.to(self.target_coords_dtype)
        self.target_coords[fstep] = target_coords
        self.target_coords_lens[fstep] = target_coords_per_cell

        # raw times and coords and the point order, for writing the predictions; available
        # without target values (inference without targets)
        self.target_times_raw[fstep] = times_raw
        self.target_coords_raw[fstep] = target_coords_raw
        if stage != TRAIN:
            self.idxs_inv[fstep] = idxs_inv

        self.target_is_spoof[fstep] = is_spoof

    def target_empty(self) -> bool:
        """
        Test if target for stream is empty

        Parameters
        ----------
        None

        Returns
        -------
        boolean
            True if target is empty for stream, else False
        """

        # cat over forecast steps
        target_coords_empty = torch.cat(self.target_coords_lens).sum() == 0
        target_tokens_empty = torch.cat(self.target_tokens).sum() == 0
        return target_coords_empty and target_tokens_empty

    def source_empty(self) -> bool:
        """
        Test if source for stream is empty

        Parameters
        ----------
        None

        Returns
        -------
        boolean
            True if target is empty for stream, else False
        """

        return (
            torch.tensor([s.sum() if len(s) > 0 else 0 for s in self.source_tokens_lens]).sum() == 0
        )

    def target_nan(self) -> bool:
        """
        Check if target for stream is all NaN

        Parameters
        ----------
        None

        Returns
        -------
        boolean
            True if target is empty for stream, else False
        """

        if self.target_nan_first_value and any(
            t.numel() > 0 and not torch.isnan(t[(0,) * t.dim()]) for t in self.target_tokens
        ):
            return torch.tensor(False)
        is_nan = torch.isnan(torch.cat(self.target_tokens))
        return is_nan.all() if len(is_nan) > 0 else False

    def source_nan(self) -> bool:
        """
        Check if source for stream is all NaN

        Parameters
        ----------
        None

        Returns
        -------
        boolean
            True if source is all NaN for stream, else False
        """

        is_nan = torch.tensor(
            [
                torch.isnan(s.coords).all() or torch.isnan(s.data).all()
                for s in self.source_raw
                if s is not None
            ]
        )
        return is_nan.all() if len(is_nan) > 0 else False

    def empty(self):
        """
        Test if stream (source and target) are empty

        Parameters
        ----------
        None

        Returns
        -------
        boolean
            True if stream is empty for stream, else False
        """

        return self.source_empty() and self.target_empty()

    def nan(self) -> bool:
        """
        Check if stream (source and target) are all NaN

        Parameters
        ----------
        None

        Returns
        -------
        boolean
            True if stream is all NaN
        """

        return self.source_nan() and self.target_nan()

    def is_spoof(self, step: int) -> bool:
        """
        Either source or target at step is spoof
        """
        return any(self.source_is_spoof) or self.target_is_spoof[step]


def spoof(
    healpix_level: int, datetime, geoinfo_size, num_channels, rng: np.random.Generator
) -> IOReaderData:
    """
    Spoof an instance from data_reader_base.ReaderData instance.
    other should be such an instance.
    """

    dx = 0.5
    dy = 0.5
    num_healpix_cells = 12 * 4**healpix_level
    lons, lats = hp.healpix_to_lonlat(
        np.arange(0, num_healpix_cells), 2**healpix_level, dx=dx, dy=dy, order="nested"
    )
    coords = np.stack([lats.deg, lons.deg], axis=-1, dtype=np.float32)
    # spoof two tokens to avoid unnecessary computational load
    coords = coords[rng.choice(coords.shape[0], size=2, replace=False)]

    geoinfos = np.zeros((coords.shape[0], geoinfo_size), dtype=np.float32)
    data = np.zeros((coords.shape[0], num_channels), dtype=np.float32)
    datetimes = np.array(datetime).repeat(coords.shape[0])

    n_datapoints = len(data)

    assert coords.shape == (n_datapoints, 2), (
        "number of datapoints do not match data",
        coords.shape,
        (n_datapoints, 2),
    )
    assert geoinfos.shape[0] == n_datapoints, (
        "number of datapoints do not match data",
        geoinfos.shape,
        (n_datapoints, geoinfo_size),
    )
    assert datetimes.shape[0] == n_datapoints, (
        "number of datapoints do not match data",
        datetimes.shape,
        (n_datapoints,),
    )

    return IOReaderData(coords, geoinfos, data, datetimes)
