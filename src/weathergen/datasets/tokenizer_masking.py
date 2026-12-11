# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


from functools import partial

import numpy as np
import torch

from weathergen.common.io import IOReaderData
from weathergen.datasets.batch import SampleMetaData
from weathergen.datasets.masking import Masker
from weathergen.datasets.stream_data import SOURCE_MASK_VALUE
from weathergen.datasets.tokenizer import Tokenizer
from weathergen.datasets.tokenizer_utils import (
    build_target_coords_table,
    encode_times_source,
    encode_times_source_runs,
    encode_times_target,
    tokenize_apply_mask_source,
    tokenize_apply_mask_source_direct,
    tokenize_apply_mask_target,
    tokenize_space,
    tokenize_spacetime,
)
from weathergen.train.utils import TRAIN
from weathergen.utils.utils import is_stream_diagnostic


def _numpy_to_torch(array, share_memory: bool) -> torch.Tensor:
    """
    torch.tensor(array), or with share_memory a tensor on the array's memory where torch allows
    it (writeable, native byte order, non-negative strides): same dtype, shape and values
    """
    if (
        share_memory
        and np.asarray(array) is array  # a plain numpy array
        and array.flags.writeable
        and array.dtype.isnative
        and all(stride >= 0 for stride in array.strides)
    ):
        return torch.from_numpy(array)
    return torch.tensor(array)


def readerdata_to_torch(rdata: IOReaderData, share_memory: bool = False) -> IOReaderData:
    """
    Convert data, coords, and geoinfos to torch tensor

    share_memory (`reader_tensors_no_copy`): use the numpy arrays' memory instead of copying it;
    rdata no longer refers to the arrays afterwards.
    """
    if type(rdata.coords) is not torch.Tensor:
        rdata.coords = _numpy_to_torch(rdata.coords, share_memory)
    if type(rdata.geoinfos) is not torch.Tensor:
        rdata.geoinfos = _numpy_to_torch(rdata.geoinfos, share_memory)
    if type(rdata.data) is not torch.Tensor:
        rdata.data = _numpy_to_torch(rdata.data, share_memory)

    return rdata


def _tokens_per_cell(idxs_cells_lens) -> np.typing.NDArray:
    """Number of tokens of every cell."""
    return np.fromiter(
        (len(lens) for lens in idxs_cells_lens), dtype=np.int64, count=len(idxs_cells_lens)
    )


def _cell_to_token_mask_repeat(idxs_cells_lens, mask):
    """TokenizerMasking.cell_to_token_mask with np.repeat (`source_direct_build`): the same
    token mask, each cell's flag repeated for its tokens; None without tokens."""
    num_tokens = _tokens_per_cell(idxs_cells_lens)
    if num_tokens.sum() == 0:
        return (None, None)
    return (np.repeat(np.asarray(mask, dtype=bool), num_tokens), None)


def _inverse_point_order(idxs_cells, coords: torch.Tensor) -> torch.Tensor | None:
    """Indices that restore the order of the points from their healpix cell-based order."""
    # points can come without values, so test the coords for emptiness
    if coords.numel() == 0:
        return None
    # flatten per-token indices into one flat list
    idxs_flat = torch.cat([idxs for idxs_cell in idxs_cells for idxs in idxs_cell])
    _, idxs_ord_inv = torch.sort(idxs_flat)
    return idxs_ord_inv


class TokenizerMasking(Tokenizer):
    def __init__(
        self,
        healpix_level: int,
        masker: Masker,
        target_requested_fields_only: bool = False,
        masked_counts_bincount: bool = False,
        fast_time_encoding: bool = False,
        skip_train_inverse_indices: bool = False,
        source_direct_build: bool = False,
        hpy_sort_key: bool = False,
        hpy_ang2pix_threads: int = 0,
        source_nan_to_num: bool = False,
        hpy_sort_threads: int = 0,
        tokenize_spacetime_coords_only: bool = False,
        source_build_threads: int = 0,
        hpy_sort_chunks: bool = False,
        hpy_splits_masked: bool = False,
        reader_tensors_no_copy: bool = False,
        source_tokens_unpadded: bool = False,
    ):
        super().__init__(healpix_level)
        # each of the two target calls computes only the fields its caller uses
        self.target_requested_fields_only = target_requested_fields_only
        # count the masked tokens and points per cell with one bincount
        self.masked_counts_bincount = masked_counts_bincount
        self.encode_times_source = (
            encode_times_source_runs if fast_time_encoding else encode_times_source
        )
        # no inverse point order in training, where StreamData drops it
        self.skip_train_inverse_indices = skip_train_inverse_indices
        # source tokens written into one tensor (see tokenize_apply_mask_source_direct)
        self.source_direct_build = source_direct_build
        # order the points of each healpix cell with one sort of one key (see hpy_cell_splits)
        self.hpy_sort_key = hpy_sort_key
        # threads for the healpix cell ids of the points (see hpy_cell_splits), 0: no threads
        self.hpy_ang2pix_threads = hpy_ang2pix_threads
        # NaN masking of those tokens with torch.nan_to_num_ (see tokenize_apply_mask_source_direct)
        self.source_nan_to_num = source_nan_to_num
        # threads for the key sort of hpy_sort_key (see hpy_cell_splits), 0: no threads
        self.hpy_sort_threads = hpy_sort_threads
        # tokenize_spacetime keeps only the coordinates of each time step
        self.tokenize_spacetime_coords_only = tokenize_spacetime_coords_only
        # target local coordinates of the points of fixed grids, by stream (add_target_coords_table)
        self.target_coords_tables = {}
        # threads for the direct build of the source tokens (see _source_tokens_threads), 0: none
        self.source_build_threads = source_build_threads
        # the cell ids and the key sort on those threads chunk by chunk (see hpy_cell_splits)
        self.hpy_sort_chunks = hpy_sort_chunks
        # the sorted points placed into their token slots with one boolean mask (see hpy_splits)
        self.hpy_splits_masked = hpy_splits_masked
        # tensors on the readers' arrays instead of copies of them (see readerdata_to_torch)
        self.reader_tensors_no_copy = reader_tensors_no_copy
        # with source_direct_build, the source tokens without their padding rows (PackedTokens)
        self.source_tokens_unpadded = source_tokens_unpadded
        self.masker = masker
        self.rng = None
        self.token_size = None

    def add_target_coords_table(self, stream_name, grid, num_geoinfos) -> None:
        """Compute the target local coordinates of all points of the stream's grid once, for its
        target windows (see build_target_coords_table)."""
        self.target_coords_tables[stream_name] = build_target_coords_table(
            grid,
            self.hl_target,
            num_geoinfos,
            self.hpy_verts_rots_target,
            self.hpy_verts_local_target,
            self.hpy_nctrs_target,
        )

    def reset_rng(self, rng) -> None:
        """
        Reset rng after mini_epoch to ensure proper randomization
        """
        self.masker.reset_rng(rng)
        self.rng = rng

    def get_tokens_windows(self, stream_info, data, pad_tokens):
        """
        Tokenize data (to amortize over the different views that are generated)

        """

        tok_spacetime = stream_info.get("tokenize_spacetime", False)
        tok = tokenize_spacetime if tok_spacetime else tokenize_space
        if tok_spacetime and self.tokenize_spacetime_coords_only:
            tok = partial(tokenize_spacetime, coords_only=True)
        hl = self.healpix_level
        token_size = stream_info["token_size"]

        tokens = []
        for rdata in data:
            # skip empty data
            if rdata.is_empty():
                tokens += [(None, None)]
                continue
            # tokenize data
            idxs_cells, idxs_cells_lens = tok(
                readerdata_to_torch(rdata, self.reader_tensors_no_copy),
                token_size,
                hl,
                pad_tokens,
                sort_key=self.hpy_sort_key,
                ang2pix_threads=self.hpy_ang2pix_threads,
                sort_threads=self.hpy_sort_threads,
                sort_chunks=self.hpy_sort_chunks,
                splits_masked=self.hpy_splits_masked,
            )
            tokens += [(idxs_cells, idxs_cells_lens)]

        return tokens

    def build_samples_for_stream(
        self,
        training_mode: str,
        num_cells: int,
        stream_info: dict,
    ) -> tuple[np.typing.NDArray, list[np.typing.NDArray], list[SampleMetaData]]:
        """
        Create masks for samples
        """
        return self.masker.build_samples_for_stream(training_mode, num_cells, stream_info)

    def cell_to_token_mask(self, idxs_cells, idxs_cells_lens, mask):
        """ """

        mask_tokens, mask_channels = None, None
        num_tokens = torch.tensor([len(t) for t in idxs_cells_lens]).sum().item()

        # If there are no tokens, return empty lists.
        if num_tokens == 0:
            return (mask_tokens, mask_channels)

        # TODO, TODO, TODO: use np.repeat
        # https://stackoverflow.com/questions/26038778/repeat-each-values-of-an-array-different-times
        # build token level mask: for each cell replicate the keep flag across its tokens
        token_level_flags: list[np.typing.NDArray] = []
        for km, lens_cell in zip(mask, idxs_cells_lens, strict=True):
            num_tokens_cell = len(lens_cell)
            if num_tokens_cell == 0:
                continue
            token_level_flags.append(
                np.ones(num_tokens_cell, dtype=bool)
                if km
                else np.zeros(num_tokens_cell, dtype=bool)
            )
        if token_level_flags:
            mask_tokens = np.concatenate(token_level_flags)
        else:
            mask_tokens = np.array([], dtype=bool)

        return (mask_tokens, mask_channels)

    def get_source(
        self,
        stream_info: dict,
        rdata: IOReaderData,
        idxs_cells_data,
        time_win: tuple,
        cell_mask: torch.Tensor,
    ):
        # create tokenization index
        (idxs_cells, idxs_cells_lens) = idxs_cells_data

        # Force-keep one populated source cell so a fully-masked (but non-empty) stream still
        # produces tokens. Otherwise its per-stream embedding is never called, leaving those
        # parameters without gradient and crashing DDP. Diagnostic streams are never a model
        # input (Identity embed, no params), so they are intentionally left fully masked.
        # cell_mask may be a numpy array or a torch tensor depending on the masking strategy.
        if not is_stream_diagnostic(stream_info, self.masker.stage):
            if self.source_direct_build:
                populated = _tokens_per_cell(idxs_cells_lens) > 0
            else:
                populated = np.array(
                    [len(lens_cell) > 0 for lens_cell in idxs_cells_lens], dtype=bool
                )
            kept = np.asarray(cell_mask, dtype=bool)
            if populated.any() and not (kept & populated).any():
                cell_mask = cell_mask.clone() if torch.is_tensor(cell_mask) else cell_mask.copy()
                cell_mask[int(np.argmax(populated))] = True

        # select strategy from XXX depending on stream and if student or teacher

        if self.source_direct_build:
            (mask_tokens, mask_channels) = _cell_to_token_mask_repeat(idxs_cells_lens, cell_mask)
            # a tensor (tokens, token_size, channels) with NaN masked (PackedTokens with
            # source_tokens_unpadded), or the token list
            return tokenize_apply_mask_source_direct(
                idxs_cells,
                idxs_cells_lens,
                mask_tokens,
                mask_channels,
                stream_info["stream_id"],
                rdata,
                time_win,
                self.hpy_verts_rots_source[-1],
                self.encode_times_source,
                SOURCE_MASK_VALUE,
                counts_bincount=self.masked_counts_bincount,
                nan_to_num=self.source_nan_to_num,
                num_threads=self.source_build_threads,
                packed=self.source_tokens_unpadded,
            )

        (mask_tokens, mask_channels) = self.cell_to_token_mask(
            idxs_cells, idxs_cells_lens, cell_mask
        )

        source_tokens_cells, source_tokens_lens = tokenize_apply_mask_source(
            idxs_cells,
            idxs_cells_lens,
            mask_tokens,
            mask_channels,
            stream_info["stream_id"],
            rdata,
            time_win,
            self.hpy_verts_rots_source[-1],
            self.encode_times_source,
            counts_bincount=self.masked_counts_bincount,
        )

        return (source_tokens_cells, source_tokens_lens)

    def _inverse_order(self, idxs_cells, coords: torch.Tensor) -> torch.Tensor | None:
        """The inverse point order, or None in training with skip_train_inverse_indices:
        StreamData.add_target_coords and add_target_values do not keep it in training."""
        if self.skip_train_inverse_indices and self.masker.stage == TRAIN:
            return None
        return _inverse_point_order(idxs_cells, coords)

    def get_target_coords(
        self,
        stream_info: dict,
        rdata: IOReaderData,
        token_data,
        time_win: tuple,
        cell_mask,
    ):
        # create tokenization index
        (idxs_cells, idxs_cells_lens) = token_data

        (mask_tokens, mask_channels) = self.cell_to_token_mask(
            idxs_cells, idxs_cells_lens, cell_mask
        )

        # TODO: split up
        _, datetimes, coords, coords_local, coords_per_cell = tokenize_apply_mask_target(
            stream_info["stream_id"],
            self.hl_target,
            idxs_cells,
            idxs_cells_lens,
            mask_tokens,
            mask_channels,
            rdata,
            time_win,
            self.hpy_verts_rots_target,
            self.hpy_verts_local_target,
            self.hpy_nctrs_target,
            encode_times_target,
            need_values=not self.target_requested_fields_only,
            counts_bincount=self.masked_counts_bincount,
            coords_table=self.target_coords_tables.get(stream_info["name"]),
        )

        # the raw times and coords, and the order of the points, are what output writing needs,
        # so they come with the coords and do not require target values
        idxs_ord_inv = self._inverse_order(idxs_cells, coords)

        return (datetimes, coords, coords_local, coords_per_cell, idxs_ord_inv)

    def get_target_values(
        self,
        stream_info: dict,
        rdata: IOReaderData,
        token_data,
        time_win: tuple,
        cell_mask,
    ):
        # create tokenization index
        (idxs_cells, idxs_cells_lens) = token_data

        (mask_tokens, mask_channels) = self.cell_to_token_mask(
            idxs_cells, idxs_cells_lens, cell_mask
        )

        data, datetimes, coords, _, _ = tokenize_apply_mask_target(
            stream_info["stream_id"],
            self.hl_target,
            idxs_cells,
            idxs_cells_lens,
            mask_tokens,
            mask_channels,
            rdata,
            time_win,
            self.hpy_verts_rots_target,
            self.hpy_verts_local_target,
            self.hpy_nctrs_target,
            encode_times_target,
            need_coords=not self.target_requested_fields_only,
            counts_bincount=self.masked_counts_bincount,
        )

        return (data, datetimes, coords, self._inverse_order(idxs_cells, coords))
