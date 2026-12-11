from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
from astropy_healpix.healpy import ang2pix
from torch import Tensor

from weathergen.common.io import IOReaderData
from weathergen.datasets.packed_tokens import PackedTokens, bits
from weathergen.datasets.utils import (
    r3tos2,
    s2tor3,
    vecs_to_rots,
)

# on some clusters our numpy version is pinned to be 1.x.x where the np.argsort does not
# the stable=True argument
numpy_argsort_args = {"stable": True} if int(np.__version__.split(".")[0]) >= 2 else {}


def theta_phi_to_standard_coords(coords):
    thetas = ((90.0 - coords[:, 0]) / 180.0) * np.pi
    phis = ((coords[:, 1] + 180.0) / 360.0) * 2.0 * np.pi

    return thetas, phis


def precompute_cell_ids(
    input_data: list,
    healpix_level: int,
) -> list[np.typing.NDArray | None]:
    """Precompute HEALPix cell IDs for each rdata's coordinates.

    Returns a list parallel to ``input_data``, with ``None`` for empty entries.
    """
    nside = 2**healpix_level
    cell_ids_list = []
    for rdata in input_data:
        if rdata.is_empty():
            cell_ids_list.append(None)
        else:
            coords_np = (
                rdata.coords.numpy() if isinstance(rdata.coords, torch.Tensor) else rdata.coords
            )
            thetas, phis = theta_phi_to_standard_coords(coords_np)
            cell_ids_list.append(ang2pix(nside, thetas, phis, nest=True))
    return cell_ids_list


def encode_times_source(times, time_win) -> torch.tensor:
    """Encode times in the format used for source

    Return:
        len(times) x 5
    """
    # assemble tensor as fed to the network, combining geoinfo and data
    fp32 = torch.float32
    dt = pd.to_datetime(times)
    dt_win = pd.to_datetime(time_win)
    dt_delta = dt - dt_win[0]
    year = np.atleast_1d(dt.year)
    dayofyear = np.atleast_1d(dt.dayofyear)
    minutes = np.atleast_1d(dt.hour * 60 + dt.minute)
    delta_seconds = np.atleast_1d(dt_delta.seconds)
    time_tensor = torch.cat(
        (
            torch.tensor(year, dtype=fp32).unsqueeze(1),
            torch.tensor(dayofyear, dtype=fp32).unsqueeze(1),
            torch.tensor(minutes, dtype=fp32).unsqueeze(1),
            torch.tensor(delta_seconds, dtype=fp32).unsqueeze(1),
            torch.tensor(delta_seconds, dtype=fp32).unsqueeze(1),
        ),
        1,
    )

    # normalize
    time_tensor[..., 0] /= 2100.0
    time_tensor[..., 1] = time_tensor[..., 1] / 365.0
    time_tensor[..., 2] = time_tensor[..., 2] / 1440.0
    time_tensor[..., 3] = np.sin(time_tensor[..., 3] / (12.0 * 3600.0) * 2.0 * np.pi)
    time_tensor[..., 4] = np.cos(time_tensor[..., 4] / (12.0 * 3600.0) * 2.0 * np.pi)

    return time_tensor


def encode_times_source_runs(times, time_win) -> torch.tensor:
    """encode_times_source with one encoding per run of equal consecutive times

    A geostationary window has a few times for millions of points, and gridded data repeats each
    time for the whole grid. Each encoded row depends only on its time, so the first time of each
    run is encoded and its row repeated: the same rows. With more runs than half the points (e.g.
    a time per point) or input that is not 1-D datetime64, all times are encoded as before.
    """
    times_np = np.asarray(times)
    if times_np.dtype.kind != "M" or times_np.ndim != 1 or len(times_np) < 2:
        return encode_times_source(times, time_win)
    # NaT != NaT, so every NaT is a run of its own
    change = times_np[1:] != times_np[:-1]
    if np.count_nonzero(change) + 1 > len(times_np) // 2:
        return encode_times_source(times, time_win)
    starts = np.concatenate(([0], np.flatnonzero(change) + 1))
    run_lens = torch.from_numpy(np.diff(starts, append=len(times_np)))
    return torch.repeat_interleave(encode_times_source(times_np[starts], time_win), run_lens, dim=0)


def encode_times_target(times, time_win) -> torch.tensor:
    """Encode times in the format used for target (relative time in window)

    Return:
        len(times) x 5
    """
    dt = pd.to_datetime(times)
    dt_win = pd.to_datetime(time_win)
    # for target only provide local time
    dt_delta = torch.tensor(np.atleast_1d((dt - dt_win[0]).seconds), dtype=torch.float32).unsqueeze(
        1
    )
    time_tensor = torch.cat(
        (
            dt_delta,
            dt_delta,
            dt_delta,
            dt_delta,
            dt_delta,
        ),
        1,
    )

    # normalize
    time_tensor[..., 0] = np.sin(time_tensor[..., 0] / (12.0 * 3600.0) * 2.0 * np.pi)
    time_tensor[..., 1] = np.cos(time_tensor[..., 1] / (12.0 * 3600.0) * 2.0 * np.pi)
    time_tensor[..., 2] = np.sin(time_tensor[..., 2] / (12.0 * 3600.0) * 2.0 * np.pi)
    time_tensor[..., 3] = np.cos(time_tensor[..., 3] / (12.0 * 3600.0) * 2.0 * np.pi)
    time_tensor[..., 4] = np.sin(time_tensor[..., 4] / (12.0 * 3600.0) * 2.0 * np.pi)

    # We add + 0.5 as for datasets with regular time steps we otherwise very often get 0 as the
    # first time and to prevent too many zeros in the input
    return time_tensor + 0.5


def _lexsort_cell_theta(thetas: np.typing.NDArray, cells: np.typing.NDArray) -> np.typing.NDArray:
    """``np.lexsort((thetas, cells))`` for float32 thetas and cells below 2**32 (hl <= 14): one
    stable argsort of one uint64 key, the cell in the high bits and the bits of theta, made
    order-preserving, in the low bits (``+ 0`` turns -0.0, equal to 0.0 for lexsort, into 0.0).
    NaN coordinates give cell -1, which the bincount of hpy_cell_splits rejects either way.
    """
    bits = (thetas + np.float32(0)).view(np.uint32)
    bits = np.where(bits >> 31, ~bits, bits | np.uint32(0x80000000))
    return np.argsort((cells.astype(np.uint64) << np.uint64(32)) | bits, kind="stable")


def _lexsort_cell_theta_threads(thetas, cells, num_threads):
    """``_lexsort_cell_theta`` on ``num_threads`` ranges of whole cells at once, for cells below
    2**16 (hl <= 6). A stable radix sort by cell comes first, so each range keeps the points of
    its cells in their order and the order is the same; the sorts release the GIL."""
    keys = cells.astype(np.uint16)
    by_cell = np.argsort(keys, kind="stable")
    thetas, cells, keys = thetas[by_cell], cells[by_cell], keys[by_cell]
    # cut at the first point of the cells that hold the 1/n, 2/n, ... quantiles of the points
    cuts = np.searchsorted(keys, keys[np.arange(1, num_threads) * len(keys) // num_threads])
    bounds = [0, *cuts.tolist(), len(keys)]
    with ThreadPoolExecutor(num_threads) as pool:
        parts = pool.map(
            lambda a, b: _lexsort_cell_theta(thetas[a:b], cells[a:b]) + a, bounds[:-1], bounds[1:]
        )
        return by_cell[np.concatenate(list(parts))]


def _ang2pix_threads(nside, thetas, phis, num_threads):
    """``ang2pix(nside, thetas, phis, nest=True)`` on ``num_threads`` chunks at once. The ufunc
    works per point and releases the GIL, so the cell ids are the same."""
    bounds = np.linspace(0, len(thetas), num_threads + 1).astype(int)
    with ThreadPoolExecutor(num_threads) as pool:
        parts = pool.map(
            lambda a, b: ang2pix(nside, thetas[a:b], phis[a:b], nest=True), bounds[:-1], bounds[1:]
        )
        return np.concatenate(list(parts))


CHUNK_POINTS = 2**19


def _hpy_cell_splits_chunks(coords, hl, num_threads):
    """``hpy_cell_splits`` with ``sort_key`` on ``num_threads`` threads, for float32 coords and
    cells below 2**16 (hl <= 6). Each task takes one chunk of the points: theta and phi, the cell
    ids (both per point, so the same as for all points at once), a stable radix sort by cell
    (small sorts are much faster than one big one) and the keys of _lexsort_cell_theta in that
    order. Then each task sorts the keys of one range of whole cells, taken from every chunk in
    chunk order, so points with equal keys stay in input order: the order is the same."""
    num_cells = 12 * 4**hl
    # the same number of chunks per thread, of at least CHUNK_POINTS points if there are more
    num_chunks = num_threads * max(1, len(coords) // (num_threads * CHUNK_POINTS))
    bounds = np.linspace(0, len(coords), num_chunks + 1).astype(int)

    def group(a, b):
        thetas, phis = theta_phi_to_standard_coords(coords[a:b])
        cells = ang2pix(2**hl, thetas, phis, nest=True)
        by_cell = np.argsort(cells.astype(np.uint16), kind="stable")
        counts = np.bincount(cells, minlength=num_cells)
        bits = (thetas.numpy() + np.float32(0)).view(np.uint32)
        bits = np.where(bits >> 31, ~bits, bits | np.uint32(0x80000000))
        cell_keys = np.arange(num_cells, dtype=np.uint64) << np.uint64(32)
        return by_cell + a, counts, np.repeat(cell_keys, counts) | bits[by_cell]

    with ThreadPoolExecutor(num_threads) as pool:
        chunks = list(pool.map(group, bounds[:-1], bounds[1:]))
        counts = sum(c for _, c, _ in chunks)
        starts = np.concatenate(([0], np.cumsum(counts)))
        chunk_starts = [np.concatenate(([0], np.cumsum(c))) for _, c, _ in chunks]
        idxs_ord = np.empty(len(coords), dtype=np.int64)

        def merge(c0, c1):
            # the points of cells c0 to c1 - 1 of every chunk, in chunk order
            spans = [(s[c0], s[c1]) for s in chunk_starts]
            idxs = np.concatenate([c[0][a:b] for c, (a, b) in zip(chunks, spans, strict=True)])
            keys = np.concatenate([c[2][a:b] for c, (a, b) in zip(chunks, spans, strict=True)])
            # mode="clip" writes into out directly (mode="raise" buffers it); the indices are valid
            out = idxs_ord[starts[c0] : starts[c1]]
            np.take(idxs, np.argsort(keys, kind="stable"), out=out, mode="clip")

        # ranges of whole cells, cut at the cells holding the 1/n, 2/n, ... quantiles of the points
        cuts = np.searchsorted(starts, np.arange(1, num_chunks) * starts[-1] // num_chunks, "right")
        cell_bounds = [0, *(cuts - 1).tolist(), num_cells]
        list(pool.map(merge, cell_bounds[:-1], cell_bounds[1:]))
    return idxs_ord, counts


def hpy_cell_splits(
    coords: torch.tensor,
    hl: int,
    sort_key: bool = False,
    ang2pix_threads: int = 0,
    sort_threads: int = 0,
    sort_chunks: bool = False,
):
    """Compute nest HEALPix cell ids and a packed point order for level ``hl``.

    One ``np.lexsort((theta, cell_id))`` groups points by cell and orders them
    by theta within each cell. That matches a stable sort by cell and then a
    stable sort by theta per cell, because ``lexsort`` is stable and uses the
    last key as the primary one. ``sort_key`` gives the same order with one sort of one key
    (_lexsort_cell_theta), about twice as fast. With ``ang2pix_threads`` > 1 the cell ids are
    computed on that many threads (_ang2pix_threads). With ``sort_key`` and ``sort_threads`` > 1
    the key sort runs on that many threads (_lexsort_cell_theta_threads). With ``sort_chunks`` too
    and as many ``ang2pix_threads``, the threads compute the cell ids and sort chunk by chunk
    (_hpy_cell_splits_chunks).

    Returns
      idxs_ord : indices into thetas,phis,posr3, grouped by ascending healpix cell and
        ordered by theta within each cell
      counts : number of points in each of the 12 * 4**hl cells, so that
        np.split(idxs_ord, np.cumsum(counts)) recovers the per cell indices
    """
    if (
        sort_chunks
        and sort_key
        and sort_threads > 1
        and ang2pix_threads == sort_threads
        and 12 * 4**hl <= 2**16
        and isinstance(coords, torch.Tensor)
        and coords.dtype == torch.float32
        and len(coords) > 0
    ):
        return _hpy_cell_splits_chunks(coords, hl, sort_threads)

    thetas, phis = theta_phi_to_standard_coords(coords)
    if ang2pix_threads > 1:
        hpy_idxs = _ang2pix_threads(2**hl, thetas, phis, ang2pix_threads)
    else:
        hpy_idxs = ang2pix(2**hl, thetas, phis, nest=True)

    thetas_np = thetas.numpy() if isinstance(thetas, torch.Tensor) else np.asarray(thetas)
    if sort_key and thetas_np.dtype == np.float32:
        if sort_threads > 1 and len(thetas_np) > 0 and 12 * 4**hl <= 2**16:
            idxs_ord = _lexsort_cell_theta_threads(thetas_np, hpy_idxs, sort_threads)
        else:
            idxs_ord = _lexsort_cell_theta(thetas_np, hpy_idxs)
    else:
        idxs_ord = np.lexsort((thetas_np, hpy_idxs))
    counts = np.bincount(hpy_idxs, minlength=12 * 4**hl)

    return idxs_ord, counts


def _hpy_splits_masked(points, counts, token_size, pad_tokens):
    """The tokens and lengths of hpy_splits from the shifted points in cell order. With padding
    the slots of a cell are its points, then its padding, so one boolean mask places all points;
    without padding the tokens are views of the points."""
    tokens_per_cell = -(-counts // token_size)
    token_ends = np.cumsum(tokens_per_cell)
    token_starts = (token_ends - tokens_per_cell).tolist()
    if pad_tokens:
        runs = np.stack([counts, tokens_per_cell * token_size - counts], axis=1).reshape(-1)
        is_point = np.repeat(np.tile([True, False], len(counts)), runs)
        flat = np.zeros(len(is_point), dtype=np.int64)
        flat[is_point] = points
        tokens = torch.from_numpy(flat).view(-1, token_size).unbind(0)
        idxs_ord_lens = [[token_size] * num for num in tokens_per_cell.tolist()]
    else:
        token_lens = np.full(int(token_ends[-1]), token_size, dtype=np.int64)
        filled = counts > 0
        last = (token_ends - 1)[filled]
        token_lens[last] = counts[filled] - (tokens_per_cell[filled] - 1) * token_size
        lens = token_lens.tolist()
        tokens = torch.split(torch.from_numpy(points), lens)
        idxs_ord_lens = [
            lens[start:end] for start, end in zip(token_starts, token_ends.tolist(), strict=True)
        ]

    idxs_ord = [
        list(tokens[start : start + num]) if num > 0 else []
        for start, num in zip(token_starts, tokens_per_cell.tolist(), strict=True)
    ]
    return idxs_ord, idxs_ord_lens


def hpy_splits(
    coords: torch.Tensor,
    hl: int,
    token_size: int,
    pad_tokens: bool,
    offset_step: int = 0,
    sort_key: bool = False,
    ang2pix_threads: int = 0,
    sort_threads: int = 0,
    sort_chunks: bool = False,
    splits_masked: bool = False,
) -> tuple[list[list[torch.Tensor]], list[list[int]]]:
    """Group points into nest HEALPix cells and split each cell into tokens.

    Cells are the ``12 * 4**hl`` nest cells at level ``hl``. Points in a cell
    are ordered by increasing theta (north first). Occupied cells are cut into
    chunks of ``token_size``; empty cells stay ``[]``.

    If ``pad_tokens``, stored indices are ``index + 1 + offset_step`` (``0`` is
    the padding row the caller prepends) and every token has length
    ``token_size``. Otherwise indices are ``index + offset_step`` and the last
    token of a cell may be shorter. ``offset_step`` shifts later time steps onto
    the full stream. ``splits_masked`` builds the same tokens and lengths with one
    boolean mask of the point slots (_hpy_splits_masked).

    Returns:
        idxs_ord: per cell, a list of index tensors (one per token)
        idxs_ord_lens: per cell, the length of each token
    """

    # TODO: split by hierarchically traversing healpix scheme
    idxs_ord_flat, counts = hpy_cell_splits(
        coords, hl, sort_key, ang2pix_threads, sort_threads, sort_chunks
    )

    num_cells = len(counts)
    if len(idxs_ord_flat) == 0:
        return [[] for _ in range(num_cells)], [[] for _ in range(num_cells)]

    offset = (1 if pad_tokens else 0) + offset_step
    if splits_masked:
        return _hpy_splits_masked(idxs_ord_flat + offset, counts, token_size, pad_tokens)

    tokens_per_cell = -(-counts // token_size)
    slots_per_cell = tokens_per_cell * token_size if pad_tokens else counts

    # Scatter the sorted indices into one flat buffer instead of concatenating and splitting
    # each cell separately: the destination of every point is its cell's slot offset plus its
    # rank within the cell.
    point_starts = np.cumsum(counts) - counts
    slot_starts = np.cumsum(slots_per_cell) - slots_per_cell
    dest = (
        np.arange(len(idxs_ord_flat))
        - np.repeat(point_starts, counts)
        + np.repeat(slot_starts, counts)
    )
    flat = np.zeros(int(slots_per_cell.sum()), dtype=np.int64)
    flat[dest] = idxs_ord_flat + offset

    # One split covers every token of every cell; the tokens of a cell are then a contiguous run
    if pad_tokens:
        tokens = torch.split(torch.from_numpy(flat), token_size)
    else:
        token_lens = np.full(int(tokens_per_cell.sum()), token_size, dtype=np.int64)
        filled = counts > 0
        token_starts_filled = (np.cumsum(tokens_per_cell) - tokens_per_cell)[filled]
        last = token_starts_filled + tokens_per_cell[filled] - 1
        token_lens[last] = counts[filled] - (tokens_per_cell[filled] - 1) * token_size
        tokens = torch.split(torch.from_numpy(flat), token_lens.tolist())

    token_starts = (np.cumsum(tokens_per_cell) - tokens_per_cell).tolist()
    idxs_ord = [
        list(tokens[start : start + num]) if num > 0 else []
        for start, num in zip(token_starts, tokens_per_cell.tolist(), strict=True)
    ]

    # extract length and flatten nested list
    idxs_ord_lens = [[len(a) for a in aa] for aa in idxs_ord]

    return idxs_ord, idxs_ord_lens


def tokenize_space(
    rdata,
    token_size,
    hl,
    pad_tokens=True,
    offset_step=0,
    sort_key=False,
    ang2pix_threads=0,
    sort_threads=0,
    sort_chunks=False,
    splits_masked=False,
):
    """Process one window into tokens"""

    # idx_ord_lens is length is number of tokens per healpix cell
    idxs_ord, idxs_ord_lens = hpy_splits(
        rdata.coords,
        hl,
        token_size,
        pad_tokens,
        offset_step,
        sort_key,
        ang2pix_threads,
        sort_threads,
        sort_chunks,
        splits_masked,
    )

    return idxs_ord, idxs_ord_lens


def tokenize_spacetime(
    rdata,
    token_size,
    hl,
    pad_tokens=True,
    sort_key=False,
    ang2pix_threads=0,
    sort_threads=0,
    coords_only=False,
    sort_chunks=False,
    splits_masked=False,
):
    """Tokenize respecting an intrinsic time step in the data, i.e. each time step is tokenized
    separately. With ``coords_only`` each time step keeps only its coordinates, the only field
    tokenize_space reads (no copies of the geoinfos and data), and one time step no mask at all.
    """

    num_healpix_cells = 12 * 4**hl
    idxs_cells = [[] for _ in range(num_healpix_cells)]
    idxs_cells_lens = [[] for _ in range(num_healpix_cells)]

    offset_step = 0
    t_unique = np.unique(rdata.datetimes)
    for _, t in enumerate(t_unique):
        # data for current time step
        mask = t == rdata.datetimes
        if coords_only:
            coords_cur = rdata.coords if len(t_unique) == 1 else rdata.coords[mask]
            rdata_cur = IOReaderData(coords_cur, None, None, None)
        else:
            # datapoints without values have no data rows
            data_cur = rdata.data[mask] if len(rdata.data) > 0 else rdata.data
            rdata_cur = IOReaderData(
                rdata.coords[mask], rdata.geoinfos[mask], data_cur, rdata.datetimes[mask]
            )
        idxs_cur, idxs_cur_lens = tokenize_space(
            rdata_cur,
            token_size,
            hl,
            pad_tokens,
            offset_step,
            sort_key,
            ang2pix_threads,
            sort_threads,
            sort_chunks,
            splits_masked,
        )

        # collect data for all time steps
        idxs_cells = [t + tc for t, tc in zip(idxs_cells, idxs_cur, strict=True)]
        idxs_cells_lens = [t + tc_l for t, tc_l in zip(idxs_cells_lens, idxs_cur_lens, strict=True)]
        offset_step += mask.sum()

    return idxs_cells, idxs_cells_lens


def masked_counts_per_cell(idxs_cells_lens, idxs_lens, mask_tokens):
    """Tokens kept by mask_tokens (int64) and their data points (int32), per cell; one
    bincount instead of a tensor per cell."""
    num_cells = len(idxs_cells_lens)
    cells = np.repeat(np.arange(num_cells), [len(lens) for lens in idxs_cells_lens])
    mask = np.asarray(mask_tokens, dtype=bool)
    tokens = np.bincount(cells[mask], minlength=num_cells)
    points = np.bincount(cells[mask], weights=np.asarray(idxs_lens)[mask], minlength=num_cells)
    return torch.from_numpy(tokens), torch.from_numpy(points).to(torch.int32)


def tokenize_apply_mask_source(
    idxs_cells,
    idxs_cells_lens,
    mask_tokens,
    mask_channels,
    stream_id,
    rdata,
    time_win,
    hpy_verts_rots,
    enc_time,
    counts_bincount=False,
):
    """
    Apply masking to the data.

    Conceptually, the data is a matrix with the rows corresponding to data points / tokens and
    the cols the channels. Thereby mask_tokens acts on the rows, grouped according to the tokens as
    specified in idxs_cells and mask_channels acts on the columns.

    """

    def return_empty(rdata, idxs_cells_lens):
        tokens_cells = [torch.tensor([])]
        tokens_per_cell = torch.zeros(len(idxs_cells_lens), dtype=torch.int32)
        return tokens_cells, tokens_per_cell

    # convert to token level, forgetting about cells
    idxs_tokens = [i for t in idxs_cells for i in t]
    idxs_lens = [i for t in idxs_cells_lens for i in t]

    # apply spatial masking on a per token level
    if mask_tokens is None:
        return return_empty(rdata, idxs_cells_lens)

    # filter tokens using mask to obtain flat per data point index list
    idxs_data = [t for t, m in zip(idxs_tokens, mask_tokens, strict=True) if m]

    if len(idxs_data) == 0:
        return return_empty(rdata, idxs_cells_lens)

    idxs_data = torch.cat(idxs_data)
    # filter list of token lens using mask and obtain flat list for splitting
    idxs_data_lens = torch.tensor([t for t, m in zip(idxs_lens, mask_tokens, strict=True) if m])

    # pad with zero at the begining of the conceptual 2D data tensor:
    # idxs_cells -> idxs_tokens -> idxs_data has been prepared so
    # that the zero-index is used to add the padding to the tokens to ensure fixed size
    times_enc = enc_time(rdata.datetimes, time_win)
    zeros_like = torch.zeros_like
    datetimes_enc_padded = torch.cat([zeros_like(times_enc[0]).unsqueeze(0), times_enc])
    geoinfos_padded = torch.cat([zeros_like(rdata.geoinfos[0]).unsqueeze(0), rdata.geoinfos])
    coords_padded = torch.cat([zeros_like(rdata.coords[0]).unsqueeze(0), rdata.coords])
    data_padded = torch.cat([zeros_like(rdata.data[0]).unsqueeze(0), rdata.data])

    # apply mask
    datetimes = datetimes_enc_padded[idxs_data]
    geoinfos = geoinfos_padded[idxs_data]
    coords = coords_padded[idxs_data]
    data = data_padded[idxs_data]

    if mask_channels is not None:
        assert False, "to be implemented"
        # data = data_padded[ : channel_mask]

    # local coords
    if counts_bincount:
        tokens_per_cell, masked_points_per_cell = masked_counts_per_cell(
            idxs_cells_lens, idxs_lens, mask_tokens
        )
    else:
        num_tokens_per_cell = [len(idxs) for idxs in idxs_cells_lens]
        mask_tokens_per_cell = torch.split(torch.from_numpy(mask_tokens), num_tokens_per_cell)
        tokens_per_cell = torch.tensor([t.sum() for t in mask_tokens_per_cell])
        masked_points_per_cell = torch.tensor(
            [
                torch.tensor([len(t) for t, m in zip(tt, mm, strict=False) if m]).sum()
                for tt, mm in zip(idxs_cells, mask_tokens_per_cell, strict=False)
            ]
        ).to(dtype=torch.int32)
    coords_local = get_source_coords_local(coords, hpy_verts_rots, masked_points_per_cell)

    # create tensor that contains all data
    stream_ids = torch.full([len(datetimes), 1], stream_id, dtype=torch.float32)
    tokens = torch.cat((stream_ids, datetimes, coords_local, geoinfos, data), 1)

    # split up tensor into tokens
    # TODO: idxs_data_lens is currently only defined when mask_tokens is not None
    idxs_data_lens = idxs_data_lens.tolist()
    tokens_cells = torch.split(tokens, idxs_data_lens)

    return tokens_cells, tokens_per_cell


def tokenize_apply_mask_source_direct(
    idxs_cells,
    idxs_cells_lens,
    mask_tokens,
    mask_channels,
    stream_id,
    rdata,
    time_win,
    hpy_verts_rots,
    enc_time,
    mask_value: float,
    counts_bincount=False,
    nan_to_num=False,
    num_threads=0,
    packed=False,
):
    """
    tokenize_apply_mask_source with the tokens written into one tensor
    (`source_direct_build`)

    Returns the tensor that StreamData.add_source builds from the token list of
    tokenize_apply_mask_source, (tokens, token_size, channels) with NaN replaced by mask_value,
    and the same tokens_per_cell (int64). Instead of prepending a zero row to every field,
    gathering every field for every row, concatenating, splitting into tokens and stacking them
    again, all fields of all points are written into one block of rows after a padding row and
    NaN masked, and the token rows are taken from it with one gather. Every value is copied or
    cast as torch.cat would, and NaN masking is elementwise. (Gathering only the real rows into
    a zero tensor was slower on the laptop even at 96 % padding.) The local
    coordinates are computed by get_source_coords_local on the same rows as in
    tokenize_apply_mask_source (padding included), since elementwise sin/cos/atan2 may round
    differently at other positions of a tensor (vectorized body vs scalar tail). Other cases
    (no kept tokens, tokens of different lengths, a channel mask) return what
    tokenize_apply_mask_source returns. With num_threads > 1 and one torch thread, the rows and
    tokens are built on that many threads (_source_tokens_threads, `source_build_threads`).
    With packed, the same tokens come as PackedTokens, without their padding rows
    (_source_tokens_packed, `source_tokens_unpadded`).
    """

    def original():
        return tokenize_apply_mask_source(
            idxs_cells,
            idxs_cells_lens,
            mask_tokens,
            mask_channels,
            stream_id,
            rdata,
            time_win,
            hpy_verts_rots,
            enc_time,
            counts_bincount=counts_bincount,
        )

    if mask_tokens is None or mask_channels is not None:
        return original()

    num_cells = len(idxs_cells_lens)
    tokens_per_cell_all = np.fromiter(
        (len(lens) for lens in idxs_cells_lens), dtype=np.int64, count=num_cells
    )
    token_lens = np.fromiter(
        (n for lens in idxs_cells_lens for n in lens),
        dtype=np.int64,
        count=int(tokens_per_cell_all.sum()),
    )
    keep = np.asarray(mask_tokens, dtype=bool)
    if len(keep) != len(token_lens) or not keep.any():
        return original()
    token_size = int(token_lens[0])
    if token_size == 0 or (token_lens != token_size).any():
        return original()

    # per-point indices of the kept tokens, 0 for padding rows
    idxs_all = torch.cat([idxs for idxs_cell in idxs_cells for idxs in idxs_cell])
    idxs_data = idxs_all.view(-1, token_size)[torch.from_numpy(keep)].reshape(-1)

    # kept tokens and points per cell
    cell_of_token = np.repeat(np.arange(num_cells), tokens_per_cell_all)
    tokens_per_cell = torch.from_numpy(
        np.bincount(cell_of_token[keep], minlength=num_cells).astype(np.int64)
    )
    masked_points_per_cell = (tokens_per_cell * token_size).to(torch.int32)

    times_enc = enc_time(rdata.datetimes, time_win)
    coords_padded = torch.cat([torch.zeros_like(rdata.coords[0]).unsqueeze(0), rdata.coords])
    if packed:
        tokens = _source_tokens_packed(
            idxs_data,
            token_size,
            masked_points_per_cell,
            times_enc,
            coords_padded,
            stream_id,
            rdata,
            hpy_verts_rots,
            mask_value,
            nan_to_num,
            num_threads,
        )
        return tokens, tokens_per_cell
    if num_threads > 1 and torch.get_num_threads() == 1:
        tokens = _source_tokens_threads(
            idxs_data,
            masked_points_per_cell,
            times_enc,
            coords_padded,
            stream_id,
            rdata,
            hpy_verts_rots,
            mask_value,
            nan_to_num,
            num_threads,
        )
        return tokens.view(-1, token_size, tokens.shape[1]), tokens_per_cell
    coords_local = get_source_coords_local(
        coords_padded[idxs_data], hpy_verts_rots, masked_points_per_cell
    )

    # the dtype torch.cat gives the tokens in tokenize_apply_mask_source
    stream_ids = torch.full([1, 1], stream_id, dtype=torch.float32)
    dtype = stream_ids.dtype
    for field in (times_enc, coords_local, rdata.geoinfos, rdata.data):
        dtype = torch.promote_types(dtype, field.dtype)
    # columns: stream id, times, local coordinates, geoinfos, data
    num_times = times_enc.shape[1]
    coords_cols = slice(1 + num_times, 3 + num_times)
    num_cols = 3 + num_times + rdata.geoinfos.shape[1] + rdata.data.shape[1]
    coords_local = coords_local.to(dtype)
    coords_local[torch.isnan(coords_local)] = mask_value

    # all fields of all points in one block of rows after the padding row, NaN masked; the
    # token rows are then one gather (padding rows take row 0)
    num_geo = rdata.geoinfos.shape[1]
    rows = torch.empty((len(rdata.datetimes) + 1, num_cols), dtype=dtype)
    rows[:, 0] = stream_ids[0, 0]
    rows[0, 1:] = 0.0
    rows[1:, 1 : 1 + num_times] = times_enc
    rows[:, coords_cols] = 0.0
    rows[1:, 3 + num_times : 3 + num_times + num_geo] = rdata.geoinfos
    rows[1:, 3 + num_times + num_geo :] = rdata.data
    if nan_to_num:
        # one pass, same values (infinite values stay)
        torch.nan_to_num_(rows, nan=mask_value, posinf=float("inf"), neginf=float("-inf"))
    else:
        rows[torch.isnan(rows)] = mask_value
    tokens = rows.index_select(0, idxs_data)
    del rows
    tokens[:, coords_cols] = coords_local

    return tokens.view(-1, token_size, tokens.shape[1]), tokens_per_cell


# rows per range of _source_tokens_threads, a multiple of the vector width of any kernel
SOURCE_RANGE_ROWS = 32768


def _row_ranges(num_rows):
    """Starts and ends of ranges of SOURCE_RANGE_ROWS rows, the last one with the rest (one range
    for fewer rows). An elementwise op on a range puts each value at the same place relative to
    the vector width (vectorized body or scalar tail) as one op on all rows: the same bits."""
    starts = [k * SOURCE_RANGE_ROWS for k in range(max(1, num_rows // SOURCE_RANGE_ROWS))]
    return starts, starts[1:] + [num_rows]


def _source_tokens_threads(
    idxs_data,
    masked_points_per_cell,
    times_enc,
    coords_padded,
    stream_id,
    rdata,
    hpy_verts_rots,
    mask_value,
    nan_to_num,
    num_threads,
):
    """The token rows of tokenize_apply_mask_source_direct, built on num_threads threads over the
    ranges of _row_ranges: the block of rows by range of points, then the gather and the local
    coordinates by range of token rows. The fill, the NaN pass and the gather are copies, and
    get_source_coords_local on a range gives its rows of the call on all rows. Torch ops release
    the GIL."""
    # the dtype torch.cat gives the tokens in tokenize_apply_mask_source (local coordinates are
    # float32)
    stream_ids = torch.full([1, 1], stream_id, dtype=torch.float32)
    dtype = stream_ids.dtype
    for field in (times_enc, rdata.geoinfos, rdata.data):
        dtype = torch.promote_types(dtype, field.dtype)
    num_times, num_geo = times_enc.shape[1], rdata.geoinfos.shape[1]
    coords_cols = slice(1 + num_times, 3 + num_times)
    geo_cols = slice(3 + num_times, 3 + num_times + num_geo)

    num_points = len(rdata.datetimes)
    rows = torch.empty((num_points + 1, geo_cols.stop + rdata.data.shape[1]), dtype=dtype)
    rows[0, 0] = stream_ids[0, 0]
    rows[0, 1:] = 0.0
    tokens = torch.empty((len(idxs_data), rows.shape[1]), dtype=dtype)

    def fill_rows(a, b):
        part = rows[1 + a : 1 + b]
        part[:, 0] = stream_ids[0, 0]
        part[:, 1 : 1 + num_times] = times_enc[a:b]
        part[:, coords_cols] = 0.0
        part[:, geo_cols] = rdata.geoinfos[a:b]
        part[:, geo_cols.stop :] = rdata.data[a:b]
        if nan_to_num:
            torch.nan_to_num_(part, nan=mask_value, posinf=float("inf"), neginf=float("-inf"))
        else:
            part[torch.isnan(part)] = mask_value

    def gather_tokens(a, b):
        torch.index_select(rows, 0, idxs_data[a:b], out=tokens[a:b])
        coords_local = get_source_coords_local(
            coords_padded[idxs_data[a:b]], hpy_verts_rots, masked_points_per_cell, (a, b)
        ).to(dtype)
        coords_local[torch.isnan(coords_local)] = mask_value
        tokens[a:b, coords_cols] = coords_local

    with ThreadPoolExecutor(num_threads) as pool:
        list(pool.map(fill_rows, *_row_ranges(num_points)))
        list(pool.map(gather_tokens, *_row_ranges(len(idxs_data))))
    return tokens


def _source_tokens_packed(
    idxs_data,
    token_size,
    masked_points_per_cell,
    times_enc,
    coords_padded,
    stream_id,
    rdata,
    hpy_verts_rots,
    mask_value,
    nan_to_num,
    num_threads,
):
    """The tokens of tokenize_apply_mask_source_direct as PackedTokens (`source_tokens_unpadded`):
    the real points of each token, the number of them and the token's padding row, instead of
    the (tokens, token_size, channels) tensor.

    The block of rows of all points (NaN masked) is built as there, and the rows sent are taken
    from it with one gather. The local coordinates are computed by get_source_coords_local on all
    token rows, padding included, in the same calls as there (one call, or the ranges of
    _row_ranges on threads), so every value is the one of the padded tensor (elementwise
    sin/cos/atan2 may round differently at other positions of a tensor). The padding rows of a
    token are its padding point with the local coordinates of its cell; a token whose padding rows
    do not all have the bits of its first one (possible in the scalar tail of a kernel), or whose
    real points do not come first, is sent with all its rows. With num_threads > 1 and one torch
    thread, the block of rows, the local coordinates and the gather run on threads, over the
    ranges of _row_ranges."""
    # the dtype torch.cat gives the tokens in tokenize_apply_mask_source (local coordinates are
    # float32)
    stream_ids = torch.full([1, 1], stream_id, dtype=torch.float32)
    dtype = stream_ids.dtype
    for field in (times_enc, rdata.geoinfos, rdata.data):
        dtype = torch.promote_types(dtype, field.dtype)
    num_times, num_geo = times_enc.shape[1], rdata.geoinfos.shape[1]
    coords_cols = slice(1 + num_times, 3 + num_times)
    geo_cols = slice(3 + num_times, 3 + num_times + num_geo)
    threads = num_threads > 1 and torch.get_num_threads() == 1

    # all fields of all points in one block of rows after the padding row, NaN masked
    num_points = len(rdata.datetimes)
    rows = torch.empty((num_points + 1, geo_cols.stop + rdata.data.shape[1]), dtype=dtype)
    rows[0, 0] = stream_ids[0, 0]
    rows[0, 1:] = 0.0

    def fill_rows(a, b):
        part = rows[1 + a : 1 + b]
        part[:, 0] = stream_ids[0, 0]
        part[:, 1 : 1 + num_times] = times_enc[a:b]
        part[:, coords_cols] = 0.0
        part[:, geo_cols] = rdata.geoinfos[a:b]
        part[:, geo_cols.stop :] = rdata.data[a:b]
        if nan_to_num:
            torch.nan_to_num_(part, nan=mask_value, posinf=float("inf"), neginf=float("-inf"))
        else:
            part[torch.isnan(part)] = mask_value

    # local coordinates of all token rows, padding included
    num_slots = len(idxs_data)

    def fill_coords(a, b):
        part = get_source_coords_local(
            coords_padded[idxs_data[a:b]], hpy_verts_rots, masked_points_per_cell, (a, b)
        ).to(dtype)
        part[torch.isnan(part)] = mask_value
        coords_local[a:b] = part

    if threads:
        coords_local = torch.empty((num_slots, 2), dtype=dtype)
        with ThreadPoolExecutor(num_threads) as pool:
            list(pool.map(fill_rows, *_row_ranges(num_points)))
            list(pool.map(fill_coords, *_row_ranges(num_slots)))
    else:
        fill_rows(0, num_points)
        # one call on all rows, as in tokenize_apply_mask_source_direct
        coords_local = get_source_coords_local(
            coords_padded[idxs_data], hpy_verts_rots, masked_points_per_cell
        ).to(dtype)
        coords_local[torch.isnan(coords_local)] = mask_value

    # the rows of each token sent: its real points (index > 0), which come first, or all rows
    num_tokens = num_slots // token_size
    real = (idxs_data > 0).view(num_tokens, token_size)
    num_real = real.sum(1)
    first_rows = torch.arange(token_size) < num_real.unsqueeze(1)
    # the padding coordinates of each token: those of its first padding row (any row if none)
    first_pad = (torch.arange(num_tokens), num_real.clamp(max=token_size - 1))
    pad_coords = coords_local.view(num_tokens, token_size, 2)[first_pad]
    # bitwise, both coordinates in one integer if they are float32
    slot_bits = bits(coords_local)
    if slot_bits.dtype == torch.int32:
        slot_bits = slot_bits.view(torch.int64)
    slot_bits = slot_bits.view(num_tokens, token_size, -1)
    same_coords = (slot_bits == slot_bits[first_pad].unsqueeze(1)).all(2)
    padded_as_sent = ((real == first_rows) & (real | same_coords)).all(1)
    lens = torch.where(padded_as_sent, num_real, token_size)
    slots = torch.nonzero((real | ~padded_as_sent.unsqueeze(1)).view(-1)).squeeze(1)
    del real, first_rows, slot_bits, same_coords

    # the rows sent, one gather from the block (padding rows of tokens sent whole take row 0)
    src = idxs_data[slots]
    sent = torch.empty((len(slots), rows.shape[1]), dtype=dtype)

    def gather_rows(a, b):
        torch.index_select(rows, 0, src[a:b], out=sent[a:b])
        sent[a:b, coords_cols] = coords_local[slots[a:b]]

    if threads:
        with ThreadPoolExecutor(num_threads) as pool:
            list(pool.map(gather_rows, *_row_ranges(len(slots))))
    else:
        gather_rows(0, len(slots))
    pad_row = rows[0].clone()

    return PackedTokens(sent, lens, pad_coords, pad_row, coords_cols.start, token_size)


def tokenize_apply_mask_target(
    stream_id,
    hl,
    idxs_cells,
    idxs_cells_lens,
    mask_tokens,
    mask_channels,
    rdata,
    time_win,
    hpy_verts_rots,
    hpy_verts_local,
    hpy_nctrs,
    enc_time,
    need_values=True,
    need_coords=True,
    counts_bincount=False,
    coords_table=None,
):
    """
    Apply masking to the data.

    Conceptually, the data is a matrix with the rows corresponding to data points / tokens and
    the cols the channels. Thereby mask_tokens acts on the rows, grouped according to the tokens as
    specified in idxs_cells and mask_channels acts on the columns.

    """

    def return_empty(rdata, idxs_cells_lens):
        do = torch.zeros([0, rdata.data.shape[-1]])
        coords = torch.zeros([0, rdata.coords.shape[-1]])
        dt = np.array([], dtype=np.datetime64)
        masked_points_per_cell = torch.zeros(len(idxs_cells_lens), dtype=torch.int32)
        # data, datetimes, coords, coords_local, masked_points_per_cell
        return do, dt, coords, coords, masked_points_per_cell

    # convert to token level, forgetting about cells
    idxs_tokens = [i for t in idxs_cells for i in t]
    idxs_lens = [i for t in idxs_cells_lens for i in t]

    # apply spatial masking on a per token level
    if mask_tokens is None:
        return return_empty(rdata, idxs_cells_lens)

    # filter tokens using mask to obtain flat per data point index list
    idxs_data = [t for t, m in zip(idxs_tokens, mask_tokens, strict=True) if m]

    if len(idxs_data) == 0:
        return return_empty(rdata, idxs_cells_lens)

    idxs_data = torch.cat(idxs_data)

    # apply mask
    datetimes = np.atleast_1d(rdata.datetimes[idxs_data])
    coords = rdata.coords[idxs_data]
    # datapoints without values (inference without targets) have no data rows
    if not need_values:  # the caller uses only the coordinates
        data = None
    else:
        data = rdata.data[idxs_data] if len(rdata.data) > 0 else rdata.data

    if mask_channels is not None:
        assert False, "to be implemented"
        # data = data_padded[ : channel_mask]

    if not need_coords:  # the caller uses only the values
        return data, datetimes, coords, None, None

    datetimes_enc = enc_time(datetimes, time_win)
    geoinfos = rdata.geoinfos[idxs_data]

    if counts_bincount:
        _, masked_points_per_cell = masked_counts_per_cell(idxs_cells_lens, idxs_lens, mask_tokens)
    else:
        num_tokens_per_cell = [len(idxs) for idxs in idxs_cells_lens]
        mask_tokens_per_cell = torch.split(torch.from_numpy(mask_tokens), num_tokens_per_cell)
        masked_points_per_cell = torch.tensor(
            [
                torch.tensor([len(t) for t, m in zip(tt, mm, strict=False) if m]).sum()
                for tt, mm in zip(idxs_cells, mask_tokens_per_cell, strict=False)
            ]
        ).to(dtype=torch.int32)

    # compute encoding of target coordinates used in prediction network
    if torch.tensor(idxs_lens).sum() > 0:
        coords_local = get_target_coords_local(
            stream_id,
            hl,
            masked_points_per_cell,
            coords,
            geoinfos,
            datetimes_enc,
            hpy_verts_rots,
            hpy_verts_local,
            hpy_nctrs,
            coords_table,
        )
        coords_local.requires_grad = False
    else:
        coords_local = torch.tensor([])

    return data, datetimes, coords, coords_local, masked_points_per_cell


def get_source_coords_local(
    coords: Tensor,
    hpy_verts_rots: Tensor,
    masked_points_per_cell,
    rows=None,
) -> list[Tensor]:
    """Compute simple local coordinates for a set of 3D positions on the unit sphere.

    With rows, a range (start, end) of _row_ranges, coords are those rows of all rows and the
    result is those rows of the result for all rows."""

    # remove padding from coords
    posr3 = s2tor3(*theta_phi_to_standard_coords(coords))
    if rows is None or rows[0] == 0:
        posr3[0, 0] = 0.0
        posr3[0, 1] = 0.0
        posr3[0, 2] = 0.0

    if rows is not None:
        # the rows of each cell in the range
        cell_ends = torch.cumsum(masked_points_per_cell, 0)
        cell_starts = cell_ends - masked_points_per_cell
        masked_points_per_cell = cell_ends.clamp(*rows) - cell_starts.clamp(*rows)
    rots = torch.repeat_interleave(hpy_verts_rots, masked_points_per_cell, dim=0)
    # BMM only works for b x n x m and b x m x 1
    # adding a dummy dimension to posr3
    vec_rot = torch.bmm(rots, posr3.unsqueeze(-1)).squeeze(-1)
    vec_scaled = r3tos2(vec_rot).to(torch.float32)

    # TODO: vec_scaled are small -> should they be normalized/rescaled?

    return vec_scaled


def _rotate_points_per_cell(cell_rots, points, points_per_cell):
    """Apply each healpix cell's 3x3 rotation to the points that belong to it.

    ``points`` is already concatenated; ``points_per_cell[i]`` is the number of rows
    that belong to cell ``i`` (zero for empty cells). Equivalent to concatenating a
    per-cell list and then ``locs_to_cell_coords_ctrs``, but without building that list.
    """
    cell_index = torch.repeat_interleave(
        torch.arange(points_per_cell.shape[0], device=points.device),
        points_per_cell.to(device=points.device, dtype=torch.int64),
    )
    return torch.bmm(cell_rots[cell_index], points.unsqueeze(-1)).squeeze(-1)


def get_target_coords_local(
    stream_id,
    hlc,
    masked_points_per_cell,
    coords,
    target_geoinfos,
    target_times,
    verts_rots,
    verts_local,
    nctrs,
    coords_table=None,
):
    """Generate local coordinates for target coords w.r.t healpix cell vertices and
    and for healpix cell vertices themselves

    With coords_table (build_target_coords_table) holding all points, their rows come from it.
    """

    if coords_table is not None:
        a = _target_coords_from_table(
            coords_table, stream_id, coords, target_geoinfos, target_times
        )
        if a is not None:
            return a

    target_coords = s2tor3(*theta_phi_to_standard_coords(coords))

    if target_coords.shape[0] == 0:
        return torch.tensor([])

    verts00_rots, verts10_rots, verts11_rots, verts01_rots, vertsmm_rots = verts_rots

    a = torch.zeros(
        [
            *target_coords.shape[:-1],
            1 + target_geoinfos.shape[1] + target_times.shape[1] + 5 * (3 * 5) + 3 * 8,
        ]
    )
    a[0] = stream_id
    geoinfo_offset = 1
    a[..., geoinfo_offset : geoinfo_offset + target_times.shape[1]] = target_times
    geoinfo_offset += target_times.shape[1]
    a[..., geoinfo_offset : geoinfo_offset + target_geoinfos.shape[1]] = target_geoinfos
    geoinfo_offset += target_geoinfos.shape[1]

    ref = torch.tensor([1.0, 0.0, 0.0])
    counts = masked_points_per_cell

    occupied = counts > 0
    vls = torch.repeat_interleave(verts_local[occupied], counts[occupied], dim=0).transpose(0, 1)

    zi = 0
    a[..., (geoinfo_offset + zi) : (geoinfo_offset + zi + 3)] = ref - _rotate_points_per_cell(
        verts00_rots, target_coords, counts
    )

    zi = 3
    a[..., (geoinfo_offset + zi) : (geoinfo_offset + zi + vls.shape[-1])] = vls[0]

    zi = 15
    a[..., (geoinfo_offset + zi) : (geoinfo_offset + zi + 3)] = ref - _rotate_points_per_cell(
        verts10_rots, target_coords, counts
    )

    zi = 18
    a[..., (geoinfo_offset + zi) : (geoinfo_offset + zi + vls.shape[-1])] = vls[1]

    zi = 30
    a[..., (geoinfo_offset + zi) : (geoinfo_offset + zi + 3)] = ref - _rotate_points_per_cell(
        verts11_rots, target_coords, counts
    )

    zi = 33
    a[..., (geoinfo_offset + zi) : (geoinfo_offset + zi + vls.shape[-1])] = vls[2]

    zi = 45
    a[..., (geoinfo_offset + zi) : (geoinfo_offset + zi + 3)] = ref - _rotate_points_per_cell(
        verts01_rots, target_coords, counts
    )

    zi = 48
    a[..., (geoinfo_offset + zi) : (geoinfo_offset + zi + vls.shape[-1])] = vls[3]

    zi = 60
    a[..., (geoinfo_offset + zi) : (geoinfo_offset + zi + 3)] = ref - _rotate_points_per_cell(
        vertsmm_rots, target_coords, counts
    )

    zi = 63
    a[..., (geoinfo_offset + zi) : (geoinfo_offset + zi + vls.shape[-1])] = vls[4]

    # Eight neighbor-center frames: one vecs_to_rots + batched matmul instead of
    # eight list-split round trips through locs_to_ctr_coords.
    n_nbors, n_cells, _ = nctrs.shape
    nbor_rots = vecs_to_rots(nctrs.reshape(-1, 3)).to(torch.float32).reshape(n_nbors, n_cells, 3, 3)
    cell_index = torch.repeat_interleave(
        torch.arange(n_cells, device=target_coords.device),
        counts.to(device=target_coords.device, dtype=torch.int64),
    )
    rotated_nbors = torch.matmul(
        nbor_rots[:, cell_index],
        target_coords.unsqueeze(0).unsqueeze(-1).expand(n_nbors, -1, -1, -1),
    ).squeeze(-1)
    tcs_ctrs = (ref - rotated_nbors).permute(1, 0, 2).reshape(target_coords.shape[0], -1)
    zi = 75
    a[..., (geoinfo_offset + zi) : (geoinfo_offset + zi + (3 * 8))] = tcs_ctrs

    # remaining geoinfos (zenith angle etc)
    zi = 99
    a[..., (geoinfo_offset + zi) :] = target_coords[..., (geoinfo_offset + 2) :]

    # Careful when merging develop-ssl into develop.
    # This is not to be merged in to develop.
    a[..., 98] = np.sin(coords[:, 0])
    a[..., 97] = np.cos(coords[:, 0])
    a[..., 96] = np.sin(coords[:, 1])
    a[..., 95] = np.cos(coords[:, 1])

    return a


def _coords_keys(coords: Tensor) -> Tensor:
    """One int64 per point: the bits of its float32 latitude and longitude."""
    bits = coords.contiguous().view(torch.int32).to(torch.int64)
    return (bits[:, 0] << 32) | (bits[:, 1] & 0xFFFFFFFF)


def build_target_coords_table(grid, hl, num_geoinfos, verts_rots, verts_local, nctrs):
    """get_target_coords_local of all points of a grid (float32 lat, lon), with zero times and
    geoinfos. The other columns depend only on the point (elementwise math on its coordinates and
    on its cell, which they give), so target windows can take the rows of their points from here,
    as long as CPU float32 matmuls stay float32 (not with set_float32_matmul_precision("medium")).
    Points with NaN coordinates, which windows never hold, are left out.
    Returns the sorted keys of the points (_coords_keys) and their rows.
    """
    grid = torch.as_tensor(grid)
    grid = grid[torch.isfinite(grid).all(dim=1)]
    idxs_ord, counts = hpy_cell_splits(grid, hl)
    grid = grid[torch.from_numpy(idxs_ord)]
    rows = get_target_coords_local(
        0,
        hl,
        torch.from_numpy(counts),
        grid,
        torch.zeros(len(grid), num_geoinfos),
        torch.zeros(len(grid), 5),
        verts_rots,
        verts_local,
        nctrs,
    )
    keys, order = torch.sort(_coords_keys(grid))
    return keys, rows[order]


def _target_coords_from_table(coords_table, stream_id, coords, target_geoinfos, target_times):
    """get_target_coords_local from the rows of build_target_coords_table, or None if the table
    does not hold every point or the columns do not match."""
    keys, rows = coords_table
    num_times = target_times.shape[1]
    offset = 1 + num_times + target_geoinfos.shape[1]
    if (
        len(coords) == 0
        or coords.dtype != torch.float32
        or rows.shape[1] != offset + 99
        or offset > 95  # columns 95-98 are written last, over the times and geoinfos
    ):
        return None
    point_keys = _coords_keys(coords)
    idxs = torch.searchsorted(keys, point_keys).clamp_(max=len(keys) - 1)
    if not torch.equal(keys[idxs], point_keys):
        return None
    a = rows.index_select(0, idxs)
    a[0, 0] = stream_id
    a[:, 1 : 1 + num_times] = target_times
    a[:, 1 + num_times : offset] = target_geoinfos
    return a
