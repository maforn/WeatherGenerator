# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import override

import anemoi.datasets as anemoi_datasets
import numpy as np
import torch
from anemoi.datasets.data import MissingDateError
from anemoi.datasets.data.dataset import Dataset
from anemoi.utils.dates import frequency_to_timedelta
from numpy.typing import NDArray

from weathergen.common.config import timedelta_to_str
from weathergen.datasets.data_reader_base import (
    DataReaderBase,
    DataReaderTimestep,
    ReaderData,
    TimeWindowHandler,
    TIndex,
    check_reader_data,
    shuffle_idxs,
)
from weathergen.train.utils import Stage
from weathergen.utils.io_timing import io_timer

_logger = logging.getLogger(__name__)


def _take_var_axis(
    arr: NDArray[np.float32], var_idx: list[int] | NDArray, torch_ops: bool = False
) -> NDArray[np.float32]:
    """Select variables from a (time, var, grid) cube.

    Matches ``arr.transpose(0, 2, 1).reshape(time * grid, n_var)[:, var_idx]`` without
    materialising the unused variables. The n320 ERA5 chunk stores all 113 variables
    together, so the zarr read cannot be smaller; this only cuts the CPU transpose.
    With torch_ops (reader_torch_ops) the same copies run as torch ops, on the torch threads.
    """
    n_time, _, n_grid = arr.shape
    n_sel = len(var_idx)
    if n_sel == 0:
        return np.empty((n_time * n_grid, 0), dtype=arr.dtype)
    if torch_ops:
        idx = torch.from_numpy(np.asarray(var_idx, dtype=np.int64))
        selected = torch.from_numpy(arr).index_select(1, idx)
        return selected.transpose(1, 2).contiguous().reshape(n_time * n_grid, n_sel).numpy()
    selected = arr[:, np.asanyarray(var_idx, dtype=np.intp), :]
    return np.ascontiguousarray(selected.transpose(0, 2, 1)).reshape(n_time * n_grid, n_sel)


# rows per chunk of _take_rows_chunks: a chunk of the selected variables stays in the cache for
# the transpose; not a power of two, so its rows do not share cache sets
_TAKE_CHUNK = 10_000


def _take_rows_chunks(arr, g_rows, bounds, var_idxs, outs, num_threads):
    """The copies of _take_rows, each selected variable alone (np.take reads its row of the cube in
    order) into a buffer of a chunk of rows that stays in the cache for the transpose. The chunks
    run on num_threads threads, each with its own buffer: np.take and the copies release the GIL"""
    var_idxs = [np.asanyarray(v, dtype=np.intp) for v in var_idxs]
    chunks = [
        (t, a, min(a + _TAKE_CHUNK, bounds[t + 1]))
        for t in range(len(bounds) - 1)
        for a in range(bounds[t], bounds[t + 1], _TAKE_CHUNK)
    ]

    def take(chunks):
        buf = np.empty((max(map(len, var_idxs), default=0), _TAKE_CHUNK), dtype=arr.dtype)
        for t, a, b in chunks:
            for out, v in zip(outs, var_idxs, strict=True):
                block = buf[: len(v), : b - a]
                for k, var in enumerate(v):
                    # g_rows are in range: mode="clip" only skips the buffer of mode="raise"
                    np.take(arr[t, var], g_rows[a:b], out=block[k], mode="clip")
                out[a:b] = block.T

    if num_threads == 1:
        take(chunks)
        return
    with ThreadPoolExecutor(num_threads) as pool:
        list(pool.map(take, [chunks[i::num_threads] for i in range(num_threads)]))


def _take_rows(
    arr: NDArray[np.float32], rows: NDArray[np.int64], var_idxs: list, num_threads: int = 0
) -> list[NDArray[np.float32]]:
    """``[_take_var_axis(arr, v)[rows] for v in var_idxs]`` for a (time, var, grid) cube without
    copying every row first: the same arrays. ``rows`` index the time-major (time, grid) points.
    With num_threads > 0 (target_subset_take_threads) _take_rows_chunks makes the copies."""
    n_time, _, n_grid = arr.shape
    order = None
    if len(rows) > 1 and np.any(rows[1:] < rows[:-1]):
        order = np.argsort(rows, kind="stable")
        rows = rows[order]
    t_rows, g_rows = np.divmod(rows, n_grid)
    bounds = np.searchsorted(t_rows, np.arange(n_time + 1))
    outs = [np.empty((len(rows), len(v)), dtype=arr.dtype) for v in var_idxs]
    if num_threads > 0:
        _take_rows_chunks(arr, g_rows, bounds, var_idxs, outs, num_threads)
    else:
        for t in range(n_time):
            start, end = bounds[t], bounds[t + 1]
            if start < end:
                block = np.take(arr[t], g_rows[start:end], axis=1)
                for out, v in zip(outs, var_idxs, strict=True):
                    out[start:end] = block[np.asanyarray(v, dtype=np.intp)].T
    if order is not None:
        for i, out in enumerate(outs):
            outs[i] = np.empty_like(out)
            outs[i][order] = out
    return outs


def _repeat_latlon(
    latitudes: NDArray[np.float32], longitudes: NDArray[np.float32], n_times: int
) -> NDArray[np.float32]:
    """Repeat (lat, lon) once per timestep. Same values as concatenate + vstack."""
    latlon = np.column_stack((latitudes, longitudes))
    if n_times == 1:
        return latlon
    return np.tile(latlon, (n_times, 1))


class DataReaderAnemoi(DataReaderTimestep):
    "Wrapper for Anemoi datasets"

    def __init__(
        self,
        tw_handler: TimeWindowHandler,
        filename: Path,
        stream_info: dict,
        stage: Stage,
    ) -> None:
        """
        Construct data reader for anemoi dataset

        Parameters
        ----------
        filename :
            filename (and path) of dataset
        stream_info :
            information about stream

        Returns
        -------
        None
        """

        # open  dataset to peak that it is compatible with requested parameters
        sname = stream_info["name"]
        with io_timer(sname, "anemoi init : open_dataset"):
            ds0: Dataset = anemoi_datasets.open_dataset(filename)
        # If there is no overlap with the time range, the dataset will be empty
        with io_timer(sname, "anemoi init : read dates"):
            ds0_dates = ds0.dates
        if tw_handler.t_start >= ds0_dates[-1] or tw_handler.t_end <= ds0_dates[0]:
            name = stream_info["name"]
            _logger.warning(f"{name} is not supported over data loader window. Stream is skipped.")
            super().__init__(tw_handler, stream_info)
            self.init_empty()
            return

        kwargs = {}
        if "frequency" in stream_info:
            frequency = timedelta_to_str(stream_info["frequency"])
            kwargs["frequency"] = frequency
        if "subsampling_rate" in stream_info:
            name = stream_info["name"]
            _logger.warning(
                f"subsampling_rate specified for anemoi dataset for stream {name}. "
                + "Use frequency instead."
            )
        with io_timer(sname, "anemoi init : open_dataset subset"):
            ds: Dataset = anemoi_datasets.open_dataset(
                ds0, **kwargs, start=tw_handler.t_start, end=tw_handler.t_end
            )

        # force_frequency overrides the frequency the dataset reports
        if stream_info.get("force_frequency") is None:
            period = np.timedelta64(ds.frequency)
        else:
            period = np.timedelta64(frequency_to_timedelta(stream_info.get("force_frequency")))
        data_start_time = ds.dates[0]
        data_end_time = ds.dates[-1]
        assert data_start_time is not None and data_end_time is not None, (
            data_start_time,
            data_end_time,
        )
        super().__init__(
            tw_handler,
            stream_info,
            data_start_time,
            data_end_time,
            period,
        )
        # If there is no overlap with the time range, no need to keep the dataset.
        if tw_handler.t_start >= data_end_time or tw_handler.t_end <= data_start_time:
            self.init_empty()
            return
        else:
            self.ds = ds
            self.len = len(ds)

        # caches lats and lons
        with io_timer(sname, "anemoi init : read lat/lon"):
            self.latitudes = _clip_lat(ds.latitudes)
            self.longitudes = _clip_lon(ds.longitudes)
        self._latlon = np.column_stack((self.latitudes, self.longitudes))

        # select/filter requested source channels
        if stream_info.get(str(stage) + "_source_channels") is None:
            self.source_idx = self.select_channels(ds, "source")
            self.source_channels = [ds.variables[i] for i in self.source_idx]
        else:
            self.source_channels = stream_info.get(str(stage) + "_source_channels")
            self.source_idx = [ds.variables.index(ch) for ch in self.source_channels]

        # select/filter requested target channels
        if stream_info.get(str(stage) + "_target_channels") is None:
            self.target_idx = self.select_channels(ds, "target")
            self.target_channels = [ds.variables[i] for i in self.target_idx]
        else:
            self.target_channels = stream_info.get(str(stage) + "_target_channels")
            self.target_idx = [ds.variables.index(ch) for ch in self.target_channels]

        # get target channel weights from stream config
        if stream_info.get("target_channel_weights") is None:
            self.target_channel_weights = self.parse_target_channel_weights()
        else:
            self.target_channel_weights = stream_info.get("target_channel_weights")

        # select/filter requested geoinfo channels (can be any variable, not just constant-in-time)
        if stream_info.get("geoinfo_channels") is None:
            self.geoinfo_idx = self.select_geoinfo_channels(ds)
            self.geoinfo_channels = [ds.variables[i] for i in self.geoinfo_idx]
        else:
            self.geoinfo_channels = stream_info.get("geoinfo_channels")
            self.geoinfo_idx = [ds.variables.index(ch) for ch in self.geoinfo_channels]

        # set geoinfo normalization statistics
        with io_timer(sname, "anemoi init : read statistics"):
            statistics = ds.statistics
        if len(self.geoinfo_idx) > 0:
            self.mean_geoinfo = statistics["mean"][self.geoinfo_idx]
            self.stdev_geoinfo = statistics["stdev"][self.geoinfo_idx]
        else:
            self.mean_geoinfo = np.zeros(0)
            self.stdev_geoinfo = np.ones(0)

        ds_name = stream_info["name"]
        _logger.info(f"{ds_name}: source channels: {self.source_channels}")
        _logger.info(f"{ds_name}: target channels: {self.target_channels}")
        _logger.info(f"{ds_name}: geoinfo channels: {self.geoinfo_channels}")

        self.properties = {
            "stream_id": 0,
        }
        self.mean = np.asarray(statistics["mean"], dtype=np.float32)
        self.stdev = np.asarray(statistics["stdev"], dtype=np.float32)

    @override
    def init_empty(self) -> None:
        super().init_empty()
        self.ds = None
        self.len = 0

    @override
    def length(self) -> int:
        return self.len

    def _subset_while_reading(self, idx: TIndex, num_subset: int) -> bool:
        # not for subclasses that read differently, nor for subsets that keep every row (copying
        # all of them here is slower than the default read)
        return (
            type(self)._get is DataReaderAnemoi._get
            and type(self).get_target is DataReaderBase.get_target
            and self.ds is not None
            and 0 <= num_subset < len(self._get_dataset_idxs(idx)[0]) * len(self._latlon)
        )

    @override
    def get_target_subset(
        self, idx: TIndex, rng, shuffle: bool, num_subset: int, read=None
    ) -> ReaderData:
        if not self._subset_while_reading(idx, num_subset):
            return super().get_target_subset(idx, rng, shuffle, num_subset, read)
        with io_timer(self.stream_info["name"], "reader get_target"):
            return self._get(idx, self.target_idx, subset=(rng, shuffle, num_subset), read=read)

    @override
    def read_target_subset(self, idx: TIndex, num_subset: int):
        if not self._subset_while_reading(idx, num_subset):
            return super().read_target_subset(idx, num_subset)
        t_idxs = self._get_dataset_idxs(idx)[0]
        return self._read_window(t_idxs[0], t_idxs[-1] + 1)

    def _read_window(self, didx_start, didx_end) -> NDArray[np.float32]:
        # (time, var, ensemble, grid) → (time, var, grid). Already float32 on disk.
        with io_timer(self.stream_info["name"], "anemoi _get : read data"):
            return np.asarray(self.ds[didx_start:didx_end][:, :, 0], dtype=np.float32)

    @override
    def _get(self, idx: TIndex, channels_idx: list[int], subset=None, read=None) -> ReaderData:
        """
        Get data for window (for either source or target, through public interface)

        Parameters
        ----------
        idx : int
            Index of temporal window
        channels_idx : np.array
            Selection of channels
        subset : (rng, shuffle, num_subset) of ReaderData.shuffle
            Keep only the rows it keeps, with the same draw, before the copies (get_target_subset)
        read : future of _read_window, run ahead (read_target_subset)

        Returns
        -------
        ReaderData providing coords, geoinfos, data, datetimes
        """

        (t_idxs, dtr) = self._get_dataset_idxs(idx)

        if self.ds is None or self.len == 0 or len(t_idxs) == 0:
            return ReaderData.empty(
                num_data_fields=len(channels_idx), num_geo_fields=len(self.geoinfo_idx)
            )

        assert t_idxs[0] >= 0, "index must be non-negative"
        didx_start = t_idxs[0]
        # End is inclusive
        didx_end = t_idxs[-1] + 1

        # extract number of time steps and collapse ensemble dimension
        # ds is a wrapper around zarr with get_coordinate_selection not being exposed since
        # subsetting is pushed to the ctor via frequency argument; this also ensures that no sub-
        # sampling is required here
        sname = self.stream_info["name"]
        try:
            cube = self._read_window(didx_start, didx_end) if read is None else read.result()
        except MissingDateError as e:
            _logger.debug(f"Date not present in anemoi dataset: {str(e)}. Skipping.")
            return ReaderData.empty(
                num_data_fields=len(channels_idx), num_geo_fields=len(self.geoinfo_idx)
            )

        with io_timer(sname, "anemoi _get : select channels + coords"):
            n_grid = len(self._latlon)
            if subset is not None and cube.shape[0] == len(t_idxs) and cube.shape[2] == n_grid:
                rows = shuffle_idxs(*subset, len(t_idxs) * n_grid)
                geoinfos, data = _take_rows(
                    cube, rows, [self.geoinfo_idx, channels_idx], self.target_subset_take_threads
                )
                coords = self._latlon[rows % n_grid]
                datetimes = self.ds.dates[didx_start:didx_end][rows // n_grid]
            else:
                geoinfos = _take_var_axis(cube, self.geoinfo_idx, self.reader_torch_ops)
                data = _take_var_axis(cube, channels_idx, self.reader_torch_ops)
                coords = np.tile(self._latlon, (len(t_idxs), 1))

                # date time matching #data points of data
                # Assuming a fixed frequency for the dataset
                datetimes = np.repeat(self.ds.dates[didx_start:didx_end], len(data) // len(t_idxs))

        rd = ReaderData(
            coords=coords,
            geoinfos=geoinfos,
            data=data,
            datetimes=datetimes,
        )
        check_reader_data(rd, dtr)

        return rd

    @override
    def _get_points(self, idx: TIndex) -> ReaderData:
        """
        Get the target points for window idx without reading the data

        The grid and the dates are known, so only geoinfo channels, which are variables of the
        dataset, require reading the window.
        """

        if len(self.geoinfo_idx) > 0:
            return super()._get_points(idx)

        (t_idxs, dtr) = self._get_dataset_idxs(idx)

        if self.ds is None or self.len == 0 or len(t_idxs) == 0:
            return ReaderData.empty(
                num_data_fields=len(self.target_idx), num_geo_fields=len(self.geoinfo_idx)
            )

        assert t_idxs[0] >= 0, "index must be non-negative"
        didx_start = t_idxs[0]
        # End is inclusive
        didx_end = t_idxs[-1] + 1

        coords = np.tile(self._latlon, (len(t_idxs), 1))
        rd = ReaderData(
            coords=coords,
            geoinfos=np.zeros((len(coords), 0), dtype=np.float32),
            data=np.zeros((0, len(self.target_idx)), dtype=np.float32),
            datetimes=np.repeat(self.ds.dates[didx_start:didx_end], len(self._latlon)),
        )
        check_reader_data(rd, dtr)

        return rd

    def select_channels(self, ds0: anemoi_datasets, ch_type: str) -> NDArray[np.int64]:
        """
        Select source or target channels

        Parameters
        ----------
        ds0 :
            raw anemoi dataset with available channels
        ch_type :
            "source" or "target", i.e channel type to select

        Returns
        -------
        ReaderData providing coords, geoinfos, data, datetimes

        """

        channels = self.stream_info.get(ch_type)
        channels_exclude = self.stream_info.get(ch_type + "_exclude", [])
        # sanity check
        is_empty = len(channels) == 0 if channels is not None else False
        if is_empty:
            stream_name = self.stream_info["name"]
            _logger.warning(f"No channel for {stream_name} for {ch_type}.")

        chs_idx = np.sort(
            [
                ds0.name_to_index[k]
                for (k, v) in ds0.typed_variables.items()
                if (
                    not v.is_computed_forcing
                    and not v.is_constant_in_time
                    and (
                        np.array([f == k for f in channels]).any() if channels is not None else True
                    )
                    and not np.array([f == k for f in channels_exclude]).any()
                )
            ]
        )

        return np.array(chs_idx, dtype=np.int64)

    def select_geoinfo_channels(self, ds0: anemoi_datasets) -> NDArray[np.int64]:
        """
        Select geoinfo channels (can be any variable, not just constant-in-time)

        Parameters
        ----------
        ds0 :
            raw anemoi dataset with available channels

        Returns
        -------
        NDArray of channel indices for geoinfo variables

        """

        geoinfo_channels = self.stream_info.get("geoinfo_channels", [])

        if len(geoinfo_channels) == 0:
            return np.array([], dtype=np.int64)

        # Select channels that match the geoinfo list (exact match required)
        chs_idx = np.sort(
            [ds0.name_to_index[k] for k in ds0.typed_variables.keys() if k in geoinfo_channels]
        )

        if len(chs_idx) == 0 and len(geoinfo_channels) > 0:
            stream_name = self.stream_info["name"]
            _logger.warning(
                f"No matching geoinfo channels found for {stream_name}. "
                f"Requested: {geoinfo_channels}"
            )

        return np.array(chs_idx, dtype=np.int64)


def _clip_lat(lats: NDArray) -> NDArray[np.float32]:
    """
    Clip latitudes to the range [-90, 90] and ensure periodicity.
    """
    return (2 * np.clip(lats, -90.0, 90.0) - lats).astype(np.float32)


def _clip_lon(lons: NDArray) -> NDArray[np.float32]:
    """
    Clip longitudes to the range [-180, 180] and ensure periodicity.
    """
    return ((lons + 180.0) % 360.0 - 180.0).astype(np.float32)
