# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import contextlib
import dataclasses
import gc
import logging
import pathlib
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from omegaconf import OmegaConf

from weathergen.common.config import Config
from weathergen.common.io import IOReaderData
from weathergen.datasets.batch import ModelBatch
from weathergen.datasets.data_reader_anemoi import DataReaderAnemoi
from weathergen.datasets.data_reader_base import (
    DataReaderBase,
    TimeWindowHandler,
    TIndex,
)
from weathergen.datasets.data_reader_obs import DataReaderObs
from weathergen.datasets.masking import Masker
from weathergen.datasets.stream_data import StreamData, spoof
from weathergen.datasets.tokenizer_masking import TokenizerMasking
from weathergen.datasets.utils import (
    get_tokens_lens,
)
from weathergen.readers_extra.registry import get_extra_reader
from weathergen.train.utils import Stage, get_batch_size_from_config
from weathergen.utils.distributed import is_root
from weathergen.utils.io_timing import io_timer
from weathergen.utils.utils import get_dtype, is_stream_diagnostic, is_stream_forcing

type AnyDataReader = DataReaderBase | DataReaderAnemoi | DataReaderObs
type StreamName = str

logger = logging.getLogger(__name__)

FORECAST_DEFAULTS = {
    "offset": 0,
    "time_step": np.timedelta64(0, "ms"),
    "policy": None,
    "num_steps": np.array([0], dtype=np.int32),
}


def get_source_tokens_dtype(cf: Config) -> torch.dtype | None:
    """
    Dtype the data loader workers convert the source tokens to, None to keep them as they are.

    With ``source_tokens_in_mixed_precision`` the tokens are converted to the mixed-precision
    dtype, which the embedding casts them to first anyway, so the model input is unchanged.
    Without ``with_mixed_precision`` the model runs in fp32, so the tokens are kept as they are.
    """
    if not (cf.with_mixed_precision and cf.get("source_tokens_in_mixed_precision", False)):
        return None
    return get_dtype(cf.mixed_precision_dtype)


def get_source_tokens_unpadded(cf: Config) -> bool:
    """
    ``source_tokens_unpadded``: the workers send the source tokens without their padding rows
    (PackedTokens), and the stream embedding pads them on the GPU. It is a form of the direct
    build, so it needs ``source_direct_build``; without it the key is ignored.
    """
    if not cf.get("source_tokens_unpadded", False):
        return False
    if not cf.get("source_direct_build", False):
        logger.warning("source_tokens_unpadded is ignored: it needs source_direct_build")
        return False
    return True


def set_loader_worker_threads(num_threads: int) -> None:
    """In a loader worker, run torch ops on num_threads threads (PyTorch starts every worker with
    one); 0, or outside a worker, changes nothing (loader_worker_num_threads)"""
    if num_threads > 0 and torch.utils.data.get_worker_info() is not None:
        torch.set_num_threads(num_threads)


@contextlib.contextmanager
def gc_paused(pause: bool):
    """With pause, the cyclic garbage collector is off inside the block, and on again after it if it
    was on before (get_batch_gc_pause: a batch's many small objects set off hundreds of
    collections, while reference counting frees them anyway)"""
    paused = pause and gc.isenabled()
    if paused:
        gc.disable()
    try:
        yield
    finally:
        if paused:
            gc.enable()


def get_target_coords_dtype(cf: Config, stream_info: dict) -> torch.dtype | None:
    """
    Dtype the data loader workers convert the target coordinates of a stream to, None to keep them.

    With ``target_coords_in_mixed_precision`` the coordinates of streams with a linear coordinate
    embedding are converted to the mixed-precision dtype: that embedding and the AdaLayerNorms of
    the decoder, their only users, start with a Linear layer, which casts them to it first anyway.
    The mlp embedding starts with a LayerNorm, and without ``with_mixed_precision`` the model runs
    in fp32, so there the coordinates are kept as they are. A stream with ``pred_spatial_shared``
    uses the embedding of that stream. Under FSDP the fp32 decoder units cast their inputs back to
    fp32 in each forward, so the GPU copy is halved only outside those forwards.
    """
    if not (cf.with_mixed_precision and cf.get("target_coords_in_mixed_precision", False)):
        return None
    shared = stream_info.get("pred_spatial_shared")
    embedding_info = cf.streams[shared] if shared is not None else stream_info
    if (embedding_info.get("embed_target_coords") or {}).get("net") != "linear":
        return None
    return get_dtype(cf.mixed_precision_dtype)


def _single_nonempty_reader_data(rdatas: list) -> IOReaderData | None:
    """
    IOReaderData.combine(rdatas) without copies, if one item has points and combine would
    return its arrays unchanged (`skip_single_reader_combine`); None otherwise

    combine concatenates onto empty arrays shaped like the first item, so the first item's
    dtypes and column counts must match the non-empty item's.
    """
    nonempty = [r for r in rdatas if not r.is_empty()]
    if len(nonempty) != 1:
        return None
    first, other = rdatas[0], nonempty[0]
    for name in ("coords", "geoinfos", "data", "datetimes"):
        a, b = getattr(first, name), getattr(other, name)
        if a.dtype != b.dtype or a.ndim != b.ndim or a.shape[1:] != b.shape[1:]:
            return None
    # the checks of combine
    for r in rdatas:
        n_datapoints = len(r.datetimes)
        assert r.coords.shape == (n_datapoints, 2), "number of datapoints do not match"
        assert r.geoinfos.shape[0] == n_datapoints, "number of datapoints do not match"
        assert len(r.data) in (0, n_datapoints), "number of datapoints do not match"
    return IOReaderData(
        other.coords, other.geoinfos, other.data, other.datetimes, bool(other.is_spoof)
    )


def collect_datasources(
    stream_datasets: list,
    idx: int,
    type: str,
    rng,
    with_values: bool = True,
    reads=None,
    skip_single_reader_combine: bool = False,
) -> IOReaderData:
    """
    Utility function to collect all sources / targets from streams list

    rng and num_subset are used to drop data; with_values=False collects the target points
    without their values (inference without targets); reads: the reads done ahead, by
    (id(reader), type, idx) (stream_read_ahead); skip_single_reader_combine: no concatenation
    of the readers when only one has points
    """

    rdatas = []

    for ds in stream_datasets:
        # number of points to sub-sample
        num_subset = -1

        if type == "source":
            get_reader_data = ds.get_source
            normalize_channels = ds.normalize_source_channels
            shuffle = ds.stream_info.get("shuffle_source", False)
        elif type == "target":
            get_reader_data = ds.get_target if with_values else ds.get_target_points
            normalize_channels = ds.normalize_target_channels
            num_subset = ds.stream_info.get("max_num_targets", -1)
            shuffle = ds.stream_info.get("shuffle_target", False)
        else:
            assert False, "invalid value for argument `type`"

        sname = ds.stream_info["name"]
        # get source (of potentially multi-step length)
        if type == "target" and with_values and ds.target_subsample_in_reader:
            # the reader keeps only the rows the shuffle below would keep, with the same draw;
            # the whole window read ahead is freed right after
            read = None if reads is None else reads.pop((id(ds), type, idx), None)
            rdata = ds.get_target_subset(idx, rng, shuffle, num_subset, read)
            del read
            shuffle, num_subset = False, -1
        elif reads is not None and (id(ds), type, idx) in reads:
            rdata = reads.pop((id(ds), type, idx)).result()
        else:
            rdata = get_reader_data(idx)
        with io_timer(sname, f"{type} shuffle + remove nan coords"):
            rdata = rdata.shuffle(rng, shuffle, num_subset).remove_nan_coords_and_geoinfos(
                ds.skip_all_valid_filter_copy, ds.nan_filter_by_column, ds.nan_filter_any_first
            )
        with io_timer(sname, f"{type} normalize"):
            rdata.data = normalize_channels(rdata.data)
            rdata.geoinfos = ds.normalize_geoinfos(rdata.geoinfos)
        rdatas += [rdata]

    sname = stream_datasets[0].stream_info["name"] if stream_datasets else ""
    with io_timer(sname, f"{type} combine readers"):
        if (
            skip_single_reader_combine
            and (combined := _single_nonempty_reader_data(rdatas)) is not None
        ):
            return combined
        return IOReaderData.combine(rdatas)


@dataclasses.dataclass
class _Stream:
    info: Config
    readers: list[DataReaderBase]


class MultiStreamDataSampler(torch.utils.data.IterableDataset):
    # set from cf in __init__; off for samplers built without it
    skip_single_reader_combine = False

    def __init__(self, cf: Config, mode_cfg: dict, stage: Stage):
        super(MultiStreamDataSampler, self).__init__()

        self.mode_cfg = mode_cfg
        self._stage = stage

        self.mini_epoch = 0
        self.mask_value = 0.0
        self.source_dtype = get_source_tokens_dtype(cf)
        self.target_coords_dtypes = {
            name: get_target_coords_dtype(cf, si) for name, si in cf.streams.items()
        }
        self.source_cast_threads = cf.get("source_cast_threads", 0)
        self.target_nan_first_value = cf.get("target_nan_first_value", False)
        self.release_yielded_batch = cf.get("release_yielded_batch", False)
        self.get_batch_gc_pause = cf.get("get_batch_gc_pause", False)
        self.loader_worker_num_threads = cf.get("loader_worker_num_threads", 0)
        self.stream_read_ahead = cf.get("stream_read_ahead", False)
        self.stream_read_ahead_first_window = cf.get("stream_read_ahead_first_window", False)
        # no concatenation of a stream's readers when only one has points, same batches
        self.skip_single_reader_combine = cf.get("skip_single_reader_combine", False)
        self.rank = cf.rank
        self.world_size = cf.world_size
        self.diffusion_model_conditioning = cf.get("diffusion", {}).get("conditioning", None)
        self.repeat_data = cf.data_loading.get("repeat_data_in_mini_epoch", False)

        # initialise healpix
        self.healpix_level = cf.healpix_level
        self.num_healpix_cells = 12 * 4**self.healpix_level
        self.masker = Masker(cf.healpix_level, stage, cf.streams, self.mode_cfg)
        self.tokenizer = TokenizerMasking(
            cf.healpix_level,
            self.masker,
            target_requested_fields_only=cf.get("target_requested_fields_only", False),
            masked_counts_bincount=cf.get("masked_counts_bincount", False),
            fast_time_encoding=cf.get("fast_time_encoding", False),
            skip_train_inverse_indices=cf.get("skip_train_inverse_indices", False),
            source_direct_build=cf.get("source_direct_build", False),
            hpy_sort_key=cf.get("hpy_sort_key", False),
            hpy_ang2pix_threads=cf.get("hpy_ang2pix_threads", 0),
            source_nan_to_num=cf.get("source_nan_to_num", False),
            hpy_sort_threads=cf.get("hpy_sort_threads", 0),
            tokenize_spacetime_coords_only=cf.get("tokenize_spacetime_coords_only", False),
            source_build_threads=cf.get("source_build_threads", 0),
            hpy_sort_chunks=cf.get("hpy_sort_chunks", False),
            hpy_splits_masked=cf.get("hpy_splits_masked", False),
            reader_tensors_no_copy=cf.get("reader_tensors_no_copy", False),
            source_tokens_unpadded=get_source_tokens_unpadded(cf),
        )

        forecast_cfg = FORECAST_DEFAULTS | OmegaConf.to_object(mode_cfg.get("forecast", {}))
        self.output_offset = forecast_cfg["offset"]
        self.time_step = forecast_cfg["time_step"]
        self.forecast_policy = forecast_cfg["policy"]
        steps = np.array(forecast_cfg["num_steps"], dtype=np.int32).reshape(-1)
        self.list_num_forecast_steps = np.array(steps, dtype=np.int32)

        # teacher_time_offset: number of time windows to shift the teacher's input
        # relative to the student's. When > 0 the teacher sees a future time window.
        # Only active when student_teacher mode is used; ignored in masking mode to
        # prevent stale offsets from JEPA pretraining leaking into forecasting
        # finetuning/inference (where it would shift all target times by one window).
        training_mode = mode_cfg.get("training_mode", [])
        if "student_teacher" in training_mode:
            self.teacher_time_offset = mode_cfg.get("teacher_time_offset", 0)
        else:
            configured_offset = mode_cfg.get("teacher_time_offset", 0)
            if configured_offset != 0:
                logger.warning(
                    f"teacher_time_offset={configured_offset} is set but training_mode="
                    f"{training_mode} does not include 'student_teacher'. "
                    "Ignoring teacher_time_offset (setting to 0)."
                )
            self.teacher_time_offset = 0

        self.batch_size = get_batch_size_from_config(mode_cfg)
        self.num_workers = cf.data_loading.num_workers
        self.shuffle = mode_cfg.shuffle

        self.len_timedelta = mode_cfg.time_window_len
        self.step_timedelta = mode_cfg.time_window_step
        tw = TimeWindowHandler(
            self.mode_cfg.start_date,
            self.mode_cfg.end_date,
            self.len_timedelta,
            self.step_timedelta,
        )

        # needed as offset for permutations
        source_cfgs = self.mode_cfg.get("model_input")
        self.max_input_steps = np.array(
            [sc.get("num_steps_input", 1) for _, sc in source_cfgs.items()]
        ).max()

        self.time_window_handler = tw
        if is_root():
            logger.info(self.time_window_handler)
        self.index_range = tw.get_index_range()

        # check samples per mini epoch
        self.samples_per_mini_epoch = mode_cfg.samples_per_mini_epoch
        self.check_samples(self._get_fsm())
        self.streams_datasets = self._init_stream_datasets(cf)
        self.streams = cf.streams
        if cf.get("target_coords_table", False):
            self._add_target_coords_tables()

        # RNG seed setup, see _reset_rng()
        self.data_loader_rng_seed = cf.data_loading.rng_seed
        self._num_rng_resets = 0

        self.rng = None

    def check_samples(self, fsm: int):
        """Check if samples_per_mini_epoch is suitable
        Repeated both to initialise the MultiStreamDataSampler and for each mini epoch"""

        max_index = self.index_range.end - (
            (  # max time units needed to make a forecast
                self.time_step * (fsm + self.output_offset)  # translation due to forecasting
                + self.len_timedelta  # length of forecasting window
            )
            // self.step_timedelta  # as number of indexs
        )

        available_samples = max_index * self.batch_size  # as number of samples

        assert available_samples > 0, (
            "There is an insufficient date range to \
accomodate any number of samples or forecast steps"
        )

        # choose correct num samples
        if not self.repeat_data and self.samples_per_mini_epoch:
            if self.samples_per_mini_epoch >= available_samples:
                logger.warning(
                    f"There are only {available_samples} available_samples, \
samples_per_mini_epoch reduced to {available_samples} to avoid repeating data. \
Set repeat_data_in_mini_epoch to True if this is undesired."
                )
                self.samples_per_mini_epoch = max(available_samples - 1, 1)
            else:
                logger.info("Sufficient available samples in the time range specified")
        else:
            logger.info("Samples will be repeated within the time range")

        # streamlined calculation of length
        epoch_len = self.samples_per_mini_epoch
        # adjust len to split loading across all workers and ensure it is multiple of batch_size;
        # also account for num_workers so per-worker slice is a multiple of batch_size,
        # preventing the range-loop in __iter__ from yielding extra batches via ceiling division
        effective_workers = max(1, self.num_workers)
        self.len = ((epoch_len // self.world_size) // (self.batch_size * effective_workers)) * (
            self.batch_size * effective_workers
        )

        n_duplicates = self.len * self.world_size - available_samples
        if not self.repeat_data:
            assert n_duplicates <= 0

    def _calc_baseperms(self, fsm: int) -> np.typing.NDArray:
        """This calculates the base permutation array and
        depends on fsm so must be repeated for __init__ and reset"""
        perms_len = int(self.index_range.end - self.index_range.start)
        perms_len -= (fsm + self.output_offset) * (self.time_step // self.step_timedelta)

        return np.arange(self.max_input_steps, perms_len)

    def _init_stream_datasets(self, cf) -> dict[StreamName, _Stream]:
        """Load dataset readers for all streams from config."""
        streams_datasets: dict[StreamName, _Stream] = {}
        for stream_name, stream_info in cf.streams.items():
            # list of sources for current stream
            streams_datasets[stream_name] = _Stream(stream_info, [])

            kwargs = {
                "tw_handler": self.time_window_handler,
                "stream_info": stream_info,
                "stage": self._stage,
            }
            dataset: type[AnyDataReader] | None = None
            match stream_info["type"]:
                case "obs":
                    dataset = DataReaderObs
                case "anemoi":
                    dataset = DataReaderAnemoi
                case type_name:
                    dataset = get_extra_reader(type_name)
                    if dataset is None:
                        msg = f"Unsupported stream type {stream_info['type']}"
                        f"for stream name '{stream_name}'."
                        raise ValueError(msg)

            for fname in stream_info["filenames"]:
                fname = pathlib.Path(fname)
                # dont check if file exists since zarr stores might be directories
                if fname.exists():
                    # check if fname is a valid path to allow for simple overwriting
                    filename = fname
                else:
                    filenames = [pathlib.Path(path) / fname for path in cf.data_paths]

                    if not any(filename.exists() for filename in filenames):  # see above
                        msg = (
                            f"Did not find input data for {stream_info['type']} "
                            f"stream '{stream_name}': {filenames}."
                        )
                        raise FileNotFoundError(msg)

                    # The same dataset can exist on different locations in the filesystem,
                    # so we need to choose here.
                    filename = filenames[0]

                ds_type = stream_info["type"]
                if is_root():
                    logger.info(
                        f"Opening dataset with type: {ds_type}"
                        + f" from stream config {stream_name}.",
                    )
                with io_timer(stream_name, f"reader construction ({ds_type})"):
                    ds = dataset(filename=filename, **kwargs)
                ds.skip_all_valid_filter_copy = cf.get("skip_all_valid_filter_copy", False)
                ds.obs_read_window_rows = cf.get("obs_read_window_rows", False)
                ds.obs_columns_take = cf.get("obs_columns_take", False)
                ds.normalize_geoinfos_in_place = cf.get("normalize_geoinfos_in_place", False)
                ds.reader_torch_ops = cf.get("reader_torch_ops", False)
                ds.obs_columns_take_threads = cf.get("obs_columns_take_threads", 0)
                ds.target_subsample_in_reader = cf.get("target_subsample_in_reader", False)
                ds.normalize_threads = cf.get("normalize_threads", 0)
                ds.nan_filter_by_column = cf.get("nan_filter_by_column", False)
                ds.nan_filter_any_first = cf.get("nan_filter_any_first", False)
                ds.target_subset_take_threads = cf.get("target_subset_take_threads", 0)

                streams_datasets[stream_info["name"]].readers += [ds]

            stream_info[str(self._stage) + "_source_channels"] = ds.source_channels
            stream_info[str(self._stage) + "_target_channels"] = ds.target_channels
            stream_info["target_channel_weights"] = (
                ds.target_channel_weights
                if ds.target_channel_weights is not None
                else [1.0 for _ in ds.target_channels]
            )

        return streams_datasets

    def _add_target_coords_tables(self) -> None:
        """The target local coordinates of the anemoi target grids, computed here once: the
        workers fork from this process and share them."""
        for stream_name, stream_ds in self.streams_datasets.items():
            # the grid of the first file with data in the stage (the others have none)
            reader = next((r for r in stream_ds.readers if r.length() > 0), None)
            if isinstance(reader, DataReaderAnemoi) and not is_stream_forcing(
                stream_ds.info, self._stage
            ):
                self.tokenizer.add_target_coords_table(
                    stream_name, reader._latlon, reader.get_geoinfo_size()
                )

    def _reset_rng(self) -> np.random.Generator:
        """
        Create the random number generator for the current iteration (i.e. mini_epoch).
        The generator has to be unique for DDP rank, loader worker, mini_epoch and stage.
        All of these enter the seed as separate entropy values, so that every combination
        yields an independent stream. The number of resets covers persistent loader workers,
        whose mini_epoch is not advanced.
        """
        worker_info = torch.utils.data.get_worker_info()
        worker_id = worker_info.id + 1 if worker_info is not None else 0
        entropy = [
            int(self.data_loader_rng_seed),
            int(self.rank),
            worker_id,
            self.mini_epoch,
            self._num_rng_resets,
            ("train", "val", "test").index(self._stage),
        ]
        # counter _reset_rng() calls (passes over the dataset) in this process; makes the seed
        # unique per pass for persistent loader workers, whose mini_epoch is not advanced
        self._num_rng_resets += 1
        return np.random.default_rng(np.random.SeedSequence(entropy))

    def reset(self) -> tuple[Sequence[int], Sequence[int]]:
        """
        Reset RNG, return shuffled perms adn forecast steps for this mini epoch.

        The permutation index size is proportional to self.samples_per_mini_epoch,
        wheras the forecast steps index length is proportional to len(self).

        Returns: permutation index, forecast steps index
        """
        self.rng = self._reset_rng()
        fsm = self._get_fsm()
        self.check_samples(fsm)
        perms = self._calc_baseperms(fsm)

        # rng changed, repeat if needed
        n_requested_idxs = self.samples_per_mini_epoch // self.batch_size
        if self.repeat_data and len(perms) < n_requested_idxs:
            perms = np.tile(perms, n_requested_idxs // len(perms))
            filler = self.rng.choice(
                perms,
                size=n_requested_idxs - len(perms),
                replace=False,
            )
            perms = np.concatenate([perms, filler])

        # shuffle
        if self.shuffle:
            perms = self.rng.permutation(perms)

        len_dt = len(self) // self.batch_size

        if self.forecast_policy is None:
            fs = np.zeros(len_dt, dtype=np.int64)

        elif self.forecast_policy in ("fixed", "sequential"):
            fs = fsm * np.ones(len_dt, dtype=np.int64)

        elif self.forecast_policy in ("random", "sequential_random"):
            fs = self.rng.integers(
                low=self.list_num_forecast_steps.min(),
                high=fsm + 1,
                size=len_dt,
                dtype=np.int64,
            )
        else:
            raise ValueError(f"Unknown forecast policy {self.forecast_policy}")

        # reset tokenizer RNG
        self.tokenizer.reset_rng(self.rng)
        return (perms, fs)

    def _get_fsm(self) -> int:
        """Obtain maximum number of forecast steps for current mini epoch."""
        # fixed number of forecast steps for this run
        if self.forecast_policy != "random":
            idx = min(self.mini_epoch, len(self.list_num_forecast_steps) - 1)
            fsm = self.list_num_forecast_steps[idx]
        else:
            fsm = self.list_num_forecast_steps.max()

        if fsm > 0:
            logger.info(f"forecast_steps : {fsm}")
        return fsm

    def advance(self):
        """
        Advance mini_epoch (this is applied to the template for the worker processes)
        """
        self.mini_epoch += 1

    def get_sources_size(self):
        return [
            0
            if ds.readers[0].get_source_num_channels() == 0
            else ds.readers[0].get_source_num_channels()
            + ds.readers[0].get_geoinfo_size()
            + ds.readers[0].get_coords_size()
            + self.tokenizer.get_size_time_embedding()
            for ds in self.streams_datasets.values()
        ]

    def get_sources_num_channels(self):
        return [ds.readers[0].get_source_num_channels() for ds in self.streams_datasets.values()]

    def get_targets_num_channels(self):
        return [ds.readers[0].get_target_num_channels() for ds in self.streams_datasets.values()]

    def get_targets_coords_size(self):
        # TODO: avoid hard coding magic values
        # +6 at the end for stream_id and time encoding
        return [
            (ds.readers[0].get_geoinfo_size() + (5 * (3 * 5)) + 3 * 8) + 6
            for ds in self.streams_datasets.values()
        ]

    def denormalize_source_channels(self, stream_name, data) -> torch.Tensor:
        # [0]: with multiple ds per stream we use the first one
        return self.streams_datasets[stream_name].readers[0].denormalize_source_channels(data)

    def denormalize_target_channels(self, stream_name, data) -> torch.Tensor:
        # [0]: with multiple ds per stream we use the first one
        return self.streams_datasets[stream_name].readers[0].denormalize_target_channels(data)

    def _build_stream_data_input(
        self,
        mode: str,
        stream_data: StreamData,
        base_idx: TIndex,
        stream_info: dict,
        num_steps_input: int,
        input_data: list,
        input_tokens: list,
        mask: torch.Tensor | None = None,
    ) -> tuple[StreamData, dict | None]:
        """
        Build model network input

        Args:
            stream_data :
            base_idx: Time index for this sample
            num_forecast_steps: Number of forecast steps
            view_meta: ViewMetadata describing spatial mask
            stream_info: Stream configuration dict
            stream_ds: List of dataset readers for this stream

        Returns:
            StreamData with source and targets masked according to view_meta
        """

        if "network_input" in mode:
            # Diagnostic streams (Identity embed, no source channels) can never be encoded as
            # network input. Tokenizing them anyway (e.g. for the teacher's target view, whose
            # cell mask is non-empty) leaves rows in the embedding engine's token buffer that
            # are never written, and shifts the per-cell token counts out of sync with the
            # embedded tokens.
            if is_stream_diagnostic(stream_info, self._stage):
                return stream_data

            # iterate overall input steps
            for step, idx in enumerate(range(base_idx, base_idx - num_steps_input, -1)):
                # TODO: check that we are not out of bounds when we go back in time

                time_win_source = self.time_window_handler.window(idx)

                # collect all targets for current stream
                # do we want this to be ascending or descending in time?
                rdata = input_data[-(step + 1)]
                token_data = input_tokens[-(step + 1)]

                if token_data[0] is None and token_data[1] is None:
                    continue

                # preprocess data for model input
                (source_cells, source_cells_lens) = self.tokenizer.get_source(
                    stream_info,
                    rdata,
                    token_data,
                    (time_win_source.start, time_win_source.end),
                    mask,
                )

                # collect data for stream
                stream_data.add_source(
                    self._stage, step, rdata, source_cells_lens, source_cells, rdata.is_spoof
                )

        return stream_data

    def _build_stream_data_output(
        self,
        mode: str,
        stream_data: StreamData,
        idx: TIndex,
        stream_info: dict,
        num_forecast_steps: int,
        output_data: list,
        output_tokens: list,
        target_mask,
    ) -> StreamData:
        """
        Generate stream data for output

        """

        # output_data is empty for forcing streams (_get_data_windows skips them);
        # nothing to add in that case.
        if not output_data:
            return stream_data

        # collect for all forecast steps
        num_output_steps = self._get_output_length(num_forecast_steps)
        for step, timestep_idx in enumerate(range(self.output_offset, num_output_steps)):
            step_forecast_dt = idx + (self.time_step * timestep_idx) // self.step_timedelta
            time_win_target = self.time_window_handler.window(step_forecast_dt)

            # collect all targets for current stream
            rdata = output_data[step]
            token_data = output_tokens[step]

            if token_data[0] is None and token_data[1] is None:
                continue

            if "target_coords" in mode:
                (dts, cc, tc, tc_l, idxs_inv) = self.tokenizer.get_target_coords(
                    stream_info,
                    rdata,
                    token_data,
                    (time_win_target.start, time_win_target.end),
                    target_mask,
                )
                stream_data.add_target_coords(
                    self._stage, timestep_idx, dts, cc, tc, tc_l, idxs_inv, rdata.is_spoof
                )

            if "target_values" in mode:
                (tt_cells, tt_t, tt_c, idxs_inv) = self.tokenizer.get_target_values(
                    stream_info,
                    rdata,
                    token_data,
                    (time_win_target.start, time_win_target.end),
                    target_mask,
                )

                stream_data.add_target_values(
                    self._stage, timestep_idx, tt_cells, tt_c, tt_t, idxs_inv, rdata.is_spoof
                )

        return stream_data

    def _build_stream_data(
        self,
        modes: str,
        base_idx: TIndex,
        num_forecast_steps: int,
        stream_info: dict,
        num_steps_input: int,
        input_data: list,
        output_data: list,
        input_tokens: list,
        output_tokens: list,
        output_mask,
        input_mask,
    ) -> StreamData:
        """
        Return one batch of data
        Build a StreamData object for a single view (teacher or student).

        Args:
            modes :
            stream_data :
            base_idx: Time index for this sample
            num_forecast_steps: Number of forecast steps
            stream_info: Stream configuration dict
            stream_ds: List of dataset readers for this stream

            output_mask : mask for output/prediction/target
            input_mask : mask for network input (can be source or target)

        Returns:
            StreamData with source and targets masked according to view_meta
        """

        num_output_steps = self._get_output_length(num_forecast_steps)
        stream_data = StreamData(
            base_idx,
            num_steps_input,
            num_output_steps,
            self.num_healpix_cells,
            source_dtype=self.source_dtype,
            target_coords_dtype=self.target_coords_dtypes.get(stream_info["name"]),
            source_cast_threads=self.source_cast_threads,
            target_nan_first_value=self.target_nan_first_value,
        )

        sname = stream_info["name"]
        with io_timer(sname, "build stream data input"):
            stream_data = self._build_stream_data_input(
                modes,
                stream_data,
                base_idx,
                stream_info,
                num_steps_input,
                input_data,
                input_tokens,
                input_mask,
            )

        with io_timer(sname, "build stream data output"):
            stream_data = self._build_stream_data_output(
                modes,
                stream_data,
                base_idx,
                stream_info,
                num_forecast_steps,
                output_data,
                output_tokens,
                output_mask,
            )

        return stream_data

    def _get_data_windows(
        self, base_idx, num_forecast_steps, num_steps_input_max, stream_ds, reads=None
    ):
        """
        Collect all data needed for current stream to potentially amortize costs by
        generating multiple samples

        """

        # source data: iterate overall input steps
        input_data = []
        if not is_stream_diagnostic(stream_ds[0].stream_info, self._stage):
            for idx in range(base_idx - num_steps_input_max + 1, base_idx + 1):
                # TODO: check that we are not out of bounds when we go back in time

                rdata = collect_datasources(
                    stream_ds,
                    idx,
                    "source",
                    self.rng,
                    reads=reads,
                    skip_single_reader_combine=self.skip_single_reader_combine,
                )

                if rdata.is_empty():
                    # work around for https://github.com/pytorch/pytorch/issues/158719
                    # create non-empty mean data instead of empty tensor
                    time_win = self.time_window_handler.window(idx)
                    rdata = spoof(
                        self.healpix_level,
                        time_win.start,
                        stream_ds[0].get_geoinfo_size(),
                        len(stream_ds[0].mean[stream_ds[0].source_idx]),
                        self.rng,
                    )
                    rdata.is_spoof = True

                input_data += [rdata]

        # target data: collect for all forecast steps
        # without targets only the points to predict at are needed, not the values there
        with_values = self.mode_cfg.get("with_targets", True)
        output_data = []
        if not is_stream_forcing(stream_ds[0].stream_info, self._stage):
            num_output_steps = self._get_output_length(num_forecast_steps)
            for timestep_idx in range(self.output_offset, num_output_steps):
                step_forecast_dt = base_idx + (self.time_step * timestep_idx) // self.step_timedelta

                rdata = collect_datasources(
                    stream_ds,
                    step_forecast_dt,
                    "target",
                    self.rng,
                    with_values,
                    reads,
                    skip_single_reader_combine=self.skip_single_reader_combine,
                )

                if rdata.is_empty():
                    # work around for https://github.com/pytorch/pytorch/issues/158719
                    # create non-empty mean data instead of empty tensor
                    time_win = self.time_window_handler.window(step_forecast_dt)
                    rdata = spoof(
                        self.healpix_level,
                        time_win.start,
                        stream_ds[0].get_geoinfo_size(),
                        len(stream_ds[0].mean[stream_ds[0].target_idx]),
                        self.rng,
                    )
                    rdata.is_spoof = True

                output_data += [rdata]

        return (input_data, output_data)

    def _data_window_idxs(self, base_idx, num_forecast_steps, num_steps_input_max, stream_ds):
        """The source and the target windows that _get_data_windows reads"""
        source_idxs, target_idxs = [], []
        if not is_stream_diagnostic(stream_ds[0].stream_info, self._stage):
            source_idxs = list(range(base_idx - num_steps_input_max + 1, base_idx + 1))
        if not is_stream_forcing(stream_ds[0].stream_info, self._stage):
            num_output_steps = self._get_output_length(num_forecast_steps)
            for timestep_idx in range(self.output_offset, num_output_steps):
                target_idxs += [base_idx + (self.time_step * timestep_idx) // self.step_timedelta]
        return source_idxs, target_idxs

    def _submit_reads(self, pool, base_idx, num_forecast_steps, num_steps_input_max, stream_ds):
        """The reads of _get_data_windows for stream_ds, submitted to pool in the same order, by
        (id(reader), type, idx). They draw no random numbers: get_source, get_target,
        get_target_points, and for target_subsample_in_reader the reading of get_target_subset
        (read_target_subset), whose draw stays in place. With stream_read_ahead_first_window only
        the first window, for less memory; the others are read in place."""
        source_idxs, target_idxs = self._data_window_idxs(
            base_idx, num_forecast_steps, num_steps_input_max, stream_ds
        )
        if self.stream_read_ahead_first_window:
            # a prefix of each reader's reads, so their order stays
            source_idxs, target_idxs = (
                (source_idxs[:1], []) if source_idxs else ([], target_idxs[:1])
            )
        with_values = self.mode_cfg.get("with_targets", True)
        reads = {}
        for type, idxs in (("source", source_idxs), ("target", target_idxs)):
            for idx in idxs:
                for ds in stream_ds:
                    args = (idx,)
                    if type == "source":
                        get_reader_data = ds.get_source
                    elif with_values and ds.target_subsample_in_reader:
                        get_reader_data = ds.read_target_subset
                        args = (idx, ds.stream_info.get("max_num_targets", -1))
                    else:
                        get_reader_data = ds.get_target if with_values else ds.get_target_points
                    # a window read twice is read ahead once, the second time in place
                    if (id(ds), type, idx) not in reads:
                        reads[(id(ds), type, idx)] = pool.submit(get_reader_data, *args)
        return reads

    def _streams_reads_ahead(self, base_idx, num_forecast_steps, num_steps_input_max):
        """For each stream, the reads of its windows done ahead (None: _get_data_windows reads
        them). With stream_read_ahead, the reads of the next stream go to a thread when a stream is
        yielded, so they run while it is read, tokenized and built; the random draws and their
        order stay as they are. Teacher windows (teacher_time_offset) are read in place."""
        streams = [stream.readers for stream in self.streams_datasets.values()]
        if not self.stream_read_ahead or self.teacher_time_offset > 0 or not streams:
            yield from [None] * len(streams)
            return
        args = (base_idx, num_forecast_steps, num_steps_input_max)
        with ThreadPoolExecutor(1) as pool:
            reads = None
            for readers in streams[1:]:
                ahead = self._submit_reads(pool, *args, readers)
                yield reads
                reads = ahead
            yield reads

    def _get_source_target_masks(self, training_mode):
        """
        Generate source and target masks for all streams.

        Returns the masks per stream, the number of source and target samples, and the index of
        the corresponding target sample for each source sample (source_to_target). The numbers of
        samples and source_to_target are identical for all streams.
        """
        masks = {}
        source_to_target = None
        for stream_name, stream_info in self.streams.items():
            # Build source and target sample masks
            masks[stream_name] = self.tokenizer.build_samples_for_stream(
                training_mode,
                self.num_healpix_cells,
                stream_info,
            )

            # identical for all streams
            num_target_samples = len(masks[stream_name][0])
            num_source_samples = len(masks[stream_name][1])
            if source_to_target is None:
                source_to_target = masks[stream_name][2]
            assert np.array_equal(source_to_target, masks[stream_name][2]), (
                "source to target mapping has to be identical for all streams"
            )

        return masks, num_source_samples, num_target_samples, source_to_target

    def _get_output_length(self, num_forecast_steps):
        # max(1, ...) : self.output_offset and num_forecast_steps are zero for pure masking
        return max(1, self.output_offset + num_forecast_steps)

    def _preprocess_model_batch(
        self, batch: ModelBatch, source_input_steps: int, target_input_steps: int
    ):
        """
        Perform necessary pre-processing of model batch
        """
        stream_names = list(self.streams_datasets.keys())
        batch.source_samples.tokens_lens = get_tokens_lens(
            stream_names, batch.source_samples, source_input_steps
        )
        batch.target_samples.tokens_lens = get_tokens_lens(
            stream_names, batch.target_samples, target_input_steps
        )

        return batch

    def _get_batch(self, idx: int, num_forecast_steps: int):
        """
        Assemble a batch using the sample corresponding to idx
        """

        mode = self.mode_cfg.get("training_mode")
        source_cfgs = self.mode_cfg.get("model_input")
        target_cfgs = self.mode_cfg.get("target_input", {})

        # get/coordinate masks; source_to_target: index of the corresponding target sample for
        # each source sample, identical for all streams
        masks_streams, num_source_samples, num_target_samples, source_to_target = (
            self._get_source_target_masks(mode)
        )

        source_select, target_select = [], []
        if "masking" in mode:
            source_select += ["network_input", "target_coords"]
            target_select += ["target_values"]
        if "student_teacher" in mode or "latent_loss" in mode:
            source_select += ["network_input"]
            target_select += ["network_input"]
        # inference without targets: the target coords (on the source side) suffice to predict
        # and write the output, so neither target values nor teacher inputs are prepared
        if not self.mode_cfg.get("with_targets", True):
            target_select = []
        # remove duplicates
        source_select, target_select = list(set(source_select)), list(set(target_select))
        if len(source_select) == 0:
            raise NotImplementedError(f"Unsupported training mode {mode}.")

        num_output_steps = self._get_output_length(num_forecast_steps)
        batch = ModelBatch(
            list(self.streams_datasets.keys()),
            num_source_samples,
            num_target_samples,
            self.output_offset,
            num_output_steps,
        )
        batch.set_source_target_matching(source_to_target)

        # stream-independent masking parameters per sample (e.g. noise level)
        target_params, source_params = self.masker.build_sample_params(masks_streams)
        batch.update_sample_meta_info(source_params, target_params)
        if self.diffusion_model_conditioning in ["date_time", "date", "time"]:
            # valid time of the first target step: start of its time window (stream independent)
            target_base_idx = idx + self.teacher_time_offset
            win_idx = target_base_idx + (self.time_step * self.output_offset) // self.step_timedelta
            timestamp = self.time_window_handler.window(win_idx).start
            for sample in batch.source_samples.samples + batch.target_samples.samples:
                sample.update_sample_meta_info({"timestamp": timestamp})

        # max number of input steps
        input_steps = np.array([sc.get("num_steps_input", 1) for _, sc in source_cfgs.items()])
        assert input_steps.min() == input_steps.max(), (
            "Number of input steps has to be constant across configs."
        )
        assert input_steps.min(), "Number of input steps has to be greater than zero."
        i_max = input_steps.max().item()

        # for all streams
        streams_reads = self._streams_reads_ahead(idx, num_forecast_steps, i_max)
        for (stream_name, stream_ds), reads in zip(
            self.streams_datasets.items(), streams_reads, strict=True
        ):
            stream_info = self.streams[stream_name]
            # source to target mapping is identical for all streams, see above
            (target_masks, source_masks, _) = masks_streams[stream_name]

            # input_data and output_data is conceptually consecutive but differs
            # in source and target channels; overlap in one window when self.output_offset=0
            with io_timer(stream_name, "get data windows (read + preprocess)"):
                (input_data, output_data) = self._get_data_windows(
                    idx, num_forecast_steps, i_max, stream_ds.readers, reads
                )

            # When teacher_time_offset > 0, load a separate set of data windows
            # shifted forward in time for the teacher (target) samples.
            if self.teacher_time_offset > 0:
                (input_data_target, output_data_target) = self._get_data_windows(
                    idx + self.teacher_time_offset, num_forecast_steps, i_max, stream_ds.readers
                )
            else:
                input_data_target = input_data
                output_data_target = output_data

            # tokenize windows
            # *_tokens = [ (cells_idx, cells_idx_lens), ... ] with length = #time_steps
            with io_timer(stream_name, "tokenize input windows"):
                input_tokens = self.tokenizer.get_tokens_windows(stream_info, input_data, True)
            with io_timer(stream_name, "tokenize output windows"):
                output_tokens = self.tokenizer.get_tokens_windows(stream_info, output_data, False)
            if self.teacher_time_offset > 0:
                with io_timer(stream_name, "tokenize teacher windows"):
                    input_tokens_target = self.tokenizer.get_tokens_windows(
                        stream_info, input_data_target, True
                    )
                    output_tokens_target = self.tokenizer.get_tokens_windows(
                        stream_info, output_data_target, False
                    )
            else:
                input_tokens_target = input_tokens
                output_tokens_target = output_tokens

            build_timer = io_timer(stream_name, "build source stream data")
            build_timer.__enter__()
            for sidx, source_mask in enumerate(source_masks.masks):
                # Map each source to its target
                tidx = source_to_target[sidx].item()

                # Apply self-flow noise to student data (handled by masker)
                input_data_src = self.masker.apply_noise_to_data(
                    input_data,
                    source_masks.metadata[sidx],
                    is_student=True,
                    add_geoinfo_noise="noise_time" in stream_info.get("geoinfo_channels", []),
                )

                sdata = self._build_stream_data(
                    source_select,
                    idx,
                    num_forecast_steps,
                    stream_info,
                    source_masks.metadata[sidx].params.get("num_steps_input", 1),
                    input_data_src,
                    output_data,
                    input_tokens,
                    output_tokens,
                    output_mask=target_masks.masks[tidx],
                    input_mask=source_mask,
                )

                batch.add_source_stream(sidx, stream_name, sdata, source_masks.metadata[sidx])
            build_timer.__exit__(None, None, None)

            # for t_idx, mask in enumerate(source_masks):
            input_data_target_orig = input_data_target
            build_timer = io_timer(stream_name, "build target stream data")
            build_timer.__enter__()
            for tidx, target_mask in enumerate(target_masks.masks):
                # depending on the mode, the the streamdata obj to have the target mask applied to
                # the inputs. Hence the target mask is also the source mask here.
                # Use time-offset data for teacher when teacher_time_offset > 0.
                target_idx = idx + self.teacher_time_offset

                # Apply self-flow noise to teacher data (handled by masker)
                input_data_target = self.masker.apply_noise_to_data(
                    input_data_target_orig,
                    target_masks.metadata[tidx],
                    is_student=False,
                    add_geoinfo_noise="noise_time" in stream_info.get("geoinfo_channels", []),
                )

                sdata = self._build_stream_data(
                    target_select,
                    target_idx,
                    num_forecast_steps,
                    stream_info,
                    target_masks.metadata[tidx].params.get("num_steps_input", 1),
                    input_data_target,
                    output_data_target,
                    input_tokens_target,
                    output_tokens_target,
                    output_mask=target_mask,
                    input_mask=target_mask,
                )

                target_metadata = target_masks.metadata[tidx]

                # also want to add the mask to the metadata
                target_metadata.mask = target_mask
                batch.add_target_stream(tidx, stream_name, sdata, target_metadata)
            build_timer.__exit__(None, None, None)

        source_in_steps = input_steps.max().item()
        target_in_steps = np.array([tc.get("num_steps_input", 1) for _, tc in target_cfgs.items()])
        target_in_steps = 1 if len(target_in_steps) == 0 else target_in_steps.max().item()
        batch = self._preprocess_model_batch(batch, source_in_steps, target_in_steps)

        return batch

    def __iter__(self) -> ModelBatch:
        """
        Return one batch of data

        Return :
            batch of data
        """
        set_loader_worker_threads(self.loader_worker_num_threads)
        iter_start, iter_end = self.worker_workset()
        logger.info(f"iter_start={iter_start}, iter_end={iter_end}, len={self.len}")

        # create new shuffeling
        perms, perms_num_forecast_steps = self.reset()

        # bidx is used to count the #batches that have been emitted
        # idx_raw is used to index into the dataset; the decoupling is needed
        # since there are empty batches
        idx_raw = iter_start
        for i, _bidx in enumerate(range(iter_start, iter_end, self.batch_size)):
            # num_forecast_steps needs to be constant per batch
            # (amortized through data parallel training)
            num_forecast_steps = perms_num_forecast_steps[i]

            # use while loop due to the scattered nature of the data in time and to
            # ensure batches are not empty
            while True:
                idx: TIndex = perms[idx_raw % perms.shape[0]]
                idx_raw += 1

                with io_timer("batch", "get batch"), gc_paused(self.get_batch_gc_pause):
                    batch = self._get_batch(idx, num_forecast_steps)

                # ensure the batch is valid, i.e. not completely empty and no NaN values
                # student teacher has no classical targets
                mode = self.mode_cfg.get("training_mode")
                with_targets = self.mode_cfg.get("with_targets", True)
                not_valid = batch.sources_empty() or batch.is_nan()
                if with_targets and "masking" in mode:
                    not_valid = not_valid or batch.targets_empty()

                # skip completely empty batch item or when all targets are empty -> no grad
                if not_valid:
                    logger.warning(f"Skipping empty batch with idx={idx}.")
                else:
                    break

            yield batch
            # the worker has queued the batch, which moved its tensors to shared memory; without
            # this, the generator keeps it alive while it builds the next one
            if self.release_yielded_batch:
                del batch

    def __len__(self):
        return self.len

    def worker_workset(self):
        local_start, local_end = self.rank * self.len, (self.rank + 1) * self.len

        worker_info = torch.utils.data.get_worker_info()

        if worker_info is None:
            # no loader workers: each DDP rank still takes its own disjoint slice
            iter_start = local_start
            iter_end = local_end

        else:
            # split workload
            per_worker = (local_end - local_start) // worker_info.num_workers
            iter_start = local_start + worker_info.id * per_worker
            iter_end = iter_start + per_worker
            if worker_info.id + 1 == worker_info.num_workers:
                iter_end = local_end
            logger.info(
                f"{self.rank}::{worker_info.id}"
                + f" : dataset [{local_start},{local_end}) : [{iter_start},{iter_end})"
            )

        return iter_start, iter_end
