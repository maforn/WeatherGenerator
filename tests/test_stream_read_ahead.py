# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""`stream_read_ahead`: the reads of the next stream (get_source, get_target, get_target_points)
run on a thread while a stream is read, tokenized and built. Streams with two files, a diagnostic
and a forcing stream and a file with target_subsample_in_reader go through _get_data_windows as in
_get_batch, with and without the option, for forecast offsets 0 and 1, 0 to 2 forecast steps, 1
and 2 input steps, with and without target values. The windows, every array and the random draws
must be the same, every reader called with the same windows in the same order, every read done
ahead used, the draws of target_subsample_in_reader on the main thread (their reading ahead) and
no thread left afterwards. Teacher windows and the option off keep the reads in place. The anemoi
reader's subset read ahead gives the same arrays and draws, also for a missing date. With
`stream_read_ahead_first_window` only the first window of a stream goes ahead.
"""

import threading
import weakref
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import test_target_subsample_in_reader as l3

from weathergen.datasets.data_reader_anemoi import DataReaderAnemoi
from weathergen.datasets.data_reader_base import ReaderData
from weathergen.datasets.multi_stream_data_sampler import (
    MultiStreamDataSampler,
    _Stream,
    collect_datasources,
)
from weathergen.train.utils import TRAIN

L3_STREAMS = l3.STREAMS

STEP = np.timedelta64(6, "h")
T0 = np.datetime64("2021-03-01T00:00", "ns")
CHANNELS = {"train_source_channels": ["a"], "train_target_channels": ["a"]}
INFOS = {
    "S": {"name": "S", **CHANNELS, "max_num_targets": 4, "shuffle_target": True},
    "D": {"name": "D", **CHANNELS, "diagnostic": True},
    "F": {"name": "F", **CHANNELS, "forcing": True, "shuffle_source": True},
    "L": {"name": "L", **CHANNELS, "max_num_targets": 5},
}


class _Reader:
    """Logs its calls (reader, call, window, on the main thread) and returns small windows"""

    skip_all_valid_filter_copy = nan_filter_by_column = nan_filter_any_first = False
    fail_at = started = None

    def __init__(self, name, info, log, subsample=False):
        self.name, self.stream_info, self.log = name, info, log
        self.target_subsample_in_reader = subsample

    def _read(self, call, idx, num_values=7):
        self.log.append(
            (self.name, call, idx, threading.current_thread() is threading.main_thread())
        )
        if self.started is not None:
            self.started.set()
        if (call, idx) == self.fail_at:
            raise OSError(f"{self.name} {call} {idx}")
        rng = np.random.default_rng(zlib.crc32(f"{self.name} {call} {idx}".encode()))
        coords = np.stack([rng.uniform(-90, 90, 7), rng.uniform(-180, 180, 7)], 1)
        values = rng.standard_normal((num_values, 3)).astype(np.float32)
        geoinfos = rng.standard_normal((7, 2)).astype(np.float32)
        return ReaderData(coords.astype(np.float32), geoinfos, values, np.full(7, T0 + idx * STEP))

    def get_source(self, idx):
        return self._read("source", idx)

    def get_target(self, idx):
        return self._read("target", idx)

    def get_target_points(self, idx):
        return self._read("points", idx, num_values=0)

    def read_target_subset(self, idx, num_subset):
        assert num_subset == self.stream_info.get("max_num_targets", -1)
        return self._read("subset", idx)

    def get_target_subset(self, idx, rng, shuffle, num_subset, read=None):
        rdata = self.read_target_subset(idx, num_subset) if read is None else read.result()
        self.log.append(
            (self.name, "draw", idx, threading.current_thread() is threading.main_thread())
        )
        return rdata.shuffle(rng, shuffle, num_subset)

    def normalize_source_channels(self, data):
        return data

    def normalize_target_channels(self, data):
        return data

    def normalize_geoinfos(self, geoinfos):
        return geoinfos


def _sampler(
    log,
    read_ahead,
    output_offset=1,
    with_targets=True,
    teacher_time_offset=0,
    time_step=STEP,
    first_window=False,
):
    files = {"S": [{}, {}], "D": [{}], "F": [{}], "L": [{"subsample": True}, {}]}
    sampler = MultiStreamDataSampler.__new__(MultiStreamDataSampler)
    sampler.streams_datasets = {
        name: _Stream(
            INFOS[name],
            [_Reader(f"{name}{i}", INFOS[name], log, **f) for i, f in enumerate(fs)],
        )
        for name, fs in files.items()
    }
    sampler.stream_read_ahead, sampler.teacher_time_offset = read_ahead, teacher_time_offset
    sampler.stream_read_ahead_first_window = first_window
    sampler._stage, sampler.output_offset, sampler.time_step, sampler.step_timedelta = (
        TRAIN,
        output_offset,
        time_step,
        STEP,
    )
    sampler.mode_cfg = {"with_targets": with_targets}
    sampler.rng = np.random.default_rng(0)
    return sampler


def _windows(sampler, num_forecast_steps, i_max, base_idx=10):
    """the loop of _get_batch over the streams, up to the data windows"""
    windows, reads_ahead = [], []
    streams_reads = sampler._streams_reads_ahead(base_idx, num_forecast_steps, i_max)
    for (_, stream), reads in zip(sampler.streams_datasets.items(), streams_reads, strict=True):
        windows += [
            sampler._get_data_windows(base_idx, num_forecast_steps, i_max, stream.readers, reads)
        ]
        reads_ahead += [reads]
    return windows, reads_ahead


def _arrays(windows):
    return [
        [getattr(w, f) for w in ws for f in ("coords", "geoinfos", "data", "datetimes")]
        for pair in windows
        for ws in pair
    ]


def _calls(log):
    """the reads and the draws of each reader, in order"""
    keys = {(name, call == "draw") for name, call, *_ in log}
    return {k: [(c, i) for n, c, i, _ in log if (n, c == "draw") == k] for k in keys}


@pytest.mark.parametrize("with_targets", [True, False], ids=["values", "points"])
@pytest.mark.parametrize("i_max", [1, 2])
@pytest.mark.parametrize("num_forecast_steps", [0, 1, 2])
@pytest.mark.parametrize("output_offset", [0, 1])
@pytest.mark.parametrize("time_step", [STEP, STEP // 2], ids=["6h", "3h_repeats_windows"])
@pytest.mark.parametrize("first_window", [False, True], ids=["all_windows", "first_window"])
def test_same_windows_and_draws(
    first_window, time_step, output_offset, num_forecast_steps, i_max, with_targets
):
    runs = {}
    for read_ahead in (False, True):
        log, threads = [], threading.active_count()
        sampler = _sampler(
            log,
            read_ahead,
            output_offset,
            with_targets,
            time_step=time_step,
            first_window=first_window,
        )
        windows, reads_ahead = _windows(sampler, num_forecast_steps, i_max)
        assert threading.active_count() == threads
        runs[read_ahead] = windows, log, sampler.rng.bit_generator.state, reads_ahead
    (windows, log, state, reads_off), (windows_on, log_on, state_on, reads_on) = runs.values()
    for a, b in zip(_arrays(windows), _arrays(windows_on), strict=True):
        assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    assert _calls(log_on) == _calls(log)
    assert state_on == state
    assert reads_off == [None] * 4
    # the first stream is read in place, every read done ahead is used
    assert reads_on[0] is None and all(r == {} for r in reads_on[1:])
    assert all(main for *_, main in log)
    # a window read twice is read ahead once, the second time in place; with first_window only
    # the first window of a stream goes ahead
    firsts = {}
    for name, stream in sampler.streams_datasets.items():
        source_idxs, target_idxs = sampler._data_window_idxs(
            10, num_forecast_steps, i_max, stream.readers
        )
        windows = [("source", i) for i in source_idxs] + [("target", i) for i in target_idxs]
        firsts[name] = windows[:1]
    seen = set()
    for name, call, idx, main in log_on:
        type = "source" if call == "source" else "target"
        in_place = first_window and [(type, idx)] != firsts[name[0]]
        assert main == (
            name.startswith("S") or call == "draw" or (name, call, idx) in seen or in_place
        )
        seen.add((name, call, idx))


@pytest.mark.parametrize("first_window", [False, True], ids=["all_windows", "first_window"])
def test_reads_of_the_next_stream_run_ahead(first_window):
    sampler = _sampler([], True, first_window=first_window)
    sampler.streams_datasets["D"].readers[0].started = started = threading.Event()
    streams_reads = sampler._streams_reads_ahead(10, 2, 2)
    assert next(streams_reads) is None
    # the reads of D (diagnostic: targets only) start before S is read
    assert started.wait(10)
    sampler._get_data_windows(10, 2, 2, sampler.streams_datasets["S"].readers, None)
    reads_d = next(streams_reads)
    assert sorted(k[1:] for k in reads_d) == [("target", 11), ("target", 12)][: 2 - first_window]
    streams_reads.close()


@pytest.mark.parametrize("case", ["off", "teacher_time_offset"])
def test_other_cases_read_in_place(case):
    log = []
    sampler = _sampler(log, case != "off", teacher_time_offset=int(case != "off"))
    _, reads_ahead = _windows(sampler, 2, 2)
    assert reads_ahead == [None] * 4 and all(main for *_, main in log)


def test_a_failing_read_ahead_fails_the_batch():
    sampler = _sampler([], True)
    sampler.streams_datasets["D"].readers[0].fail_at = ("target", 11)
    with pytest.raises(OSError, match="D0 target 11"):
        _windows(sampler, 2, 2)


class _LoggedDataset:
    """the anemoi reader's dataset, logging whether each read runs on the main thread"""

    def __init__(self, ds, log):
        self.ds, self.log, self.dates = ds, log, ds.dates

    def __getitem__(self, s):
        self.log.append(threading.current_thread() is threading.main_thread())
        return self.ds[s]


@pytest.mark.parametrize("missing", [False, True], ids=["read", "missing_date"])
@pytest.mark.parametrize("stream", list(L3_STREAMS))
@pytest.mark.parametrize("cls", [DataReaderAnemoi, l3._OwnGet, l3._OwnGetTarget])
def test_anemoi_subset_read_ahead(stream, missing, cls):
    out = {}
    for ahead in (False, True):
        log, reads = [], None
        reader = l3._reader(l3._cube(), L3_STREAMS[stream], cls, missing, flag=True)
        reader.ds = _LoggedDataset(reader.ds, log)
        rng = np.random.default_rng(42)
        with ThreadPoolExecutor(1) as pool:
            if ahead:
                num_subset = L3_STREAMS[stream].get("max_num_targets", -1)
                reads = {
                    (id(reader), "target", 0): pool.submit(reader.read_target_subset, 0, num_subset)
                }
            rdata = collect_datasources([reader], 0, "target", rng, reads=reads)
        assert log == [not ahead] and reads in (None, {})
        out[ahead] = rdata, rng.bit_generator.state
    (off, state_off), (on, state_on) = out.values()
    for name in ("coords", "geoinfos", "data", "datetimes"):
        l3._same(getattr(off, name), getattr(on, name))
    assert state_on == state_off


class _WeakWindow(DataReaderAnemoi):
    """remembers its window weakly, and whether it is still alive at the normalization"""

    def _read_window(self, didx_start, didx_end):
        window = super()._read_window(didx_start, didx_end)
        self.window = weakref.ref(window)
        return window

    def normalize_target_channels(self, data):
        self.window_alive = self.window() is not None
        return super().normalize_target_channels(data)


@pytest.mark.parametrize("ahead", [False, True], ids=["in_place", "ahead"])
def test_the_window_is_freed_before_the_normalization(ahead):
    reader = l3._reader(l3._cube(), L3_STREAMS["subset"], _WeakWindow, flag=True)
    reads = None
    with ThreadPoolExecutor(1) as pool:
        if ahead:
            key = (id(reader), "target", 0)
            reads = {key: pool.submit(reader.read_target_subset, 0, 4_000)}
            # the pool has let go of the read
            reads[key].result(), pool.submit(int).result()
        collect_datasources([reader], 0, "target", np.random.default_rng(42), reads=reads)
    assert reader.window_alive is False
