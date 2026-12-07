"""`normalize_geoinfos_in_place`: DataReaderBase.normalize_geoinfos (of an obs reader here) gives
the same values with all channels at once as with the loop over channels: float32 statistics (as
the obs readers), a channel with zero stdev, NaNs, row- and column-major geoinfos, no geoinfo
channels, and float64 statistics (which keep the loop). A reader without geoinfo channels and
without their statistics (as DataReaderFesom) returns its geoinfos unchanged, flag off and on."""

import numpy as np
import pytest

from weathergen.datasets.data_reader_obs import DataReaderObs


def _reader(stats_dtype, num_channels, in_place):
    reader = object.__new__(DataReaderObs)
    rng = np.random.default_rng(0)
    reader.geoinfo_idx = list(range(num_channels))
    reader.mean_geoinfo = rng.standard_normal(num_channels).astype(stats_dtype)
    reader.stdev_geoinfo = rng.uniform(0.5, 2.0, num_channels).astype(stats_dtype)
    if num_channels > 1:
        reader.stdev_geoinfo[1] = 0.0
    reader.normalize_geoinfos_in_place = in_place
    return reader


def _geoinfos(num_channels, order):
    geoinfos = np.random.default_rng(1).standard_normal((1000, num_channels)).astype(np.float32)
    geoinfos[np.random.default_rng(2).uniform(size=geoinfos.shape) < 0.1] = np.nan
    return np.asarray(geoinfos, order=order)


@pytest.mark.parametrize("stats_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("num_channels", [6, 1, 0])
@pytest.mark.parametrize("order", ["C", "F"])
def test_same_values(stats_dtype, num_channels, order):
    off, on = (
        _reader(stats_dtype, num_channels, in_place).normalize_geoinfos(
            _geoinfos(num_channels, order)
        )
        for in_place in (False, True)
    )
    assert off.dtype == on.dtype and off.shape == on.shape
    assert np.array_equal(off, on, equal_nan=True)


@pytest.mark.parametrize("in_place", [False, True])
def test_no_geoinfo_channels_without_statistics(in_place):
    reader = object.__new__(DataReaderObs)
    reader.geoinfo_idx = []
    reader.normalize_geoinfos_in_place = in_place
    geoinfos = np.zeros((10, 0), dtype=np.float32)
    geoinfos.flags.writeable = False
    assert reader.normalize_geoinfos(geoinfos) is geoinfos
