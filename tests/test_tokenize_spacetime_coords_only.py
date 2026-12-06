"""`tokenize_spacetime_coords_only`: tokenize_spacetime gives the same token indices and lengths
when each time step keeps only its coordinates, with one time step (no mask) and with several
interleaved ones, with and without padded tokens, and with no points.
"""

import numpy as np
import pytest
import torch

from weathergen.common.io import IOReaderData
from weathergen.datasets.tokenizer_utils import tokenize_spacetime


def _rdata(num_points, num_steps):
    rng = np.random.default_rng(num_steps)
    coords = np.stack([rng.uniform(-90, 90, num_points), rng.uniform(-180, 180, num_points)], 1)
    steps = rng.integers(0, num_steps, num_points)
    datetimes = np.datetime64("2021-03-01T00:00", "ns") + steps * np.timedelta64(6, "h")
    return IOReaderData(
        torch.tensor(coords, dtype=torch.float32),
        torch.tensor(rng.standard_normal((num_points, 3)), dtype=torch.float32),
        torch.tensor(rng.standard_normal((num_points, 5)), dtype=torch.float32),
        datetimes,
    )


@pytest.mark.parametrize("pad_tokens", [True, False])
@pytest.mark.parametrize("num_points, num_steps", [(5000, 1), (5000, 3), (0, 1)])
def test_same_tokens(num_points, num_steps, pad_tokens):
    rdata = _rdata(num_points, num_steps)
    idxs_off, lens_off = tokenize_spacetime(rdata, 8, 3, pad_tokens)
    idxs_on, lens_on = tokenize_spacetime(rdata, 8, 3, pad_tokens, coords_only=True)
    # booleans, so that a failure does not make pytest diff the long lists
    same_lens = lens_on == lens_off
    same_idxs = all(
        len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b, strict=True))
        for a, b in zip(idxs_off, idxs_on, strict=True)
    )
    assert same_lens and same_idxs
