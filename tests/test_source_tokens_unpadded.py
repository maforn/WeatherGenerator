# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""`source_tokens_unpadded`: the workers send the source tokens without their padding rows
(PackedTokens) and the stream embedding pads them.

Synthetic windows shaped like the streams are tokenized as in the sampler and built by
TokenizerMasking.get_source and StreamData.add_source with the key off and on, with the
tokenizer options of config/optimizations.yml off and on (as there: source_direct_build,
source_nan_to_num, source_build_threads, the hpy_* options, tokenize_spacetime_coords_only, ...)
and with and without the bf16 source tokens (source_tokens_in_mixed_precision with
source_cast_threads). The padded tensor must have the bits, dtype and shape of the tensor built
with the key off: one window, the parts of several samples and input steps put together as the
embedding engine does (moved to the device and cast there), the chunks of tensor_split, tokens
whose padding rows differ in their local coordinates. The embedding engine and the stream
embeddings (transformer in both orientations and with each chunk option, linear) give the same
output and gradients for both inputs, on the CPU with flash attention replaced by PyTorch's.
"""

import inspect
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from omegaconf import OmegaConf

from weathergen.common.io import IOReaderData
from weathergen.datasets import multi_stream_data_sampler, tokenizer_utils
from weathergen.datasets.packed_tokens import PackedTokens, bits, padded
from weathergen.datasets.stream_data import StreamData
from weathergen.datasets.tokenizer_masking import TokenizerMasking
from weathergen.train.utils import TRAIN

HL = 3
NUM_CELLS = 12 * 4**HL
T0 = np.datetime64("2021-03-01T06:00", "ns")
HOUR = np.timedelta64(1, "h")
TIME_WIN = (T0, T0 + 6 * HOUR)
OPTIMIZATIONS = yaml.safe_load(
    (Path(__file__).parents[1] / "config" / "optimizations.yml").read_text()
)
# the tokenizer options of config/optimizations.yml (source_direct_build among them)
TOKENIZER_KEYS = [
    k for k in inspect.signature(TokenizerMasking).parameters if k in OPTIMIZATIONS
] + ["source_tokens_unpadded"]
STACK = {k: OPTIMIZATIONS[k] for k in TOKENIZER_KEYS if k != "source_tokens_unpadded"}
assert STACK["source_direct_build"] is True
# NaN with payloads, inf, -inf, -0.0, float32 denormals, bfloat16 rounding ties, largest float32
SPECIAL = np.array(
    [0x7FC00000, 0xFFC00001, 0x7F800000, 0xFF800000, 0x80000000, 0x00000001, 0x807FFFFF]
    + [0x3F808000, 0x3F818000, 0x7F7FFFFF],
    dtype=np.uint32,
).view(np.float32)


@pytest.fixture(autouse=True)
def one_torch_thread():
    """as in the workers: the threaded build and cast run only with one torch thread"""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def _same(a, b):
    """Same type, dtype, shape and bits (NaN payloads and signed zeros included)."""
    assert type(a) is type(b) and a.dtype == b.dtype and a.shape == b.shape
    # compared outside the assert: pytest would otherwise diff the tensors
    equal = a.numel() == 0 or torch.equal(bits(a.contiguous()), bits(b.contiguous()))
    assert equal, "bits differ"


def _channels(rng, num, num_ch, dtype=np.float32):
    data = (rng.standard_normal((num, num_ch)) * 2).astype(dtype)
    data[rng.uniform(size=data.shape) < 0.05] = np.nan
    special = rng.uniform(size=data.shape) < 0.02
    data[special] = rng.choice(SPECIAL, special.sum())
    return data


def _geo(rng, num_pixels=4000, hours=6, num_ch=8, num_geo=6):
    """Dense, the same pixels every hour, one time per hour."""
    lat, lon = rng.uniform(-60, 60, num_pixels), rng.uniform(-135, -15, num_pixels)
    coords, times = [], []
    for h in range(hours):
        keep = rng.uniform(size=num_pixels) < 0.95
        coords.append(np.stack([lat[keep], lon[keep]], 1))
        times.append(np.full(keep.sum(), T0 + h * HOUR))
    coords = np.concatenate(coords).astype(np.float32)
    num = len(coords)
    geoinfos = rng.standard_normal((num, num_geo)).astype(np.float32)
    return IOReaderData(coords, geoinfos, _channels(rng, num, num_ch), np.concatenate(times))


def _iasi(rng, num=1500, num_ch=40, num_geo=4, data_dtype=np.float32):
    """Sparse (padding-heavy tokens), many channels, a time per point, some NaN coordinates."""
    coords = np.stack([rng.uniform(-80, 80, num), rng.uniform(-180, 180, num)], 1)
    seconds = np.sort(rng.integers(0, 6 * 3600 * 10**9, num)).astype("timedelta64[ns]")
    geoinfos = rng.standard_normal((num, num_geo)).astype(np.float32)
    data = _channels(rng, num, num_ch, data_dtype)
    return IOReaderData(coords.astype(np.float32), geoinfos, data, T0 + seconds)


def _era5_in(rng, num_grid=3000, steps=2, num_ch=10, num_geo=3):
    """Gridded, the same grid at every step (tokenize_spacetime), fewer points than cells."""
    z = rng.uniform(-1, 1, num_grid)
    grid = np.stack([np.rad2deg(np.arcsin(z)), rng.uniform(-180, 180, num_grid)], 1)
    coords = np.tile(grid, (steps, 1)).astype(np.float32)
    times = np.repeat(T0 + 3 * HOUR * np.arange(steps), num_grid)
    geoinfos = rng.standard_normal((len(coords), num_geo)).astype(np.float64)
    return IOReaderData(coords, geoinfos, _channels(rng, len(coords), num_ch), times)


def _single_point(rng):
    return IOReaderData(
        np.array([[12.5, -40.0]], dtype=np.float32),
        np.array([[0.5, -0.25]], dtype=np.float32),
        np.array([[np.nan, 1.5, -0.0]], dtype=np.float32),
        np.array([T0 + HOUR]),
    )


def _strided(rng):
    """Arrays that are views of one block of rows."""
    rdata = _geo(rng, num_pixels=1500)
    block = np.concatenate([rdata.coords, rdata.geoinfos, rdata.data], 1)
    return IOReaderData(block[:, :2], block[:, 2:8], block[:, 8:], rdata.datetimes)


WINDOWS = {
    # name: (window, token_size, tokenize_spacetime)
    "geo": (_geo, 64, False),
    "geo_small_tokens": (_geo, 16, False),
    "iasi_padding_heavy": (_iasi, 32, False),
    "iasi_float64_data": (lambda rng: _iasi(rng, data_dtype=np.float64), 32, False),
    "era5_in_spacetime": (_era5_in, 8, True),
    "era5_one_step": (lambda rng: _era5_in(rng, steps=1), 8, True),
    "single_point": (_single_point, 4, False),
    "strided_views": (_strided, 48, False),
}


def _stream_info(window, diagnostic=False):
    _, token_size, spacetime = WINDOWS[window]
    return {
        "name": window,
        "token_size": token_size,
        "stream_id": 5,
        "tokenize_spacetime": spacetime,
        "train_source_channels": [] if diagnostic else ["ch"],
    }


def _cell_masks(populated):
    rng = np.random.default_rng(3)
    masks = {
        "all": np.ones(NUM_CELLS, dtype=bool),
        "random": rng.uniform(size=NUM_CELLS) < 0.4,
        "none": np.zeros(NUM_CELLS, dtype=bool),
        "only_empty_cells": ~populated,
        "torch_float": torch.from_numpy((rng.uniform(size=NUM_CELLS) < 0.5).astype(np.float32)),
    }
    first = np.zeros(NUM_CELLS, dtype=bool)
    first[np.argmax(populated)] = True  # the first row of the tokens is a real point
    masks["first_populated_cell"] = first
    return masks


def _tokenizer(unpadded, stack):
    masker = types.SimpleNamespace(stage=TRAIN, reset_rng=lambda rng: None)
    options = STACK if stack else {"source_direct_build": True}
    return TokenizerMasking(HL, masker, source_tokens_unpadded=unpadded, **options)


def _source(unpadded, window, cell_mask, stack, source_dtype, diagnostic=False, seed=0):
    """The source tokens and tokens per cell of one window, as the sampler builds them"""
    stream_info = _stream_info(window, diagnostic)
    rdata = WINDOWS[window][0](np.random.default_rng(seed))
    tokenizer = _tokenizer(unpadded, stack)
    (token_data,) = tokenizer.get_tokens_windows(stream_info, [rdata], True)
    cells, lens = tokenizer.get_source(stream_info, rdata, token_data, TIME_WIN, cell_mask)
    cast_threads = OPTIMIZATIONS["source_cast_threads"] if stack else 0
    stream_data = StreamData(
        0, 1, 1, NUM_CELLS, source_dtype=source_dtype, source_cast_threads=cast_threads
    )
    stream_data.add_source(TRAIN, 0, None, lens, cells, False)
    return stream_data.source_tokens_cells[0], stream_data.source_tokens_lens[0]


def _populated(window):
    stream_info = _stream_info(window)
    rdata = WINDOWS[window][0](np.random.default_rng(0))
    (token_data,) = _tokenizer(False, False).get_tokens_windows(stream_info, [rdata], True)
    return np.array([len(lens) > 0 for lens in token_data[1]])


def _engine_input(parts, device="cpu", dtype=torch.bfloat16):
    """the stream's tensor in EmbeddingEngine.forward, key off and on"""
    if any(isinstance(p, PackedTokens) for p in parts):
        return PackedTokens.cat(parts, device, dtype)
    return torch.cat([p.to(device, non_blocking=True) for p in parts]).to(dtype)


SOURCE_DTYPES = {"float32": None, "bf16": torch.bfloat16}


@pytest.mark.parametrize("source_dtype", list(SOURCE_DTYPES))
@pytest.mark.parametrize("stack", [False, True], ids=["direct_build", "optimizations_yml"])
@pytest.mark.parametrize("window", list(WINDOWS))
def test_padded_tokens_are_bit_identical(window, stack, source_dtype):
    source_dtype = SOURCE_DTYPES[source_dtype]
    for name, cell_mask in _cell_masks(_populated(window)).items():
        off_tokens, off_lens = _source(False, window, cell_mask, stack, source_dtype)
        on_tokens, on_lens = _source(True, window, cell_mask, stack, source_dtype)
        assert isinstance(on_tokens, PackedTokens), name
        _same(off_lens, on_lens)
        _same(off_tokens, on_tokens.unpad())
        assert on_tokens.shape == off_tokens.shape and on_tokens.dtype == off_tokens.dtype
        assert on_tokens.numel() == off_tokens.numel()
        # what the engine gives the embedding
        _same(_engine_input([off_tokens]), _engine_input([on_tokens]).unpad())


@pytest.mark.parametrize("window", ["iasi_padding_heavy", "era5_in_spacetime", "single_point"])
def test_fallback_without_kept_tokens(window):
    """A diagnostic stream with no kept cell: the token list of tokenize_apply_mask_source, as
    with the key off"""
    for name in ("none", "only_empty_cells"):
        cell_mask = _cell_masks(_populated(window))[name]
        off = _source(False, window, cell_mask, True, torch.bfloat16, diagnostic=True)
        on = _source(True, window, cell_mask, True, torch.bfloat16, diagnostic=True)
        for a, b in zip(off, on, strict=True):
            _same(a, b)


def _parts(unpadded, stack, source_dtype, window_names=("iasi_padding_heavy", "iasi_float64_data")):
    """the source tokens of one stream for 2 input steps and 3 samples (different masks and
    windows of the same stream: float32 and float64 data), in the engine's order (step, then
    sample)"""
    parts = []
    for step in range(2):
        for sample, mask_name in enumerate(("random", "all", "first_populated_cell")):
            window = window_names[(step + sample) % len(window_names)]
            cell_mask = _cell_masks(_populated(window))[mask_name]
            tokens, _ = _source(
                unpadded, window, cell_mask, stack, source_dtype, seed=10 * step + sample
            )
            parts.append(tokens)
    return parts


@pytest.mark.parametrize("source_dtype", list(SOURCE_DTYPES))
def test_several_samples_and_steps(source_dtype):
    """the parts of a stream put together: different padding rows (stream ids, here the same),
    different numbers of rows per token; also with one part as a padded tensor"""
    source_dtype = SOURCE_DTYPES[source_dtype]
    off = _parts(False, True, source_dtype)
    on = _parts(True, True, source_dtype)
    expected = _engine_input(off)
    _same(expected, _engine_input(on).unpad())
    mixed = [on[0], off[1], *on[2:]]
    _same(expected, _engine_input(mixed).unpad())
    # each part keeps its own padding row: here another stream id in one part
    on[1].pad_row[0] = 7.0
    changed = [on[0].unpad(), on[1].unpad(), *off[2:]]
    _same(_engine_input(changed), _engine_input(on).unpad())


@pytest.mark.parametrize("sections", [1, 2, 3, 4, 7, 1000])
def test_tensor_split(sections):
    """the chunks of the embedding: tensor_split of PackedTokens gives the pieces of the padded
    tensor"""
    on = _engine_input(_parts(True, True, torch.bfloat16))
    off = on.unpad()
    pieces = on.tensor_split(sections)
    expected = off.tensor_split(sections)
    assert len(pieces) == len(expected)
    for piece, exp in zip(pieces, expected, strict=True):
        assert piece.shape == exp.shape
        if exp.shape[0] > 0:
            _same(exp, piece.unpad())


def test_tokens_with_different_padding_coordinates(monkeypatch):
    """the local coordinates of a token's padding rows can differ in their last bits (the
    scalar tail of a kernel): such tokens are sent whole, the padded tensor stays the same"""
    original = tokenizer_utils.get_source_coords_local

    def tail_rounding(coords, hpy_verts_rots, masked_points_per_cell, rows=None):
        out = original(coords, hpy_verts_rots, masked_points_per_cell, rows)
        # one more ulp on every 5th row (padding rows included)
        out[::5] = torch.nextafter(out[::5], torch.full_like(out[::5], float("inf")))
        return out

    cell_mask = np.ones(NUM_CELLS, dtype=bool)
    windows = ("iasi_padding_heavy", "era5_in_spacetime", "geo")
    before = {w: _source(True, w, cell_mask, False, torch.bfloat16)[0].lens for w in windows}
    monkeypatch.setattr(tokenizer_utils, "get_source_coords_local", tail_rounding)
    for window in windows:
        token_size = WINDOWS[window][1]
        for stack in (False, True):
            off, _ = _source(False, window, cell_mask, stack, torch.bfloat16)
            on, _ = _source(True, window, cell_mask, stack, torch.bfloat16)
            _same(off, on.unpad())
            # more tokens sent whole than without the different coordinates
            assert (on.lens == token_size).sum() > (before[window] == token_size).sum()


def test_tokens_whose_real_points_do_not_come_first():
    """tokenize_apply_mask_source_direct on hand-made token indices with padding between real
    points: those tokens are sent whole, the padded tensor stays the same"""
    rng = np.random.default_rng(0)
    rdata = _iasi(rng, num=40)
    for field in ("coords", "geoinfos", "data"):
        setattr(rdata, field, torch.from_numpy(getattr(rdata, field)))
    token_size = 4
    # cell 0: [1, 0, 2, 0], [3, 4, 5, 6]; cell 2: [0, 7, 8, 0]; cell 5: [9, 0, 0, 0]
    idxs_cells = [[] for _ in range(NUM_CELLS)]
    idxs_cells[0] = [torch.tensor([1, 0, 2, 0]), torch.tensor([3, 4, 5, 6])]
    idxs_cells[2] = [torch.tensor([0, 7, 8, 0])]
    idxs_cells[5] = [torch.tensor([9, 0, 0, 0])]
    idxs_cells_lens = [[token_size] * len(cell) for cell in idxs_cells]
    verts_rots = _tokenizer(False, False).hpy_verts_rots_source[-1]
    mask_tokens = np.ones(4, dtype=bool)
    built = []
    for packed in (False, True):
        tokens, per_cell = tokenizer_utils.tokenize_apply_mask_source_direct(
            idxs_cells,
            idxs_cells_lens,
            mask_tokens,
            None,
            5,
            rdata,
            TIME_WIN,
            verts_rots,
            tokenizer_utils.encode_times_source,
            0.0,
            packed=packed,
        )
        built.append((tokens, per_cell))
    (off, off_per_cell), (on, on_per_cell) = built
    _same(off_per_cell, on_per_cell)
    _same(off, on.unpad())
    assert on.lens.tolist() == [4, 4, 4, 1]


def _make_engine(cf_overrides):
    from weathergen.model.engines import EmbeddingEngine

    streams = {
        "obs": {
            "token_size": WINDOWS["iasi_padding_heavy"][1],
            "embed": {"net": "transformer", "num_tokens": 1, "num_blocks": 2, "num_heads": 2},
        },
        "grid": {
            "token_size": WINDOWS["era5_in_spacetime"][1],
            "embed": {"net": "transformer", "num_tokens": 1, "num_blocks": 1, "num_heads": 2},
        },
        "lin": {"token_size": WINDOWS["geo_small_tokens"][1], "embed": {"net": "linear"}},
    }
    for si in streams.values():
        si["embed"]["dim_embed"] = 16
    cf = OmegaConf.create(
        {
            "mixed_precision_dtype": "bf16",
            "ae_local_dim_embed": 104,
            "embed_orientation": "channels",
            "embed_dropout_rate": 0.1,
            "embed_final_dropout_rate": 0.1,
            "embed_unembed_mode": "block",
            "norm_type": "LayerNorm",
            "ae_local_max_tokens_per_cell": 1024,
            "streams": streams,
        }
        | cf_overrides
    )
    torch.manual_seed(0)
    # channels: stream id, 5 times, 2 coordinates, geoinfos, data
    sources_size = [1 + 5 + 2 + 4 + 40, 1 + 5 + 2 + 3 + 10, 1 + 5 + 2 + 6 + 8]
    return EmbeddingEngine(cf, sources_size)


ENGINE_WINDOWS = {
    "obs": "iasi_padding_heavy",
    "grid": "era5_in_spacetime",
    "lin": "geo_small_tokens",
}


def _engine_batch(unpadded, source_dtype):
    """a batch of 2 samples and 2 input steps of the 3 streams of _make_engine"""
    num_steps, num_samples = 2, 2
    samples = [types.SimpleNamespace(streams_data={}) for _ in range(num_samples)]
    tokens_lens = torch.zeros((num_steps, num_samples, 3, NUM_CELLS), dtype=torch.int64)
    for k, (stream, window) in enumerate(ENGINE_WINDOWS.items()):
        for s, sample in enumerate(samples):
            cells = []
            for step in range(num_steps):
                mask = _cell_masks(_populated(window))[("random", "all")[(s + step) % 2]]
                tokens, lens = _source(unpadded, window, mask, True, source_dtype, seed=s + step)
                cells.append(tokens)
                tokens_lens[step, s, k] = lens
            sample.streams_data[stream] = types.SimpleNamespace(source_tokens_cells=cells)
    return types.SimpleNamespace(
        get_num_steps=lambda: num_steps,
        get_samples=lambda: samples,
        get_device=lambda: "cpu",
        tokens_lens=tokens_lens,
    )


def _sdpa(qs, ks, vs, softcap=0.0, dropout_p=0.0):
    # stand-in for flash_attn_func on the CPU, layout (batch, seq, heads, dim)
    out = torch.nn.functional.scaled_dot_product_attention(
        qs.transpose(1, 2), ks.transpose(1, 2), vs.transpose(1, 2)
    )
    return out.transpose(1, 2)


ENGINE_OPTIONS = {
    # embed options of config/optimizations.yml
    "optimizations_yml": {
        k: OPTIMIZATIONS[k]
        for k in (
            "embed_num_chunks",
            "embed_checkpoint_per_chunk",
            "embed_index_copy",
            "embed_readout_norm_in_checkpoint",
            "embed_readout_batched",
        )
    },
    "one_chunk": {},
    "chunks_without_checkpoint": {"embed_num_chunks": 3},
    "chunks_with_checkpoint": {"embed_num_chunks": 3, "embed_checkpoint_per_chunk": True},
}


@pytest.mark.parametrize("source_dtype", list(SOURCE_DTYPES))
@pytest.mark.parametrize("options", list(ENGINE_OPTIONS))
def test_embedding_engine_output_and_gradients(monkeypatch, options, source_dtype):
    """EmbeddingEngine.forward inside a checkpoint as in the encoder, CPU bf16 autocast, dropout
    on: the same output and gradients (bits) with the batch built with the key off and on"""
    pytest.importorskip("flash_attn")  # the model imports it
    from weathergen.model import attention

    monkeypatch.setattr(attention, "flash_attn_func", _sdpa)
    source_dtype = SOURCE_DTYPES[source_dtype]
    results = []
    for unpadded in (False, True):
        engine = _make_engine(ENGINE_OPTIONS[options])
        batch = _engine_batch(unpadded, source_dtype)
        if unpadded:
            assert isinstance(
                batch.get_samples()[0].streams_data["obs"].source_tokens_cells[0], PackedTokens
            )
        pe_embed = torch.randn(1024, 104, generator=torch.Generator().manual_seed(1))
        torch.manual_seed(2)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = torch.utils.checkpoint.checkpoint(engine, batch, pe_embed, use_reentrant=False)
        out.float().square().sum().backward()
        grads = {n: p.grad for n, p in engine.named_parameters() if p.grad is not None}
        results.append((out, grads))
    (out_off, grads_off), (out_on, grads_on) = results
    _same(out_off, out_on)
    assert grads_off.keys() == grads_on.keys() and len(grads_off) > 0
    for name, grad in grads_off.items():
        _same(grad, grads_on[name])


@pytest.mark.parametrize("unembed_mode", ["block", "full"])
def test_stream_embedding_columns_and_full(monkeypatch, unembed_mode):
    """the stream embedding alone, in 'columns' orientation and with the 'full' readout"""
    pytest.importorskip("flash_attn")
    from weathergen.model import attention
    from weathergen.model.embeddings import StreamEmbedTransformer

    monkeypatch.setattr(attention, "flash_attn_func", _sdpa)
    on = _engine_input(_parts(True, True, torch.bfloat16, ("iasi_padding_heavy",)))
    off = on.unpad()
    mode = "columns" if unembed_mode == "block" else "channels"
    for num_chunks, checkpoint_chunks in ((1, False), (3, True)):
        results = []
        for x_in in (off, on):
            torch.manual_seed(0)
            embed = StreamEmbedTransformer(
                mode,
                num_tokens=1,
                token_size=off.shape[1],
                num_channels=off.shape[2],
                dim_embed=16,
                dim_out=16,
                num_blocks=1,
                num_heads=2,
                dropout_rate=0.1,
                unembed_mode=unembed_mode,
                num_chunks=num_chunks,
                checkpoint_chunks=checkpoint_chunks,
            )
            with torch.autocast("cpu", dtype=torch.bfloat16):
                out = embed(x_in)
            out.float().square().sum().backward()
            results.append((out, {n: p.grad for n, p in embed.named_parameters()}))
        (out_off, grads_off), (out_on, grads_on) = results
        _same(out_off, out_on)
        for name, grad in grads_off.items():
            if grad is not None:
                _same(grad, grads_on[name])


def test_pytree_leaves():
    """torch.utils.checkpoint looks for the GPU tensors of its arguments with pytree to save and
    restore their random state (dropout in the recompute); it must see those of PackedTokens"""
    on = _engine_input(_parts(True, False, None))
    leaves = torch.utils._pytree.tree_leaves((on,))
    assert any(leaf is on.rows for leaf in leaves)
    assert any(leaf is on.pad_coords for leaf in leaves)
    again = torch.utils._pytree.tree_map(lambda t: t, on)
    assert isinstance(again, PackedTokens)
    _same(on.unpad(), again.unpad())


def test_payload_is_smaller():
    """nbytes (compute_source_bytes) counts what is sent: here less than the padded tokens"""
    cell_mask = np.ones(NUM_CELLS, dtype=bool)
    for window, ratio in (("iasi_padding_heavy", 0.1), ("era5_in_spacetime", 0.6)):
        off, _ = _source(False, window, cell_mask, True, torch.bfloat16)
        on, _ = _source(True, window, cell_mask, True, torch.bfloat16)
        assert on.nbytes < ratio * off.nbytes


def test_padded_passes_tensors_through():
    x = torch.zeros(2, 3, 4)
    assert padded(x) is x


def test_to_device_and_pin_memory():
    """StreamData.to_device: the PackedTokens of the source go to the device (in the source
    dtype), or stay on the CPU in pinned memory with source_on_cpu"""
    on, _ = _source(True, "iasi_padding_heavy", np.ones(NUM_CELLS, dtype=bool), True, None)
    off, _ = _source(False, "iasi_padding_heavy", np.ones(NUM_CELLS, dtype=bool), True, None)
    for source_on_cpu in (False, True):
        if source_on_cpu and not torch.cuda.is_available():
            continue  # pinned memory needs a GPU
        device = "cuda" if torch.cuda.is_available() else "cpu"
        streams = []
        for tokens in (off, on):
            stream_data = StreamData(0, 1, 1, NUM_CELLS)
            stream_data.add_source(TRAIN, 0, None, torch.zeros(NUM_CELLS), tokens, False)
            stream_data.to_device(device, source_dtype=torch.bfloat16, source_on_cpu=source_on_cpu)
            streams.append(stream_data.source_tokens_cells)
        (off_moved,), (on_moved,) = streams
        assert isinstance(on_moved, PackedTokens) and on_moved.lens.device.type == "cpu"
        _same(
            _engine_input([off_moved], device).cpu(),
            _engine_input([on_moved], device).unpad().cpu(),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_checkpoint_restores_the_gpu_random_state():
    """dropout inside a checkpoint with PackedTokens as its only argument: the recompute draws the
    same mask as the forward (the gradient equals the one without checkpoint); without restoring
    the random state it would not"""
    on = _engine_input(_parts(True, True, torch.bfloat16), "cuda", torch.float32)
    weight = torch.randn(on.shape[2], 8, device="cuda", requires_grad=True)

    def embed(x):
        # the synthetic tokens hold NaN, inf and the largest float32 (SPECIAL): bounded first,
        # so that the gradient is finite and comparable
        x = torch.tanh(torch.nan_to_num(padded(x), nan=0.0, posinf=0.0, neginf=0.0))
        return torch.nn.functional.dropout(x @ weight, 0.5).sum()

    def grad(use_checkpoint, preserve_rng_state=True):
        torch.cuda.manual_seed(0)
        loss = (
            torch.utils.checkpoint.checkpoint(
                embed, on, use_reentrant=False, preserve_rng_state=preserve_rng_state
            )
            if use_checkpoint
            else embed(on)
        )
        (g,) = torch.autograd.grad(loss, weight)
        return g

    plain = grad(False)
    assert torch.isfinite(plain).all()
    assert torch.equal(plain, grad(True))
    assert not torch.equal(plain, grad(True, preserve_rng_state=False))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_padded_on_the_gpu_is_bit_identical():
    """the padding on the GPU (repeat_interleave, index_copy_) gives the tensor of the key off
    moved to the GPU and cast there"""
    for source_dtype in SOURCE_DTYPES.values():
        off = _engine_input(_parts(False, True, source_dtype), "cuda")
        on = _engine_input(_parts(True, True, source_dtype), "cuda")
        _same(off.cpu(), on.unpad().cpu())
        for piece, exp in zip(on.tensor_split(4), off.tensor_split(4), strict=True):
            _same(exp.cpu(), piece.unpad().cpu())


def test_off_by_default_and_wiring():
    masker = types.SimpleNamespace(stage=TRAIN)
    assert TokenizerMasking(HL, masker).source_tokens_unpadded is False
    assert OPTIMIZATIONS["source_tokens_unpadded"] is False
    get = multi_stream_data_sampler.get_source_tokens_unpadded
    assert get(OmegaConf.create({})) is False
    assert get(OmegaConf.create({"source_tokens_unpadded": True})) is False
    on = {"source_tokens_unpadded": True, "source_direct_build": True}
    assert get(OmegaConf.create(on)) is True
    code = inspect.getsource(multi_stream_data_sampler.MultiStreamDataSampler.__init__)
    assert "source_tokens_unpadded=get_source_tokens_unpadded(cf)" in code
    # the key off: the tokens are a tensor
    cell_mask = np.ones(NUM_CELLS, dtype=bool)
    tokens, _ = _source(False, "geo", cell_mask, True, torch.bfloat16)
    assert type(tokens) is torch.Tensor
