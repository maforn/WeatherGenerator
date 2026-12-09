"""`target_coords_in_mixed_precision`: the workers keep the target coordinates of streams with a
linear coordinate embedding in the mixed-precision dtype. Their users in the model, that embedding
and the AdaLayerNorms of the decoder, start with a Linear layer, which under autocast casts them to
that dtype first: the predictions and the parameter gradients are the same (CPU autocast here, with
a reference varlen attention in place of flash_attn, which needs a GPU). The mlp embedding starts
with a LayerNorm, so those streams keep their coordinates.
"""

import importlib.util
import sys
import types

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from weathergen.datasets.multi_stream_data_sampler import (
    MultiStreamDataSampler,
    get_target_coords_dtype,
)
from weathergen.datasets.stream_data import StreamData
from weathergen.train.utils import TRAIN

DIM_COORD, DIM_EMBED, DIM_LATENT, N_CELLS = 114, 64, 48, 12


def _varlen_attention(q, k, v, cu_q, cu_k, max_q, max_k, softcap=0.0, dropout_p=0.0, **kwargs):
    outs = []
    for i in range(len(cu_q) - 1):
        qi = q[cu_q[i] : cu_q[i + 1]].transpose(0, 1)
        ki = k[cu_k[i] : cu_k[i + 1]].transpose(0, 1).to(qi.dtype)
        vi = v[cu_k[i] : cu_k[i + 1]].transpose(0, 1).to(qi.dtype)
        outs.append(torch.nn.functional.scaled_dot_product_attention(qi, ki, vi).transpose(0, 1))
    return torch.cat(outs)


@pytest.fixture(scope="module")
def model_modules():
    """weathergen.model with the reference attention; removes it and the stand-in afterwards"""
    before = set(sys.modules)
    if importlib.util.find_spec("flash_attn") is None:
        fake = types.ModuleType("flash_attn")
        fake.flash_attn_func = fake.flash_attn_varlen_func = None
        sys.modules["flash_attn"] = fake
    from weathergen.model import attention, engines, layers

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(attention, "flash_attn_varlen_func", _varlen_attention)
        yield engines, layers
    for name in set(sys.modules) - before:
        if name == "flash_attn" or name.startswith("weathergen.model"):
            del sys.modules[name]


def _cf(**kwargs):
    return OmegaConf.create(
        {
            "with_mixed_precision": True,
            "mixed_precision_dtype": "bf16",
            "target_coords_in_mixed_precision": True,
            **kwargs,
        }
    )


@pytest.mark.parametrize(
    ("kwargs", "net", "expected"),
    [
        ({}, "linear", torch.bfloat16),
        ({}, "mlp", None),
        ({}, None, None),
        ({"target_coords_in_mixed_precision": False}, "linear", None),
        ({"with_mixed_precision": False}, "linear", None),
    ],
)
def test_dtype_per_stream(kwargs, net, expected):
    stream_info = OmegaConf.create({"name": "ERA5"})
    if net is not None:
        stream_info.embed_target_coords = {"net": net, "dim_embed": DIM_EMBED}
    assert get_target_coords_dtype(_cf(**kwargs), stream_info) == expected


@pytest.mark.parametrize(
    ("own", "shared", "expected"),
    [("mlp", "linear", torch.bfloat16), ("linear", "mlp", None), (None, "linear", torch.bfloat16)],
)
def test_dtype_of_a_stream_sharing_the_embedding(own, shared, expected):
    """a stream with pred_spatial_shared uses the embedding of that stream (model.py)"""
    streams = {
        "A": {"name": "A", "embed_target_coords": {"net": shared}},
        "B": {"name": "B", "pred_spatial_shared": "A", "embed_target_coords": None},
    }
    if own is not None:
        streams["B"]["embed_target_coords"] = {"net": own}
    cf = _cf(streams=streams)
    assert get_target_coords_dtype(cf, cf.streams["B"]) == expected


def test_null_embedding_config_keeps_the_coordinates():
    stream_info = OmegaConf.create({"name": "ERA5_in", "embed_target_coords": None})
    assert get_target_coords_dtype(_cf(), stream_info) is None


@pytest.mark.parametrize("dtype", [torch.bfloat16, None])
def test_stream_data_converts_the_added_coordinates(dtype):
    stream_data = StreamData(0, 1, 2, N_CELLS, target_coords_dtype=dtype)
    coords, coords_raw = torch.randn(30, DIM_COORD), torch.randn(30, 2)
    times = np.repeat(np.datetime64("2020-01-01T06:00"), 30)
    stream_data.add_target_coords(
        TRAIN, 1, times, coords_raw.clone(), coords, torch.zeros(N_CELLS), None, False
    )
    expected = coords if dtype is None else coords.to(dtype)
    assert stream_data.target_coords[1].dtype == expected.dtype
    assert torch.equal(stream_data.target_coords[1], expected)
    # the loss weights and the written predictions use the raw coordinates
    assert stream_data.target_coords_raw[1].dtype == torch.float32
    assert torch.equal(stream_data.target_coords_raw[1], coords_raw)


def test_sampler_gives_each_stream_its_dtype(monkeypatch):
    sampler = MultiStreamDataSampler.__new__(MultiStreamDataSampler)
    sampler.source_dtype, sampler.num_healpix_cells, sampler.output_offset = None, N_CELLS, 0
    sampler.source_cast_threads, sampler.target_nan_first_value = 0, False
    sampler.target_coords_dtypes = {"ERA5": torch.bfloat16, "SYNOP": None}
    for name in ("_build_stream_data_input", "_build_stream_data_output"):
        monkeypatch.setattr(MultiStreamDataSampler, name, lambda self, modes, sd, *args: sd)
    for name, dtype in sampler.target_coords_dtypes.items():
        stream_info = {"name": name}
        sd = sampler._build_stream_data("", 0, 1, stream_info, 1, [], [], [], [], None, None)
        assert sd.target_coords_dtype == dtype


def _decoder_inputs(seed=0):
    rng = torch.Generator().manual_seed(seed)
    per_cell = torch.randint(0, 40, (N_CELLS,), generator=rng, dtype=torch.int32)
    per_cell[3] = 0
    n_points = int(per_cell.sum())
    # sin / cos columns, local coordinates near 0 and a few large time features, as in the target
    coords = torch.rand((n_points, DIM_COORD), generator=rng) * 2 - 1
    coords[:, -6:] *= 300.0
    latent = torch.randn((N_CELLS * 9, DIM_LATENT), generator=rng)
    latent_lens = torch.full((N_CELLS + 1,), 9, dtype=torch.int32)
    latent_lens[0] = 0
    output_lens = torch.cat([torch.zeros(1, dtype=torch.int32), per_cell])
    return coords, latent, latent_lens, output_lens


def _engine(engines, layers, net):
    torch.manual_seed(0)
    cf = OmegaConf.create(
        {
            "with_flash_attention": True,
            "norm_type": "LayerNorm",
            "norm_eps": 1e-5,
            "mlp_norm_eps": 1e-5,
            "attention_dtype": "bf16",
            "ae_global_dim_embed": DIM_LATENT,
            "pred_self_attention": True,
            "pred_mlp_adaln": True,
            "pred_dropout_rate": 0.0,
        }
    )
    stream_config = {"name": "ERA5", "target_readout": {"num_heads": 4}}
    if net == "linear":
        embed = layers.NamedLinear(
            "embed", in_features=DIM_COORD, out_features=DIM_EMBED, bias=False
        )
    else:
        embed = layers.MLP(
            DIM_COORD, DIM_EMBED, hidden_factor=8, with_residual=False, dropout_rate=0.0
        )
    engine = engines.TargetPredictionEngineClassic(
        cf, [DIM_EMBED] * 3, DIM_COORD, None, 2, "mlp", 0.0, stream_config
    )
    return embed, engine


def _predict(embed, engine, coords, latent, latent_lens, output_lens):
    params = list(embed.parameters()) + list(engine.parameters())
    with torch.autocast("cpu", dtype=torch.bfloat16):
        tokens = embed(coords)
        out = engine(latent, tokens, latent_lens, output_lens, coords)
    grads = torch.autograd.grad(out.float().square().mean(), params)
    return out, grads


@pytest.mark.parametrize("seed", [0, 1])
def test_linear_embedding_and_decoder_same_predictions_and_gradients(model_modules, seed):
    embed, engine = _engine(*model_modules, "linear")
    coords, *rest = _decoder_inputs(seed)
    out32, grads32 = _predict(embed, engine, coords, *rest)
    out16, grads16 = _predict(embed, engine, coords.to(torch.bfloat16), *rest)
    assert out32.dtype == out16.dtype and torch.equal(out32, out16)
    assert all(torch.equal(a, b) for a, b in zip(grads32, grads16, strict=True))


def test_mlp_embedding_differs(model_modules):
    """why get_target_coords_dtype keeps the coordinates of these streams"""
    embed, engine = _engine(*model_modules, "mlp")
    coords, *rest = _decoder_inputs()
    out32, _ = _predict(embed, engine, coords, *rest)
    out16, _ = _predict(embed, engine, coords.to(torch.bfloat16), *rest)
    assert not torch.equal(out32, out16)
