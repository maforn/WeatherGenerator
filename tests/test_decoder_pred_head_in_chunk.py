# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""`decoder_pred_head_in_chunk`: the prediction head runs on each decoder chunk;
`decoder_tc_tokens_in_chunk`: each decoder chunk embeds its own target coordinates.

Model.predict_decoders runs with the real coordinate embedding and EnsPredictionHead, and a
small decoder with a checkpoint and dropout per block in place of TargetPredictionEngineClassic
(flash attention only), which like it gets its input as the first checkpoint's positional
input. With one chunk the options change nothing (same bytes). With three chunks, one of them
empty, the predictions, the loss and all gradients are close, not the same bytes: the head and
the embedding run on fewer rows at a time and their weight gradients of the chunks add up in
another order. With the options no tensor kept for the backward has the size of all chunks:
neither the decoder output (head input) nor the coordinate tokens. A NaN in the target
coordinates still raises.
"""

import types

import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.checkpoint import checkpoint

from weathergen.model.engines import EnsPredictionHead
from weathergen.model.layers import NamedLinear
from weathergen.model.model import Model, ModelOutput

CELLS, DIM, DIM_OUT, COORDS, CHANNELS = 12, 16, 20, 5, 3
# target points per cell: cells 4 to 7 have none, so the second of three chunks is empty
POINTS = torch.tensor([3, 1, 4, 2, 0, 0, 0, 0, 5, 2, 6, 1], dtype=torch.int32)
NUM_POINTS = int(POINTS.sum())
# (decoder_pred_head_in_chunk, decoder_tc_tokens_in_chunk)
OPTIONS = [(True, False), (False, True), (True, True)]


class Block(torch.nn.Module):
    """x + mlp(x + the mean of the cell's 9 neighbour tokens + the coordinates), with dropout"""

    def __init__(self):
        super().__init__()
        self.coords = torch.nn.Linear(COORDS, DIM)
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(DIM, DIM), torch.nn.GELU(), torch.nn.Dropout(0.2)
        )

    def forward(self, x, latent, cells, coords):
        return x + self.mlp(x + latent.reshape(-1, 9, DIM).mean(1)[cells] + self.coords(coords))


class Decoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList(Block() for _ in range(2))
        self.out = torch.nn.Linear(DIM, DIM_OUT)

    def forward(self, latent, output, latent_lens, output_lens, coordinates):
        cells = torch.repeat_interleave(output_lens[1:])
        for block in self.blocks:
            output = checkpoint(block, output, latent, cells, coordinates, use_reentrant=False)
        return self.out(output)


def run(num_chunks, head_in_chunk, tc_in_chunk=False, ens_size=1, nan=False, dco=False):
    torch.manual_seed(0)
    model = Model.__new__(Model)
    torch.nn.Module.__init__(model)
    model.cf = OmegaConf.create(
        {
            "ae_local_num_queries": 1,
            "decoder_type": "PerceiverIOCoordConditioning",
            "decoder_num_chunks": num_chunks,
            "decoder_pred_head_in_chunk": head_in_chunk,
            "decoder_tc_tokens_in_chunk": tc_in_chunk,
            "decoder_checkpoint_outer": dco,
        }
    )
    model.num_aux_tokens, model.num_healpix_cells, model.streams = 1, CELLS, {"s": None}
    model.embed_target_coords = torch.nn.ModuleDict(
        {"s": NamedLinear(in_features=COORDS, out_features=DIM, bias=False)}
    )
    model.target_token_engines = torch.nn.ModuleDict({"s": Decoder()})
    head = EnsPredictionHead(DIM_OUT, CHANNELS, 2, ens_size, "s")
    model.pred_heads = torch.nn.ModuleDict({"s": head})
    model_params = types.SimpleNamespace(hp_nbours=torch.randint(0, CELLS, (CELLS, 9)))
    tokens = torch.randn(1, 1 + CELLS, DIM, requires_grad=True)
    coords = torch.randn(NUM_POINTS, COORDS)
    if nan:
        coords[NUM_POINTS - 1, 0] = float("nan")
    stream_data = types.SimpleNamespace(target_coords=[coords], target_coords_lens=[POINTS])
    batch = types.SimpleNamespace(samples=[types.SimpleNamespace(streams_data={"s": stream_data})])
    output = ModelOutput([0], 0, batch)

    # shapes of the tensors kept for the backward, of the whole tensor for views (of a
    # checkpoint: only its inputs)
    saved = set()

    def pack(t):
        saved.add(tuple((t if t._base is None else t._base).shape))
        return t

    torch.manual_seed(1)
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        model.predict_decoders(model_params, 0, tokens, batch, output)
    pred = torch.cat(output.physical[0]["s"], dim=1)
    loss = pred.square().mean()
    loss.backward()
    return pred, loss, [tokens.grad] + [p.grad for p in model.parameters()], saved


@pytest.mark.parametrize("dco", [False, True])
@pytest.mark.parametrize("ens_size", [1, 2])
@pytest.mark.parametrize("options", OPTIONS)
def test_one_chunk_same_bytes(options, ens_size, dco):
    pred_off, loss_off, grads_off, _ = run(1, False, False, ens_size, dco=dco)
    pred_on, loss_on, grads_on, _ = run(1, *options, ens_size, dco=dco)
    assert pred_on.shape == (ens_size, NUM_POINTS, CHANNELS)
    assert torch.equal(pred_off, pred_on)
    assert torch.equal(loss_off, loss_on)
    for g_off, g_on in zip(grads_off, grads_on, strict=True):
        assert torch.equal(g_off, g_on)


@pytest.mark.parametrize("dco", [False, True])
@pytest.mark.parametrize("ens_size", [1, 2])
@pytest.mark.parametrize("options", OPTIONS)
def test_three_chunks_close(options, ens_size, dco):
    pred_off, loss_off, grads_off, _ = run(3, False, False, ens_size, dco=dco)
    pred_on, loss_on, grads_on, _ = run(3, *options, ens_size, dco=dco)
    assert pred_on.shape == (ens_size, NUM_POINTS, CHANNELS)
    torch.testing.assert_close(pred_on, pred_off, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(loss_on, loss_off, rtol=1e-5, atol=1e-6)
    for g_off, g_on in zip(grads_off, grads_on, strict=True):
        torch.testing.assert_close(g_on, g_off, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("tc_in_chunk", [False, True])
def test_no_head_input_of_all_chunks_is_saved(tc_in_chunk):
    # the head's input and hidden activation (2 * DIM_OUT) for all chunks
    full = {(NUM_POINTS, DIM_OUT), (NUM_POINTS, 2 * DIM_OUT)}
    assert full <= run(3, False, tc_in_chunk)[3]
    assert not full & run(3, True, tc_in_chunk)[3]


@pytest.mark.parametrize("head_in_chunk", [False, True])
def test_no_tc_tokens_of_all_chunks_are_saved(head_in_chunk):
    # without the option the decoder keeps views of the coordinate tokens of all chunks
    assert (NUM_POINTS, DIM) in run(3, head_in_chunk, False)[3]
    assert (NUM_POINTS, DIM) not in run(3, head_in_chunk, True)[3]


@pytest.mark.parametrize("options", [(False, False)] + OPTIONS)
def test_nan_in_target_coords_still_raises(options, caplog):
    with pytest.raises(IndexError):
        run(3, *options, nan=True)
    assert "Skipping prediction for s" in caplog.text
