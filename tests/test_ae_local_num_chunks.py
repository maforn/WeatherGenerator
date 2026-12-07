# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""`ae_local_num_chunks`: the local assimilation in more chunks of cells.

The chunk loop of EncoderModule runs the real local engine and local-to-global adapter (small,
dropout off) with an SDPA stand-in for flash-attn's varlen attention, one sequence per cell. Two
samples of 48 cells (HEALPix level 1), some cells empty and a block of 6 empty cells: 8 chunks per
sample must give the global tokens and gradients of the default 2 chunks, and the local engine must
run 8 times per sample whatever cells are empty (the same FSDP calls on every rank).
"""

import pytest
import torch
from omegaconf import OmegaConf

from weathergen.model import attention
from weathergen.model.encoder import EncoderModule
from weathergen.model.engines import Local2GlobalAssimilationEngine, LocalAssimilationEngine

LEVEL, SAMPLES = 1, 2
CELLS = 12 * 4**LEVEL


def _varlen(qs, ks, vs, cu_q, cu_k, max_q, max_k, softcap=0.0, dropout_p=0.0):
    # stand-in for flash_attn_varlen_func on the CPU, layout (tokens, heads, dim)
    cu_q, cu_k = cu_q.tolist(), cu_k.tolist()
    outs = []
    for q0, q1, k0, k1 in zip(cu_q[:-1], cu_q[1:], cu_k[:-1], cu_k[1:], strict=True):
        q, k, v = (t.transpose(0, 1) for t in (qs[q0:q1], ks[k0:k1], vs[k0:k1]))
        outs.append(torch.nn.functional.scaled_dot_product_attention(q, k, v).transpose(0, 1))
    return torch.cat(outs)


class Encoder(torch.nn.Module):
    # the parts of EncoderModule that the chunk loop uses
    assimilate_local_project_chunked = EncoderModule.assimilate_local_project_chunked
    _ae_local_checkpointed = EncoderModule._ae_local_checkpointed
    interpolate_latents = EncoderModule.interpolate_latents

    def __init__(self, cf):
        super().__init__()
        self.cf = cf
        self.num_healpix_cells = CELLS
        self.ae_local_engine = LocalAssimilationEngine(cf)
        self.ae_local_global_engine = Local2GlobalAssimilationEngine(cf)


def _config(**options):
    return OmegaConf.create(
        {
            "healpix_level": LEVEL,
            "ae_local_dim_embed": 16,
            "ae_local_num_blocks": 2,
            "ae_local_num_heads": 2,
            "ae_local_dropout_rate": 0.0,
            "ae_local_with_qk_lnorm": True,
            "ae_local_num_queries": 1,
            "ae_global_dim_embed": 32,
            "ae_adapter_embed": 8,
            "ae_adapter_num_heads": 2,
            "ae_adapter_with_residual": True,
            "ae_adapter_with_qk_lnorm": True,
            "ae_adapter_dropout_rate": 0.0,
            "with_flash_attention": True,
            "attention_dtype": "fp32",
            "norm_type": "LayerNorm",
            "norm_eps": 1e-4,
            "mlp_norm_eps": 1e-5,
            "latent_noise_kl_weight": 0.0,
            **options,
        }
    )


def _run(cf):
    torch.manual_seed(0)
    encoder = Encoder(cf)
    calls = []
    encoder.ae_local_engine.register_forward_hook(lambda *_: calls.append(1))

    g = torch.Generator().manual_seed(1)
    cell_lens = torch.randint(0, 6, (SAMPLES * CELLS,), generator=g, dtype=torch.int32)
    cell_lens[12:18] = 0  # a whole chunk of 8 equal ones in the first sample
    tokens = torch.randn(int(cell_lens.sum()), 16, generator=g, requires_grad=True)
    tokens_global = torch.randn(SAMPLES * CELLS, 1, 32, generator=g, requires_grad=True)
    q_cells_lens = torch.ones(CELLS + 1, dtype=torch.int32)
    q_cells_lens[0] = 0

    out, _ = encoder.assimilate_local_project_chunked(
        tokens, tokens_global, cell_lens, q_cells_lens
    )
    num_calls = len(calls)
    (out * torch.randn(out.shape, generator=g)).sum().backward()
    grads = {n: p.grad for n, p in encoder.named_parameters()}
    return out, tokens.grad, tokens_global.grad, grads, num_calls


@pytest.mark.parametrize("outer", [False, True])
def test_ae_local_num_chunks(monkeypatch, outer):
    monkeypatch.setattr(attention, "flash_attn_varlen_func", _varlen)
    off = _run(_config(ae_local_checkpoint_outer=outer))
    on = _run(_config(ae_local_checkpoint_outer=outer, ae_local_num_chunks=8))

    assert (off[-1], on[-1]) == (2 * SAMPLES, 8 * SAMPLES)
    for a, b in zip(off[:3], on[:3], strict=True):
        torch.testing.assert_close(a, b)
    assert off[3].keys() == on[3].keys()
    for name, grad in off[3].items():
        torch.testing.assert_close(grad, on[3][name], msg=name)
