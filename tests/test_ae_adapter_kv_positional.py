# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""`ae_adapter_kv_positional`: the local-to-global adapter passes the local tokens (its keys and
values) to checkpoint positionally.

The chunk loop of EncoderModule runs the real local engine and adapter (small, dropout on, with
ae_local_checkpoint_outer) inside one checkpoint around the whole local assimilation, as
EncoderModule.forward, with an SDPA stand-in for flash-attn's varlen attention. With the option
on, the output and all gradients must be the same bytes as off, and the local tokens of each
chunk must be freed after the forward instead of being kept until the backward.
"""

import weakref

import torch
from omegaconf import OmegaConf
from torch.utils.checkpoint import checkpoint

from weathergen.model import attention
from weathergen.model.encoder import EncoderModule
from weathergen.model.engines import Local2GlobalAssimilationEngine, LocalAssimilationEngine

LEVEL = 1
CELLS = 12 * 4**LEVEL


def _varlen(qs, ks, vs, cu_q, cu_k, max_q, max_k, softcap=0.0, dropout_p=0.0):
    # stand-in for flash_attn_varlen_func on the CPU, layout (tokens, heads, dim)
    cu_q, cu_k = cu_q.tolist(), cu_k.tolist()
    outs = []
    for q0, q1, k0, k1 in zip(cu_q[:-1], cu_q[1:], cu_k[:-1], cu_k[1:], strict=True):
        q, k, v = (t.transpose(0, 1) for t in (qs[q0:q1], ks[k0:k1], vs[k0:k1]))
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)
        outs.append(out.transpose(0, 1))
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

    def forward(self, *args):
        # as EncoderModule.forward: one checkpoint around the whole local assimilation
        return checkpoint(self.assimilate_local_project_chunked, *args, use_reentrant=False)[0]


def _config(kv_positional):
    return OmegaConf.create(
        {
            "healpix_level": LEVEL,
            "ae_local_dim_embed": 16,
            "ae_local_num_blocks": 2,
            "ae_local_num_heads": 2,
            "ae_local_dropout_rate": 0.2,
            "ae_local_with_qk_lnorm": True,
            "ae_local_num_queries": 1,
            "ae_global_dim_embed": 32,
            "ae_adapter_embed": 8,
            "ae_adapter_num_heads": 2,
            "ae_adapter_with_residual": True,
            "ae_adapter_with_qk_lnorm": True,
            "ae_adapter_dropout_rate": 0.2,
            "with_flash_attention": True,
            "attention_dtype": "fp32",
            "norm_type": "LayerNorm",
            "norm_eps": 1e-4,
            "mlp_norm_eps": 1e-5,
            "latent_noise_kl_weight": 0.0,
            "checkpoint_per_block": True,
            "ae_local_checkpoint_outer": True,
            "ae_adapter_kv_positional": kv_positional,
        }
    )


def _run(kv_positional):
    torch.manual_seed(0)
    encoder = Encoder(_config(kv_positional))
    # the local engine's output per chunk: the adapter's keys and values
    local_tokens = []
    encoder.ae_local_engine.register_forward_hook(
        lambda module, args, out: local_tokens.append(weakref.ref(out))
    )

    g = torch.Generator().manual_seed(1)
    cell_lens = torch.randint(0, 6, (CELLS,), generator=g, dtype=torch.int32)
    tokens = torch.randn(int(cell_lens.sum()), 16, generator=g, requires_grad=True)
    tokens_global = torch.randn(CELLS, 1, 32, generator=g, requires_grad=True)
    q_cells_lens = torch.ones(CELLS + 1, dtype=torch.int32)
    q_cells_lens[0] = 0

    out = encoder(tokens, tokens_global, cell_lens, q_cells_lens)
    kept = [ref() is not None for ref in local_tokens]
    (out * torch.randn(out.shape, generator=g)).sum().backward()
    grads = [tokens.grad, tokens_global.grad] + [p.grad for p in encoder.parameters()]
    return out, grads, kept


def test_ae_adapter_kv_positional(monkeypatch):
    monkeypatch.setattr(attention, "flash_attn_varlen_func", _varlen)
    out_off, grads_off, kept_off = _run(False)
    out_on, grads_on, kept_on = _run(True)

    assert torch.equal(out_off, out_on)
    for g_off, g_on in zip(grads_off, grads_on, strict=True):
        assert torch.equal(g_off, g_on)
    # two chunks: their local tokens are kept until the backward without the option
    assert kept_off == [True, True]
    assert kept_on == [False, False]
