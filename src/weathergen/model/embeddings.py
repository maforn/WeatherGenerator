# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from weathergen.datasets.packed_tokens import PackedTokens, padded
from weathergen.model.attention import MultiSelfAttentionHead
from weathergen.model.layers import MLP

# from weathergen.model.mlp import MLP
from weathergen.model.norms import RMSNorm
from weathergen.model.positional_encoding import positional_encoding_harmonic


class StreamEmbedTransformer(torch.nn.Module):
    def __init__(
        self,
        mode,
        num_tokens,
        token_size,
        num_channels,
        dim_embed,
        dim_out,
        num_blocks,
        num_heads,
        dropout_rate=0.0,
        dropout_final_rate=0.1,
        norm_type="LayerNorm",
        mlp_type="mlp",
        use_xsa=False,
        unembed_mode="full",
        stream_name="stream_embed",
        num_chunks=1,
        checkpoint_chunks=False,
        readout_norm_in_checkpoint=False,
        readout_batched=False,
    ):
        """Constructor

        unembed_mode : { 'full' , 'block'}
          full : monolithic (and correspondingly large) unembedding network that maps from
                 (num_tokens x dim_embed) to dim_out, allowing for mixing between channels/columns
          block : per-channel/column unembedding network
                (which is hence a block-sparse form of full)
        num_chunks : number of pieces the input patches are split into and embedded one after
                the other, to bound the per-layer recompute + backward burst (see forward)
        checkpoint_chunks : one checkpoint per chunk, patch embedding included, so the backward
                rebuilds one chunk at a time
        readout_norm_in_checkpoint : with unembed_mode 'block', each channel's final norm runs
                inside the checkpoint of its unembedding, so the backward recomputes it
        readout_batched : 'block' readout of all channels in one batched matmul instead of a loop
                over the channels (same parameters, equal up to rounding); its one checkpoint
                holds the norm too, so it includes readout_norm_in_checkpoint
        """

        super(StreamEmbedTransformer, self).__init__()

        self.name = f"StreamEmbedder_{stream_name}"
        self.mode = mode
        self.num_tokens = num_tokens
        self.token_size = token_size
        self.num_channels = num_channels
        self.dim_in = token_size if mode == "channels" else num_channels
        self.dim_embed = dim_embed
        self.dim_out = dim_out
        self.num_blocks = num_blocks
        self.num_heads = num_heads
        self.mlp_type = mlp_type
        self.use_xsa = use_xsa
        self.unembed_mode = unembed_mode
        self.dropout_final_rate = dropout_final_rate
        self.num_chunks = num_chunks
        self.checkpoint_chunks = checkpoint_chunks
        self.readout_norm_in_checkpoint = readout_norm_in_checkpoint

        norm = torch.nn.LayerNorm if norm_type == "LayerNorm" else RMSNorm

        self.layers = torch.nn.ModuleList()
        for _ in range(self.num_blocks):
            self.layers.append(
                MultiSelfAttentionHead(
                    self.dim_embed,
                    self.num_heads,
                    dropout_rate=dropout_rate,
                    with_qk_lnorm=True,
                    with_flash=True,
                    use_xsa=self.use_xsa,
                )
            )
            self.layers.append(
                MLP(
                    self.dim_embed,
                    self.dim_embed,
                    hidden_factor=2,
                    dropout_rate=dropout_rate,
                    mlp_type=self.mlp_type,
                    with_residual=True,
                )
            )

        if mode == "channels":
            self.embed = torch.nn.Linear(self.dim_in, self.dim_embed)

            if self.unembed_mode == "full":
                self.ln_final = norm(num_channels * self.dim_embed, eps=1e-03)
                self.unembed = torch.nn.Linear(
                    num_channels * self.dim_embed,
                    self.num_tokens * self.dim_out,
                )

            elif self.unembed_mode == "block":
                dim_out = (self.num_tokens * self.dim_out) // num_channels
                self.unembed = torch.nn.ModuleList(
                    [torch.nn.Linear(dim_embed, dim_out) for _ in range(num_channels)]
                    # [
                    #     torch.nn.Sequential(
                    #         torch.nn.Linear(dim_embed, max(dim_embed//2,4*dim_out)),
                    #         torch.nn.GELU(),
                    #         torch.nn.Linear(max(dim_embed//2,4*dim_out), dim_out)
                    #     ) for _ in range(num_channels)
                    # ]
                )
                self.ln_final = torch.nn.ModuleList(
                    [norm(dim_embed, eps=1e-6) for _ in range(num_channels)]
                )

            else:
                raise ValueError(f"Unknown unembed mode: {unembed_mode}")

        elif mode == "columns":
            self.embed = torch.nn.Linear(self.dim_in, self.dim_embed)

            assert self.unembed_mode == "block"  # only supported mode at the moment
            # padding needed if the unembedded columns cannot be concatenated to dim_out (e.g GPSRO)
            self.pad = self.dim_out % token_size
            self.out_pad = torch.nn.Parameter(torch.zeros(self.pad), requires_grad=False)
            self.unembed = torch.nn.Linear(
                self.dim_embed,
                self.num_tokens * (self.dim_out // token_size),
            )
            self.ln_final = norm(dim_out, eps=1e-6)

            # TODO: factorization when sqrt is not int
            dim1 = int(np.sqrt(dim_out))
            assert dim1 * dim1 == dim_out
            self.unembed1 = torch.nn.Linear(self.dim_embed, dim1)
            self.unembed_nonlin = torch.nn.GELU()
            self.unembed2 = torch.nn.Linear(self.token_size, dim1)

        else:
            raise ValueError(f"Unknown mode: {mode}")

        self.dropout_final = torch.nn.Dropout(self.dropout_final_rate)
        self.readout_batched = readout_batched

    def forward_channels(self, x_in):
        peh = positional_encoding_harmonic

        if self.checkpoint_chunks and self.num_chunks > 1 and x_in.shape[0] > 1:
            # the patch embedding and positional encoding run inside each chunk's checkpoint
            # too (both are per patch), so nothing of the size of the whole stream is kept: the
            # backward rebuilds one chunk at a time (with source_tokens_unpadded, PackedTokens
            # input: the padding too)
            chunks = [c for c in x_in.tensor_split(self.num_chunks) if c.shape[0] > 0]
            x = torch.cat([checkpoint(self._embed_layers, c, use_reentrant=False) for c in chunks])
            return self._readout(x)

        # embed provided input data
        if isinstance(x_in, PackedTokens):
            # source_tokens_unpadded: padded inside the checkpoint, which keeps the PackedTokens
            x = peh(checkpoint(self._embed_padded, x_in, use_reentrant=False))
        else:
            x = peh(checkpoint(self.embed, x_in.transpose(-2, -1), use_reentrant=False))

        # Patches (dim 0) are embedded independently (the attention is over the channels of
        # one patch), so the layers can run over chunks of patches to bound the memory spike.
        if self.num_chunks > 1 and x.shape[0] > 1:
            chunks = [c for c in x.tensor_split(self.num_chunks) if c.shape[0] > 0]
            x = torch.cat([self._layers(c) for c in chunks])
        else:
            x = self._layers(x)

        return self._readout(x)

    def _readout(self, x):
        if self.unembed_mode == "full":
            out = self.unembed(self.ln_final(x.flatten(-2, -1)))
        elif self.unembed_mode == "block" and self.readout_batched:
            # one checkpoint around the whole batched readout, as the per-channel path has one
            # around each channel's Linear: only x is kept for the backward. The norm is inside
            # it, so this is also the readout of readout_norm_in_checkpoint (it takes precedence)
            out = checkpoint(self._readout_block_batched, x, use_reentrant=False)
        elif self.unembed_mode == "block":
            out = [
                checkpoint(self._norm_unembed, ln, ue, x[:, i], use_reentrant=False)
                if self.readout_norm_in_checkpoint
                else checkpoint(ue, ln(x[:, i]), use_reentrant=False)
                for i, (ue, ln) in enumerate(zip(self.unembed, self.ln_final, strict=True))
            ]
            out = torch.stack(out, dim=1).flatten(-2, -1)
        else:
            raise ValueError(f"Unknown unembed mode: {self.unembed_mode}")

        if out.shape[-1] < self.dim_out:
            out = torch.nn.functional.pad(out, [0, self.dim_out - out.shape[-1]], value=0.0)
        # final reshape
        out = self.dropout_final(out.reshape(-1, self.num_tokens, self.dim_out))

        return out

    def _norm_unembed(self, ln, ue, x):
        return ue(ln(x))

    def _readout_block_batched(self, x):
        """
        The block readout, ue_i(ln_i(x[:, i])) for every channel i, as one normalisation and one
        batched matmul over the stacked per-channel weights.
        """
        ln = self.ln_final[0]
        # the normalisation itself is the same for every channel, only its affine part differs
        if isinstance(ln, torch.nn.LayerNorm):
            x = torch.nn.functional.layer_norm(x, ln.normalized_shape, eps=ln.eps)
            if ln.weight is not None:
                x = x * torch.stack([n.weight for n in self.ln_final]).to(x.dtype)
            if ln.bias is not None:
                x = x + torch.stack([n.bias for n in self.ln_final]).to(x.dtype)
        else:
            # RMSNorm of weathergen.model.norms (no normalized_shape): its own normalisation,
            # then its weight, as its forward does
            x = ln._norm(x.float()).type_as(x) * torch.stack([n.weight for n in self.ln_final])
        # (channels, patches, dim_embed) @ (channels, dim_embed, dim_out) + bias
        w = torch.stack([ue.weight for ue in self.unembed]).transpose(1, 2)
        b = torch.stack([ue.bias for ue in self.unembed]).unsqueeze(1)
        out = torch.baddbmm(b, x.transpose(0, 1), w)
        return out.transpose(0, 1).flatten(-2, -1)

    def _embed_padded(self, x_in):
        return self.embed(x_in.unpad().transpose(-2, -1))

    def _embed_layers(self, x_in):
        x = positional_encoding_harmonic(self.embed(padded(x_in).transpose(-2, -1)))
        return self._layers(x)

    def _layers(self, x):
        for layer in self.layers:
            x = checkpoint(layer, x, use_reentrant=False)
        return x

    def forward_columns(self, x_in):
        # embed provided input data
        x = positional_encoding_harmonic(self.embed(padded(x_in)))

        for layer in self.layers:
            x = layer(x)

        out = self.unembed1(x)
        out = self.unembed_nonlin(out)
        out = self.unembed2(out.transpose(-2, -1))
        out = out.flatten(-2, -1).unsqueeze(1)

        # final normalize and dropout
        out = self.dropout_final(self.ln_final(out))

        return out.to(torch.float16)

    def forward(self, x_in):
        if self.mode == "channels":
            return self.forward_channels(x_in)
        elif self.mode == "columns":
            return self.forward_columns(x_in)
        else:
            raise ValueError(f"Unknown mode {self.mode}")


class StreamEmbedLinear(torch.nn.Module):
    def __init__(self, dim_in, dim_out, stream_name="stream_embed"):
        """Constructor"""

        super(StreamEmbedLinear, self).__init__()

        self.name = f"StreamEmbedder_{stream_name}"
        self.layer = torch.nn.Linear(dim_in, dim_out)

    def forward(self, x):
        if isinstance(x, PackedTokens):
            # source_tokens_unpadded: padded inside the checkpoint, which keeps the PackedTokens
            return checkpoint(self._layer_padded, x, use_reentrant=False).unsqueeze(0)
        x = checkpoint(self.layer, x.flatten(-2, -1), use_reentrant=False).unsqueeze(0)

        return x

    def _layer_padded(self, x):
        return self.layer(x.unpad().flatten(-2, -1))
