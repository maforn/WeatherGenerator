# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
import dataclasses
import math

import torch
import torch.nn as nn
from omegaconf import OmegaConf
from torch.distributed.fsdp import FSDPModule
from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState

from weathergen.common.config import Config
from weathergen.model.attention import (
    MultiCrossAttentionHead,
    MultiCrossAttentionHeadVarlen,
    MultiCrossAttentionHeadVarlenSlicedQ,
    MultiSelfAttentionHead,
    MultiSelfAttentionHeadLocal,
    MultiSelfAttentionHeadVarlen,
)
from weathergen.model.blocks import CrossAttentionBlock, OriginalPredictionBlock, SelfAttentionBlock
from weathergen.model.checkpointing import CheckpointPolicy, maybe_checkpoint
from weathergen.model.embeddings import (
    StreamEmbedLinear,
    StreamEmbedTransformer,
)
from weathergen.model.layers import MLP, KwargLayerNorm
from weathergen.model.utils import ActivationFactory, get_ae_local_max_tokens_per_cell
from weathergen.utils.utils import get_dtype


def checkpoint_layers(
    layers,
    per_block: bool,
    x,
    use_reentrant: bool = False,
    blocks_per_checkpoint: int = 1,
    ckpt_mode=True,
    **kwargs,
):
    """Run ``layers`` with one activation checkpoint per layer or, with ``per_block``, per
    ``blocks_per_checkpoint`` blocks (a block: an attention layer and the layers up to the next
    one): half as many inputs (or fewer) are saved for the backward pass, with the same math.
    ``kwargs`` go to every layer, as in the block loops (layers ignore the ones they don't
    take). ``ckpt_mode`` is the activation_checkpointing mode of the region (true, selective,
    offload, ...; see checkpointing.maybe_checkpoint)."""
    attention = (MultiSelfAttentionHead, MultiSelfAttentionHeadLocal, MultiSelfAttentionHeadVarlen)
    groups: list[list[torch.nn.Module]] = []
    num_blocks = 0
    for layer in layers:
        starts_group = isinstance(layer, attention) and num_blocks % blocks_per_checkpoint == 0
        num_blocks += isinstance(layer, attention)
        if not groups or not per_block or starts_group:
            groups.append([])
        groups[-1].append(layer)
    for group in groups:
        x = maybe_checkpoint(
            ckpt_mode, _run_layers, group, x, use_reentrant=use_reentrant, **kwargs
        )
    return x


def forward_hooks_in_recompute(module: nn.Module) -> None:
    """Call first in a function checkpointed around several FSDP modules that run more than once
    per step (the forecast engine per step, the local engine per chunk). When the backward
    recomputes it, FSDP skips the pre-forward hook (weight all-gather and cast of the inputs to
    the parameter dtype) of the modules that are already in their backward from a later call,
    so they would run on sharded weights or with float32 inputs. Setting them back to idle lets
    the recompute run the hooks as the forward did."""
    if torch._C._current_graph_task_id() == -1:  # not inside a backward pass
        return
    for m in module.modules():
        if isinstance(m, FSDPModule):
            state = m._get_fsdp_state()
            if state._training_state == TrainingState.PRE_BACKWARD:
                state._training_state = TrainingState.IDLE


def _run_layers(layers, x, **kwargs):
    # FSDP gathers a module's weights only for its own backward, so a recompute over several
    # modules has to gather the weights of the others first
    if len(layers) > 1:
        for layer in layers:
            if isinstance(layer, FSDPModule):
                layer.unshard()
    for layer in layers:
        x = layer(x) if isinstance(layer, torch.nn.LayerNorm) else layer(x, **kwargs)
    return x


class EmbeddingEngine(torch.nn.Module):
    name: "EmbeddingEngine"

    def __init__(self, cf: Config, sources_size) -> None:
        """
        Initialize the EmbeddingEngine with the configuration.

        :param cf: Configuration object containing parameters for the engine.
        :param sources_size: List of source sizes for each stream.
        """
        super(EmbeddingEngine, self).__init__()
        self.cf = cf
        self.dtype = get_dtype(self.cf.mixed_precision_dtype)
        self.sources_size = sources_size  # KCT:iss130, what is this?
        self.embeds = torch.nn.ModuleDict()
        self.streams = cf.streams
        ckpt_embed = CheckpointPolicy.from_config(cf).blocks("embedding")

        for i, (stream_name, si) in enumerate(self.streams.items()):
            if si.get("diagnostic", False) or self.sources_size[i] == 0:
                self.embeds[stream_name] = torch.nn.Identity()
                continue

            if si["embed"]["net"] == "transformer":
                self.embeds[stream_name] = StreamEmbedTransformer(
                    mode=self.cf.embed_orientation,
                    num_tokens=si["embed"]["num_tokens"],
                    token_size=si["token_size"],
                    num_channels=self.sources_size[i],
                    dim_embed=si["embed"]["dim_embed"],
                    dim_out=self.cf.ae_local_dim_embed,
                    num_blocks=si["embed"]["num_blocks"],
                    num_heads=si["embed"]["num_heads"],
                    dropout_rate=self.cf.embed_dropout_rate,
                    dropout_final_rate=self.cf.get("embed_final_dropout_rate", 0.1),
                    norm_type=self.cf.norm_type,
                    mlp_type=self.cf.get("mlp_type", "mlp"),
                    use_xsa=self.cf.get("use_xsa", False),
                    unembed_mode=self.cf.embed_unembed_mode,
                    stream_name=stream_name,
                    readout_batched=self.cf.get("embed_readout_batched", False),
                    checkpoint_blocks=ckpt_embed,
                    num_chunks=self.cf.get("embed_num_chunks", 1),
                    checkpoint_chunks=self.cf.get("embed_checkpoint_per_chunk", False),
                )
            elif si["embed"]["net"] == "linear":
                self.embeds[stream_name] = StreamEmbedLinear(
                    self.sources_size[i] * si["token_size"],
                    self.cf.ae_local_dim_embed,
                    stream_name=stream_name,
                    checkpoint_blocks=ckpt_embed,
                )
            else:
                raise ValueError("Unsupported embedding network type")

    def forward(self, batch, pe_embed):
        num_steps_input = batch.get_num_steps()

        # zeros, not empty: if a stream's tokens are ever skipped below, the unwritten rows must
        # not be uninitialized memory (sporadic NaNs); the assert further down catches the skip.
        # The total is known on the host from data prep; reading it from the device lens
        # (.item()) would force a host-device sync.
        num_tokens = batch.num_tokens
        if num_tokens is None:
            num_tokens = int(batch.tokens_lens.sum())
        tokens_all = torch.zeros(
            (num_tokens, self.cf.ae_local_dim_embed), dtype=self.dtype, device=batch.get_device()
        )

        # iterate over all streams
        x_embeds = []
        for stream_name in self.streams.keys():
            if type(self.embeds[stream_name]) is torch.nn.Identity:
                continue

            # collect all source tokens from all input_steps and all samples in the batch
            sdata = []
            for istep in range(num_steps_input):
                for sample in batch.get_samples():
                    sdata += [sample.streams_data[stream_name].source_tokens_cells[istep]]

            if all(s is None for s in sdata):
                continue

            # with source_tokens_on_cpu the tokens are copied to the GPU here, also in the
            # recompute of the encoder's checkpoint around this engine, so no copy is kept
            sdata = torch.cat([s.to(tokens_all.device, non_blocking=True) for s in sdata])
            sdata = sdata.to(tokens_all.dtype)
            # skip empty stream
            if sdata.numel() == 0:
                continue

            # embedding from physical space to per patch latent representation
            x_embeds += [self.embeds[stream_name](sdata).flatten(0, 1)]

        num_tokens_embedded = sum(x.shape[0] for x in x_embeds)
        assert num_tokens_embedded == num_tokens, (
            f"Embedded tokens ({num_tokens_embedded}) do not cover the token buffer "
            f"({num_tokens}): a stream counted in batch.tokens_lens was skipped during "
            "embedding (e.g. Identity embed for a diagnostic stream). Its rows would be "
            "zero-filled and the per-cell token counts misaligned."
        )

        if x_embeds == []:
            # if all streams are empty, return empty tensor with correct shape and dtype
            return tokens_all

        # switch from stream to cell-based ordering and apply per cell positional encoding

        # pe_idxs indexes pe_embed with per (step, sample, cell) token counts, so those must
        # not exceed the pe_embed table size (an out-of-range index would only be an async
        # device-side assert on CUDA). Checked on the host-side max from data prep, which
        # avoids the device sync of reading tokens_lens; a hard check, so it holds under -O.
        max_tokens = get_ae_local_max_tokens_per_cell(self.cf)
        max_tokens_per_cell = batch.max_tokens_per_cell
        if max_tokens_per_cell is None:
            max_tokens_per_cell = int(batch.tokens_lens.sum(2).max())
        if max_tokens_per_cell > max_tokens:
            raise ValueError(
                f"Max number of tokens per cell ({max_tokens_per_cell}) exceeds the positional"
                f" encoding table size ({max_tokens})."
                " Increase ae_local_max_tokens_per_cell in config."
            )

        if batch.tokens_lens.shape[2] == 1:
            # trivial with one stream
            tokens_all = torch.cat(x_embeds)

        else:
            scatter_idxs = self.get_scatter_idxs_vectorized(batch, num_tokens)

            # actual scatter operation and apply per cell positional encoding
            if self.cf.get("embed_index_copy", False):
                # same result with the 1D row index but without repeating
                tokens_all.index_copy_(0, scatter_idxs, torch.cat(x_embeds))
            else:
                # original path (default)
                scatter_idxs = scatter_idxs.unsqueeze(1).repeat((1, self.cf.ae_local_dim_embed))
                tokens_all.scatter_(0, scatter_idxs, torch.cat(x_embeds))

        pe_idxs = self.get_pe_idxs_vectorized(batch, num_tokens)
        tokens_all = tokens_all + pe_embed[pe_idxs]

        return tokens_all

    def get_pe_idxs_vectorized(self, batch, num_tokens):
        """
        Compute per cell indices into positional encoding

        num_tokens is the total token count, known on the host; with it all output shapes
        are static, so no device value is read (boolean-mask indexing or a tensor-valued
        arange bound would force a host-device sync).
        """

        tok_counts = batch.tokens_lens.permute([2, 0, 1, 3]).sum(0).flatten()
        csum = tok_counts.cumsum(0)
        token_idxs = torch.arange(num_tokens, device=tok_counts.device)
        # per-token cell (segment) id; right=True skips empty cells
        seg_idxs = torch.searchsorted(csum, token_idxs, right=True)
        # position of each token within its cell
        pe_idxs = token_idxs - (csum - tok_counts)[seg_idxs]

        return pe_idxs

    def get_scatter_idxs(self, batch):
        """
        Compute reordering index so that tokens from different streams but same cell are
        continguous

        Simple version (reference implementation)
        """

        dev = batch.get_device()
        # batch.tokens_lens : (num_steps_input, num_samples, num_streams, num_cells)
        # flatten leasds to streams x tokens per cell (across all cells for input steps and samples)
        tok_counts = batch.tokens_lens.permute([2, 0, 1, 3]).flatten(1, -1)

        scatter_idxs = []
        for i in range(len(tok_counts)):
            for j in range(tok_counts.shape[1]):
                if tok_counts[i, j] == 0:
                    continue
                # offset from preceding cells
                offset = tok_counts[:, :j].flatten().sum()
                # offset from preceding streams in cells
                offset += tok_counts[:i, j].sum()
                # scatter idxs is offset and idxs for all tokens in cell for current stream
                scatter_idxs += [offset[i, j] + torch.arange(tok_counts[i, j], device=dev)]

        scatter_idxs = torch.cat(scatter_idxs).to(torch.int64)

        return scatter_idxs

    def get_scatter_idxs_vectorized(self, batch, num_tokens):
        """
        Compute reordering index so that tokens from different streams but same cell are
        continguous

        Vectorized version

        num_tokens is the total token count, known on the host; with it all output shapes
        are static, so no device value is read (boolean-mask indexing or a tensor-valued
        arange bound would force a host-device sync).
        """

        streams_active = [
            i
            for i, stream_name in enumerate(self.streams.keys())
            if type(self.embeds[stream_name]) is not torch.nn.Identity
        ]

        dev = batch.get_device()
        # batch.tokens_lens : (num_steps_input, num_samples, num_streams, num_cells)
        # flatten leasds to streams x tokens per cell (across all cells for input steps and samples)
        # indexing with the python list is a (synchronizing) host-to-device copy of the list,
        # so it is skipped when all streams are embedded
        tokens_lens = batch.tokens_lens
        if len(streams_active) < tokens_lens.shape[2]:
            tokens_lens = tokens_lens[:, :, streams_active]
        tok_counts = tokens_lens.permute([2, 0, 1, 3]).flatten(1, -1)

        # partial sums for per cell offsets (destination base per (stream, cell) segment)
        pad = torch.zeros((1, tok_counts.shape[1]), dtype=torch.int64, device=dev)
        offset = torch.cat([pad, tok_counts.cumsum(0)])[:-1]
        offset[:, 1:] += tok_counts.sum(0).cumsum(0)[:-1]

        # per-token segment id and position within its segment, in the stream-major
        # source order of the concatenated embeddings
        counts = tok_counts.flatten().to(torch.int64)
        csum = counts.cumsum(0)
        token_idxs = torch.arange(num_tokens, device=dev)
        seg_idxs = torch.searchsorted(csum, token_idxs, right=True)
        scatter_idxs = offset.flatten()[seg_idxs] + (token_idxs - (csum - counts)[seg_idxs])

        return scatter_idxs


class LocalAssimilationEngine(torch.nn.Module):
    name: "LocalAssimilationEngine"

    def __init__(self, cf: Config) -> None:
        """
        Initialize the LocalAssimilationEngine with the configuration.

        :param cf: Configuration object containing parameters for the engine.
        """
        super(LocalAssimilationEngine, self).__init__()
        self.cf = cf
        self.ckpt_blocks = CheckpointPolicy.from_config(cf).blocks("local_assimilation")
        # static upper bound on tokens per cell, enforced upstream in EmbeddingEngine;
        # fallback for the varlen attention max_seqlen when no per-batch value is passed
        self.max_seqlen = get_ae_local_max_tokens_per_cell(cf)
        self.ae_local_blocks = torch.nn.ModuleList()

        for _ in range(self.cf.ae_local_num_blocks):
            self.ae_local_blocks.append(
                MultiSelfAttentionHeadVarlen(
                    self.cf.ae_local_dim_embed,
                    num_heads=self.cf.ae_local_num_heads,
                    dropout_rate=self.cf.ae_local_dropout_rate,
                    with_qk_lnorm=self.cf.ae_local_with_qk_lnorm,
                    with_flash=self.cf.with_flash_attention,
                    use_xsa=self.cf.get("use_xsa", False),
                    norm_type=self.cf.norm_type,
                    qk_norm_type=self.cf.get("qk_norm_type", self.cf.norm_type),
                    norm_eps=self.cf.norm_eps,
                    attention_dtype=get_dtype(self.cf.attention_dtype),
                )
            )
            self.ae_local_blocks.append(
                MLP(
                    self.cf.ae_local_dim_embed,
                    self.cf.ae_local_dim_embed,
                    with_residual=True,
                    dropout_rate=self.cf.ae_local_dropout_rate,
                    mlp_type=self.cf.get("mlp_type", "mlp"),
                    norm_type=self.cf.norm_type,
                    norm_eps=self.cf.mlp_norm_eps,
                )
            )

    def forward(self, tokens_c, cell_lens_c, use_reentrant, max_seqlen: int | None = None):
        # max_seqlen: host-side upper bound for the per-cell lens in cell_lens_c (e.g. the
        # exact per-batch max computed on CPU at data prep); defaults to the config bound
        if max_seqlen is None:
            max_seqlen = self.max_seqlen
        if self.cf.get("checkpoint_per_block", False) and self.ckpt_blocks:
            # checkpoint_per_block: one checkpoint per attention+MLP block (mode as in
            # activation_checkpointing.blocks.local_assimilation) instead of one per layer
            return checkpoint_layers(
                self.ae_local_blocks,
                True,
                tokens_c,
                use_reentrant,
                ckpt_mode=self.ckpt_blocks,
                x_lens=cell_lens_c,
                max_x_len=max_seqlen,
            )
        for block in self.ae_local_blocks:
            tokens_c = maybe_checkpoint(
                self.ckpt_blocks,
                block,
                tokens_c,
                x_lens=cell_lens_c,
                max_x_len=max_seqlen,
                use_reentrant=use_reentrant,
            )
        return tokens_c


class Local2GlobalAssimilationEngine(torch.nn.Module):
    name: "Local2GlobalAssimilationEngine"

    def __init__(self, cf: Config) -> None:
        """
        Initialize the Local2GlobalAssimilationEngine with the configuration.

        :param cf: Configuration object containing parameters for the engine.
        """
        super(Local2GlobalAssimilationEngine, self).__init__()
        self.cf = cf
        self.ckpt_blocks = CheckpointPolicy.from_config(cf).blocks("local2global")
        # static upper bound on tokens per cell (kv side), enforced upstream in
        # EmbeddingEngine; fallback for max_seqlen when no per-batch value is passed
        self.max_kv_seqlen = get_ae_local_max_tokens_per_cell(cf)
        self.ae_adapter = torch.nn.ModuleList()

        self.ae_adapter.append(
            MultiCrossAttentionHeadVarlenSlicedQ(
                self.cf.ae_global_dim_embed,
                self.cf.ae_local_dim_embed,
                num_slices_q=self.cf.ae_local_num_queries,
                dim_head_proj=self.cf.ae_adapter_embed,
                num_heads=self.cf.ae_adapter_num_heads,
                with_residual=self.cf.ae_adapter_with_residual,
                with_qk_lnorm=self.cf.ae_adapter_with_qk_lnorm,
                dropout_rate=self.cf.ae_adapter_dropout_rate,
                with_flash=self.cf.with_flash_attention,
                norm_type=self.cf.norm_type,
                qk_norm_type=self.cf.get("qk_norm_type", self.cf.norm_type),
                norm_eps=self.cf.norm_eps,
                attention_dtype=get_dtype(self.cf.attention_dtype),
            )
        )

        ae_adapter_num_blocks = cf.get("ae_adapter_num_blocks", 2)
        for _ in range(ae_adapter_num_blocks - 1):
            self.ae_adapter.append(
                MLP(
                    self.cf.ae_global_dim_embed,
                    self.cf.ae_global_dim_embed,
                    with_residual=True,
                    dropout_rate=self.cf.ae_adapter_dropout_rate,
                    mlp_type=self.cf.get("mlp_type", "mlp"),
                    norm_type=self.cf.norm_type,
                    norm_eps=self.cf.mlp_norm_eps,
                )
            )
            self.ae_adapter.append(
                MultiCrossAttentionHeadVarlenSlicedQ(
                    self.cf.ae_global_dim_embed,
                    self.cf.ae_local_dim_embed,
                    num_slices_q=self.cf.ae_local_num_queries,
                    dim_head_proj=self.cf.ae_adapter_embed,
                    num_heads=self.cf.ae_adapter_num_heads,
                    with_residual=self.cf.ae_adapter_with_residual,
                    with_qk_lnorm=self.cf.ae_adapter_with_qk_lnorm,
                    dropout_rate=self.cf.ae_adapter_dropout_rate,
                    with_flash=self.cf.with_flash_attention,
                    norm_type=self.cf.norm_type,
                    qk_norm_type=self.cf.get("qk_norm_type", self.cf.norm_type),
                    norm_eps=self.cf.norm_eps,
                    attention_dtype=get_dtype(self.cf.attention_dtype),
                )
            )

    def forward(
        self,
        tokens_c,
        tokens_global_c,
        q_cells_lens_c,
        cell_lens_c,
        max_kv_seqlen: int | None = None,
    ):
        # max_kv_seqlen: host-side upper bound for the per-cell lens in cell_lens_c (e.g. the
        # exact per-batch max computed on CPU at data prep); defaults to the config bound
        if max_kv_seqlen is None:
            max_kv_seqlen = self.max_kv_seqlen
        for block in self.ae_adapter:
            # q_cells_lens is all-ones (one query token per cell sequence, see
            # ModelParams.q_cells_lens), so the max query seqlen is exactly 1
            tokens_global_c = maybe_checkpoint(
                self.ckpt_blocks,
                block,
                tokens_global_c,
                x_kv=tokens_c,
                x_q_lens=q_cells_lens_c,
                x_kv_lens=cell_lens_c,
                max_q_len=1,
                max_kv_len=max_kv_seqlen,
                use_reentrant=False,
            )
        return tokens_global_c


class Local2GlobalSumEngine(torch.nn.Module):
    """Alternative to Local2GlobalAssimilationEngine.

    Instead of cross-attention (Q=learnable query, KV=local tokens), this engine
    sums local tokens per cell and projects to global dim. Masked cells are filled
    externally by the encoder using the learnable query + pe_global (unchanged).

    Forward signature matches Local2GlobalAssimilationEngine; tokens_global_c and
    q_cells_lens_c are unused (masked-cell filling happens in the encoder).
    """

    name: "Local2GlobalSumEngine"

    def __init__(self, cf: Config) -> None:
        super(Local2GlobalSumEngine, self).__init__()
        self.cf = cf
        self.proj = torch.nn.Linear(cf.ae_local_dim_embed, cf.ae_global_dim_embed, bias=False)
        ae_adapter_num_blocks = cf.get("ae_adapter_num_blocks", 2)
        self.mlp_blocks = torch.nn.ModuleList()
        for _ in range(ae_adapter_num_blocks - 1):
            self.mlp_blocks.append(
                MLP(
                    cf.ae_global_dim_embed,
                    cf.ae_global_dim_embed,
                    with_residual=True,
                    dropout_rate=cf.ae_adapter_dropout_rate,
                    norm_type=cf.norm_type,
                    norm_eps=cf.mlp_norm_eps,
                )
            )

    def forward(
        self,
        tokens_c,
        tokens_global_c,
        q_cells_lens_c,
        cell_lens_c,
        max_kv_seqlen: int | None = None,
    ):
        # max_kv_seqlen:   unused, accepted for signature parity with the cross-attention
        #                  adapter (no varlen attention here)
        # tokens_c:        (total_local_tokens, local_dim)
        # tokens_global_c: (num_unmasked_cells, num_queries, global_dim) — unused
        # cell_lens_c:     (num_unmasked_cells + 1,) with 0 at index 0
        num_cells = cell_lens_c.shape[0] - 1
        cell_counts = cell_lens_c[1:]

        # scatter-sum local tokens into per-cell summaries
        cell_idx = torch.repeat_interleave(
            torch.arange(num_cells, device=tokens_c.device, dtype=torch.long), cell_counts
        )
        cell_sums = torch.zeros(
            num_cells, tokens_c.shape[-1], device=tokens_c.device, dtype=tokens_c.dtype
        )
        cell_sums.scatter_add_(0, cell_idx.unsqueeze(1).expand_as(tokens_c), tokens_c)

        # project to global dim and match (num_cells, num_queries, global_dim)
        num_queries = tokens_global_c.shape[1]
        out = self.proj(cell_sums).unsqueeze(1).expand(-1, num_queries, -1)

        for blk in self.mlp_blocks:
            out = blk(out)

        return out


class QueryAggregationEngine(torch.nn.Module):
    name: "QueryAggregationEngine"

    def __init__(self, cf: Config, num_healpix_cells: int) -> None:
        """
        Initialize the QueryAggregationEngine with the configuration.

        This engine is used for aggregating information from all query tokens coming
        from healpix cells, that are not masked.

        :param cf: Configuration object containing parameters for the engine.
        :param num_healpix_cells: Number of healpix cells used for local queries.
        """
        super(QueryAggregationEngine, self).__init__()
        self.cf = cf
        self.ckpt_blocks = CheckpointPolicy.from_config(cf).blocks("aggregation")
        self.num_healpix_cells = num_healpix_cells
        # per-sample sequence = unmasked cells + class/register tokens; the cell count is
        # statically bounded, so this is a valid fallback for the varlen attention
        # max_seqlen when no (tighter) per-batch value is passed
        self.max_seqlen = num_healpix_cells + cf.num_class_tokens + cf.num_register_tokens

        self.ae_aggregation_blocks = torch.nn.ModuleList()

        global_rate = int(1 / self.cf.ae_aggregation_att_dense_rate)
        for i in range(self.cf.ae_aggregation_num_blocks):
            ## Alternate between local and global attention
            #  as controlled by cf.ae_dense_local_att_dense_rate
            # Last block is always global attention
            if i % global_rate == 0 or i + 1 == self.cf.ae_aggregation_num_blocks:
                self.ae_aggregation_blocks.append(
                    MultiSelfAttentionHeadVarlen(
                        self.cf.ae_global_dim_embed,
                        num_heads=self.cf.ae_aggregation_num_heads,
                        dropout_rate=self.cf.ae_aggregation_dropout_rate,
                        with_qk_lnorm=self.cf.ae_aggregation_with_qk_lnorm,
                        with_flash=self.cf.with_flash_attention,
                        use_xsa=self.cf.get("use_xsa", False),
                        norm_type=self.cf.norm_type,
                        qk_norm_type=self.cf.get("qk_norm_type", self.cf.norm_type),
                        norm_eps=self.cf.norm_eps,
                        attention_dtype=get_dtype(self.cf.attention_dtype),
                        with_2d_rope=self.cf.get("rope_2D", False),
                    )
                )
            else:
                assert False, "Incompatible with batchsize > 1 here"
                self.ae_aggregation_blocks.append(
                    MultiSelfAttentionHeadLocal(
                        self.cf.ae_global_dim_embed,
                        num_heads=self.cf.ae_aggregation_num_heads,
                        qkv_len=self.num_healpix_cells * self.cf.ae_local_num_queries,
                        block_factor=self.cf.ae_aggregation_block_factor,
                        dropout_rate=self.cf.ae_aggregation_dropout_rate,
                        with_qk_lnorm=self.cf.ae_aggregation_with_qk_lnorm,
                        with_flash=self.cf.with_flash_attention,
                        use_xsa=self.cf.get("use_xsa", False),
                        norm_type=self.cf.norm_type,
                        qk_norm_type=self.cf.get("qk_norm_type", self.cf.norm_type),
                        norm_eps=self.cf.norm_eps,
                        attention_dtype=get_dtype(self.cf.attention_dtype),
                    )
                )
            # MLP block
            self.ae_aggregation_blocks.append(
                MLP(
                    self.cf.ae_global_dim_embed,
                    self.cf.ae_global_dim_embed,
                    with_residual=True,
                    dropout_rate=self.cf.ae_aggregation_dropout_rate,
                    hidden_factor=self.cf.ae_aggregation_mlp_hidden_factor,
                    mlp_type=self.cf.get("mlp_type", "mlp"),
                    norm_type=self.cf.norm_type,
                    norm_eps=self.cf.mlp_norm_eps,
                )
            )

    def forward(
        self, tokens, batch_lens, use_reentrant, coords=None, max_seqlen: int | None = None
    ):
        # max_seqlen: host-side upper bound for the per-sample lens in batch_lens (e.g. the
        # exact per-batch max computed on CPU at data prep); defaults to the static bound
        if max_seqlen is None:
            max_seqlen = self.max_seqlen
        for block in self.ae_aggregation_blocks:
            tokens = maybe_checkpoint(
                self.ckpt_blocks,
                block,
                tokens,
                x_lens=batch_lens,
                coords=coords,
                max_x_len=max_seqlen,
                use_reentrant=False,
            )
        return tokens


class GlobalAssimilationEngine(torch.nn.Module):
    name: "GlobalAssimilationEngine"

    def __init__(
        self, cf: Config, num_healpix_cells: int, tap_global_layers: set[int] | None = None
    ) -> None:
        """
        Initialize the GlobalAssimilationEngine with the configuration.

        :param cf: Configuration object containing parameters for the engine.
        :param num_healpix_cells: Number of healpix cells used for local queries.
        :param tap_global_layers: Logical layer indices at which to collect intermediate
            representations for deep self-supervision. None means disabled.
        """
        super(GlobalAssimilationEngine, self).__init__()
        self.cf = cf
        self.ckpt_blocks = CheckpointPolicy.from_config(cf).blocks("global_assimilation")
        self.num_healpix_cells = num_healpix_cells
        self.tap_global_layers = tap_global_layers

        self.ae_global_blocks = torch.nn.ModuleList()

        global_rate = int(1 / self.cf.ae_global_att_dense_rate)
        for i in range(self.cf.ae_global_num_blocks):
            ## Alternate between local and global attention
            #  as controlled by cf.ae_global_att_dense_rate
            # Last block is always global attention
            if i % global_rate == 0 or i + 1 == self.cf.ae_global_num_blocks:
                self.ae_global_blocks.append(
                    MultiSelfAttentionHead(
                        self.cf.ae_global_dim_embed,
                        num_heads=self.cf.ae_global_num_heads,
                        dropout_rate=self.cf.ae_global_dropout_rate,
                        with_qk_lnorm=self.cf.ae_global_with_qk_lnorm,
                        with_flash=self.cf.with_flash_attention,
                        use_xsa=self.cf.get("use_xsa", False),
                        norm_type=self.cf.norm_type,
                        qk_norm_type=self.cf.get("qk_norm_type", self.cf.norm_type),
                        norm_eps=self.cf.norm_eps,
                        attention_dtype=get_dtype(self.cf.attention_dtype),
                        with_2d_rope=self.cf.get("rope_2D", False),
                    )
                )
            else:
                self.ae_global_blocks.append(
                    MultiSelfAttentionHeadLocal(
                        self.cf.ae_global_dim_embed,
                        num_heads=self.cf.ae_global_num_heads,
                        qkv_len=self.num_healpix_cells * self.cf.ae_local_num_queries,
                        block_factor=self.cf.ae_global_block_factor,
                        dropout_rate=self.cf.ae_global_dropout_rate,
                        with_qk_lnorm=self.cf.ae_global_with_qk_lnorm,
                        with_flash=self.cf.with_flash_attention,
                        use_xsa=self.cf.get("use_xsa", False),
                        norm_type=self.cf.norm_type,
                        qk_norm_type=self.cf.get("qk_norm_type", self.cf.norm_type),
                        norm_eps=self.cf.norm_eps,
                        attention_dtype=get_dtype(self.cf.attention_dtype),
                        with_2d_rope=self.cf.get("rope_2D", False),
                    )
                )
            # MLP block
            self.ae_global_blocks.append(
                MLP(
                    self.cf.ae_global_dim_embed,
                    self.cf.ae_global_dim_embed,
                    with_residual=True,
                    dropout_rate=self.cf.ae_global_dropout_rate,
                    hidden_factor=self.cf.ae_global_mlp_hidden_factor,
                    mlp_type=self.cf.get("mlp_type", "mlp"),
                    norm_type=self.cf.norm_type,
                    norm_eps=self.cf.mlp_norm_eps,
                )
            )
        if self.cf.get("ae_global_trailing_layer_norm", False):
            self.ae_global_blocks.append(
                KwargLayerNorm(self.cf.ae_global_dim_embed, elementwise_affine=False)
            )

    def forward(self, tokens, coords=None):
        intermediates: list[torch.Tensor] = []
        logical_layer = 0
        for block in self.ae_global_blocks:
            tokens = maybe_checkpoint(
                self.ckpt_blocks, block, tokens, coords=coords, use_reentrant=False
            )
            if isinstance(block, MLP):
                if self.tap_global_layers and logical_layer in self.tap_global_layers:
                    intermediates.append(tokens)
                logical_layer += 1
        return tokens, intermediates


class IdentityEngine(torch.nn.Module):
    """Identity engine that passes tokens through unchanged."""

    def __init__(self):
        super().__init__()
        self.fe_blocks = torch.nn.ModuleList()

    def forward(self, tokens, *args, **kwargs):
        return tokens


class ForecastingEngine(torch.nn.Module):
    name: "ForecastingEngine"

    def __init__(self, cf: Config, mode_cfg, num_healpix_cells: int, dim_aux: int = None) -> None:
        """
        Initialize the ForecastingEngine with the configuration.

        :param cf: Configuration object containing parameters for the engine.
        :param num_healpix_cells: Number of healpix cells used for local queries.
        """
        super(ForecastingEngine, self).__init__()
        self.cf = cf
        self.ckpt_blocks = CheckpointPolicy.from_config(cf).blocks("forecasting")
        self.num_healpix_cells = num_healpix_cells
        self.fe_blocks = torch.nn.ModuleList()

        diff_cf = self.cf.get("diffusion", {})
        # local import: avoids a module-level cycle (diffusion.py imports ForecastingEngine)
        from weathergen.model.diffusion import DiffusionForecastConditioning

        self.conditioning = DiffusionForecastConditioning(diff_cf.get("conditioning_type"))
        _concat_hd = self.conditioning == "concatenate_hiddendim"
        _diffusion_latent_dim = diff_cf.get("latent_dim") or self.cf.ae_global_dim_embed
        _inner_dim = 2 * _diffusion_latent_dim if _concat_hd else _diffusion_latent_dim

        global_rate = int(1 / self.cf.forecast_att_dense_rate)
        if mode_cfg.get("forecast", {}).get("policy") is not None:
            for i in range(self.cf.fe_num_blocks):
                # Alternate between global and local attention
                if (i % global_rate == 0) or i + 1 == self.cf.fe_num_blocks:
                    self.fe_blocks.append(
                        MultiSelfAttentionHead(
                            _inner_dim,
                            num_heads=self.cf.fe_num_heads,
                            dropout_rate=self.cf.fe_dropout_rate,
                            with_qk_lnorm=self.cf.fe_with_qk_lnorm,
                            with_flash=self.cf.with_flash_attention,
                            use_xsa=self.cf.get("use_xsa", False),
                            norm_type=self.cf.norm_type,
                            qk_norm_type=self.cf.get("qk_norm_type", self.cf.norm_type),
                            dim_aux=dim_aux,
                            norm_eps=self.cf.norm_eps,
                            attention_dtype=get_dtype(self.cf.attention_dtype),
                            with_2d_rope=self.cf.get("rope_2D", False),
                            is_dit=diff_cf.get("enabled", False),
                            dit_is_cond=self.conditioning == "ada_ln",
                        )
                    )
                else:
                    self.fe_blocks.append(
                        MultiSelfAttentionHeadLocal(
                            _inner_dim,
                            num_heads=self.cf.fe_num_heads,
                            qkv_len=self.num_healpix_cells * self.cf.ae_local_num_queries,
                            block_factor=self.cf.ae_global_block_factor,
                            dropout_rate=self.cf.fe_dropout_rate,
                            with_qk_lnorm=self.cf.fe_with_qk_lnorm,
                            with_flash=self.cf.with_flash_attention,
                            use_xsa=self.cf.get("use_xsa", False),
                            norm_type=self.cf.norm_type,
                            qk_norm_type=self.cf.get("qk_norm_type", self.cf.norm_type),
                            dim_aux=dim_aux,
                            norm_eps=self.cf.norm_eps,
                            attention_dtype=get_dtype(self.cf.attention_dtype),
                            with_2d_rope=self.cf.get("rope_2D", False),
                            is_dit=diff_cf.get("enabled", False),
                            dit_is_cond=self.conditioning == "ada_ln",
                        )
                    )
                # Add cross-attention block for cross_attn (Q=noised tokens, KV=enc(X_t)) and
                # cross_attn_rev (Q=enc(X_t), KV=noised tokens) conditioning
                if self.conditioning in ("cross_attn", "cross_attn_rev"):
                    self.fe_blocks.append(
                        MultiCrossAttentionHead(
                            dim_embed_q=_diffusion_latent_dim,
                            dim_embed_kv=_diffusion_latent_dim,
                            num_heads=self.cf.fe_num_heads,
                            dropout_rate=self.cf.fe_dropout_rate,
                            with_residual=True,
                            with_qk_lnorm=self.cf.fe_with_qk_lnorm,
                            with_flash=self.cf.with_flash_attention,
                            norm_type=self.cf.norm_type,
                            qk_norm_type=self.cf.get("qk_norm_type", self.cf.norm_type),
                            norm_eps=self.cf.norm_eps,
                            attention_dtype=get_dtype(self.cf.attention_dtype),
                            is_dit=diff_cf.get("enabled", False),
                        )
                    )
                # Add MLP block
                self.fe_blocks.append(
                    MLP(
                        _inner_dim,
                        _inner_dim,
                        num_layers=2,
                        with_residual=True,
                        dropout_rate=self.cf.fe_dropout_rate,
                        mlp_type=self.cf.get("mlp_type", "mlp"),
                        norm_type=self.cf.norm_type,
                        dim_aux=dim_aux,
                        norm_eps=self.cf.mlp_norm_eps,
                        is_dit=diff_cf.get("enabled", False),
                        dit_is_cond=self.conditioning == "ada_ln",
                    )
                )
                # Optionally, add LayerNorm after i-th layer
                if i in self.cf.get("fe_layer_norm_after_blocks", []):
                    self.fe_blocks.append(KwargLayerNorm(_inner_dim, elementwise_affine=False))

        def init_weights_final(m):
            if isinstance(m, torch.nn.Linear):
                torch.nn.init.normal_(m.weight, mean=0, std=0.001)
                if m.bias is not None:
                    torch.nn.init.normal_(m.bias, mean=0, std=0.001)

        for block in self.fe_blocks:
            block.apply(init_weights_final)

        # For concatenate_hiddendim: project 2D -> D after the full forward pass
        self.out_proj = (
            torch.nn.Linear(_inner_dim, _diffusion_latent_dim, bias=False) if _concat_hd else None
        )

    def forward(
        self,
        tokens: torch.Tensor,
        fstep: int,
        meta_info: dict | None = None,
        noise_emb: torch.Tensor = None,
        conditioning: torch.Tensor = None,
        coords: torch.Tensor = None,
    ) -> torch.Tensor:
        # aux_info is forecast step, if not disabled with cf.forecast_with_step_conditioning
        # aux_info = torch.tensor([fstep], dtype=torch.float32, device="cuda")
        if self.training:
            # Impute noise to the latent state
            noise_std = self.cf.get("fe_impute_latent_noise_std", 0.0)
            if noise_std > 0.0:
                tokens = tokens + torch.randn_like(tokens) * torch.norm(tokens) * noise_std

        # predict residual to last time step if requested
        forecast_residual = self.cf.get("forecast_residual", False)
        if forecast_residual:
            tokens_in = tokens

        diff_cf = self.cf.get("diffusion", {})
        if diff_cf.get("enabled", False):
            assert noise_emb is not None, (
                "noise_emb must be provided for diffusion model conditioning"
            )
            self.conditioning.validate(conditioning)
            for block in self.fe_blocks:
                if isinstance(block, MultiCrossAttentionHead):
                    x_q, x_kv = (
                        (conditioning, tokens)
                        if self.conditioning == "cross_attn_rev"
                        else (tokens, conditioning)
                    )
                    tokens = maybe_checkpoint(
                        self.ckpt_blocks,
                        block,
                        x_q=x_q,
                        x_kv=x_kv,
                        emb=noise_emb,
                        use_reentrant=False,
                    )
                else:
                    # additive conditioning is re-added at every block (but not a plain norm
                    # layer, see fe_layer_norm_after_blocks), not just once.
                    if self.conditioning == "additive" and not isinstance(block, KwargLayerNorm):
                        tokens = tokens + conditioning
                    ada_ln_aux = conditioning if self.conditioning == "ada_ln" else None
                    tokens = maybe_checkpoint(
                        self.ckpt_blocks,
                        block,
                        tokens,
                        coords=coords,
                        emb=noise_emb,
                        ada_ln_aux=ada_ln_aux,
                        use_reentrant=False,
                    )
        else:
            if self.cf.get("checkpoint_per_block", False) and self.ckpt_blocks:
                # checkpoint_per_block / fe_blocks_per_checkpoint: group blocks per checkpoint
                tokens = checkpoint_layers(
                    self.fe_blocks,
                    True,
                    tokens,
                    blocks_per_checkpoint=self.cf.get("fe_blocks_per_checkpoint", 1),
                    ckpt_mode=self.ckpt_blocks,
                    coords=coords,
                    ada_ln_aux=conditioning,
                )
            else:
                for block in self.fe_blocks:
                    # conditioning is the ungated AdaLN aux signal (always None today, since
                    # dim_aux is only set for the diffusion "ada_ln" conditioning type above).
                    tokens = maybe_checkpoint(
                        self.ckpt_blocks,
                        block,
                        tokens,
                        coords=coords,
                        ada_ln_aux=conditioning,
                        use_reentrant=False,
                    )

        if self.out_proj is not None:
            # tokens = self.out_proj(tokens)  # (B, H, 2D) -> (B, H, D)
            tokens = maybe_checkpoint(self.ckpt_blocks, self.out_proj, tokens, use_reentrant=False)

        return tokens if not forecast_residual else (tokens_in + tokens)


class EnsPredictionHead(torch.nn.Module):
    def __init__(
        self,
        dim_embed,
        dim_out,
        ens_num_layers,
        ens_size,
        stream_name: str,
        norm_type="LayerNorm",
        hidden_factor=2,
        final_activation: None | str = None,
    ):
        """Constructor"""

        super(EnsPredictionHead, self).__init__()

        self.name = f"EnsPredictionHead_{stream_name}"

        dim_internal = dim_embed * hidden_factor
        # norm = torch.nn.LayerNorm if norm_type == "LayerNorm" else RMSNorm
        enl = ens_num_layers

        self.pred_heads = torch.nn.ModuleList()
        for i in range(ens_size):
            self.pred_heads.append(torch.nn.ModuleList())

            # self.pred_heads[-1].append( norm( dim_embed))
            self.pred_heads[-1].append(
                torch.nn.Linear(dim_embed, dim_out if enl == 1 else dim_internal)
            )

            for i in range(ens_num_layers - 1):
                self.pred_heads[-1].append(torch.nn.GELU())
                self.pred_heads[-1].append(
                    torch.nn.Linear(dim_internal, dim_out if enl - 2 == i else dim_internal)
                )

            # Add optional final non-linear activation
            if final_activation is not None and enl >= 1:
                fal = ActivationFactory.get(final_activation)
                self.pred_heads[-1].append(fal)

    #########################################
    def forward(self, toks):
        preds = []
        for pred_head in self.pred_heads:
            cpred = toks
            for block in pred_head:
                cpred = block(cpred)
            preds.append(cpred)
        preds = torch.stack(preds, 0)

        return preds


class TargetPredictionEngineClassic(nn.Module):
    def __init__(
        self,
        cf,
        dims_embed,
        dim_coord_in,
        tr_dim_head_proj,
        tr_mlp_hidden_factor,
        tr_mlp_type,
        softcap,
        stream_config: dict,
    ):
        """
        Initialize the TargetPredictionEngine with the configuration.

        :param cf: Configuration object containing parameters for the engine.
        :param dims_embed: List of embedding dimensions for each layer.
        :param dim_coord_in: Input dimension for coordinates.
        :param tr_dim_head_proj: Dimension for head projection.
        :param tr_mlp_hidden_factor: Hidden factor for the MLP layers.
        :param softcap: Softcap value for the attention layers.
        """
        super(TargetPredictionEngineClassic, self).__init__()
        self.name = f"TargetPredictionEngine_{stream_config['name']}"

        self.cf = cf
        self.ckpt_blocks = CheckpointPolicy.from_config(cf).blocks("prediction")
        self.dims_embed = dims_embed
        self.dim_coord_in = dim_coord_in
        self.tr_dim_head_proj = tr_dim_head_proj
        self.tr_mlp_hidden_factor = tr_mlp_hidden_factor
        self.tr_mlp_type = tr_mlp_type
        self.softcap = softcap
        self.tte = torch.nn.ModuleList()
        pred_dropout_rate = cf.get("pred_dropout_rate", 0.1)

        for i in range(len(self.dims_embed) - 1):
            # Multi-Cross Attention Head
            self.tte.append(
                MultiCrossAttentionHeadVarlen(
                    dim_embed_q=self.dims_embed[i],
                    dim_embed_kv=self.cf.ae_global_dim_embed,
                    num_heads=stream_config["target_readout"]["num_heads"],
                    dim_head_proj=self.tr_dim_head_proj,
                    with_residual=True,
                    with_qk_lnorm=True,
                    dropout_rate=pred_dropout_rate,  # Assuming dropout_rate is 0.1
                    with_flash=self.cf.with_flash_attention,
                    norm_type=self.cf.norm_type,
                    qk_norm_type=self.cf.get("qk_norm_type", self.cf.norm_type),
                    softcap=self.softcap,
                    dim_aux=self.dim_coord_in,
                    norm_eps=self.cf.norm_eps,
                    attention_dtype=get_dtype(self.cf.attention_dtype),
                )
            )

            # Optional Self-Attention Head
            if self.cf.pred_self_attention:
                self.tte.append(
                    MultiSelfAttentionHeadVarlen(
                        dim_embed=self.dims_embed[i],
                        num_heads=stream_config["target_readout"]["num_heads"],
                        dropout_rate=pred_dropout_rate,  # Assuming dropout_rate is 0.1
                        with_qk_lnorm=True,
                        with_flash=self.cf.with_flash_attention,
                        use_xsa=self.cf.get("use_xsa", False),
                        norm_type=self.cf.norm_type,
                        qk_norm_type=self.cf.get("qk_norm_type", self.cf.norm_type),
                        dim_aux=self.dim_coord_in,
                        norm_eps=self.cf.norm_eps,
                        attention_dtype=get_dtype(self.cf.attention_dtype),
                    )
                )

            # MLP Block
            self.tte.append(
                MLP(
                    self.dims_embed[i],
                    self.dims_embed[i + 1],
                    with_residual=True,
                    hidden_factor=self.tr_mlp_hidden_factor,
                    dropout_rate=pred_dropout_rate,  # Assuming dropout_rate is 0.1
                    mlp_type=self.tr_mlp_type,
                    norm_type=self.cf.norm_type,
                    dim_aux=(self.dim_coord_in if self.cf.pred_mlp_adaln else None),
                    norm_eps=self.cf.mlp_norm_eps,
                )
            )

    def forward(
        self,
        latent,
        output,
        latent_lens,
        output_lens,
        coordinates,
        max_latent_len=None,
        max_output_len=None,
        latent_index=None,
    ):
        """``latent_index``: if given, the key/value tokens are ``latent[latent_index]``."""
        tc_tokens = output
        tcs_lens = output_lens
        tokens_stream = latent
        tokens_lens = latent_lens
        tcs_aux = coordinates

        # the cross-attention selects its key/value rows with x_kv_index; the other blocks
        # ignore it
        index = {} if latent_index is None else {"x_kv_index": latent_index}
        for block in self.tte:
            tc_tokens = maybe_checkpoint(
                self.ckpt_blocks,
                block,
                tc_tokens,
                x_lens=tcs_lens,
                x_kv=tokens_stream,
                x_q_lens=tcs_lens,
                x_kv_lens=tokens_lens,
                ada_ln_aux=tcs_aux,
                max_x_len=max_output_len,
                max_q_len=max_output_len,
                max_kv_len=max_latent_len,
                **index,
                use_reentrant=False,
            )
        return tc_tokens


class TargetPredictionEngine(nn.Module):
    def __init__(
        self,
        cf,
        dims_embed,
        dim_coord_in,
        tr_dim_head_proj,
        tr_mlp_hidden_factor,
        tr_mlp_type,
        softcap,
        stream_config: dict,
    ):
        """
        Initialize the TargetPredictionEngine with the configuration.

        :param cf: Configuration object containing parameters for the engine.
        :param dims_embed: List of embedding dimensions for each layer.
        :param dim_coord_in: Input dimension for coordinates.
        :param tr_dim_head_proj: Dimension for head projection.
        :param tr_mlp_hidden_factor: Hidden factor for the MLP layers.
        :param softcap: Softcap value for the attention layers.

        the decoder_type decides the how the conditioning is done

        PerceiverIO: is a simple CrossAttention layer with no MLP or Adaptive LayerNorm
        AdaLayerNormConditioning: only conditions via the Adaptive LayerNorm
        CrossAttentionConditioning: conditions via the CrossAttention layer but also uses an MLP
        CrossAttentionAdaNormConditioning: conditions via the CrossAttention layer and
            Adaptive LayerNorm
        PerceiverIOCoordConditioning: The conditioning is the coordinates and is a modified Adaptive
            LayerNorm that does not scale after the layer is applied
        """
        super(TargetPredictionEngine, self).__init__()
        self.name = f"TargetPredictionEngine_{stream_config['name']}"

        self.cf = cf
        self.ckpt_blocks = CheckpointPolicy.from_config(cf).blocks("prediction")
        self.dims_embed = dims_embed
        self.dim_coord_in = dim_coord_in
        self.tr_dim_head_proj = tr_dim_head_proj
        self.tr_mlp_hidden_factor = tr_mlp_hidden_factor
        self.tr_mlp_type = tr_mlp_type
        self.softcap = softcap
        pred_dropout_rate = cf.get("pred_dropout_rate", 0.1)

        # For backwards compatibility

        self.cf = OmegaConf.merge(
            OmegaConf.create({"decoder_type": "PerceiverIOCoordConditioning"}), self.cf
        )

        attention_kwargs = {
            "with_qk_lnorm": True,
            "dropout_rate": pred_dropout_rate,  # Assuming dropout_rate is 0.1
            "with_flash": self.cf.with_flash_attention,
            "norm_type": self.cf.norm_type,
            "qk_norm_type": self.cf.qk_norm_type,
            "softcap": self.softcap,
            "dim_aux": self.dim_coord_in,
            "norm_eps": self.cf.norm_eps,
            "attention_dtype": get_dtype(self.cf.attention_dtype),
        }
        self.tte = nn.ModuleList()
        self.output_in_norm = nn.LayerNorm(self.dims_embed[0])
        self.latent_in_norm = nn.LayerNorm(self.cf.ae_global_dim_embed)
        self.final_norm = nn.Identity()  # nn.RMSNorm(self.dims_embed[-1])
        self.dropout = nn.Dropout(0.2)
        self.pos_embed = nn.Parameter(torch.zeros(1, 9, self.cf.ae_global_dim_embed))
        dim_aux = self.cf.ae_global_dim_embed

        target_readout_num_heads = next(self.cf.streams.values())["target_readout"]["num_heads"]
        for ith, dim in enumerate(self.dims_embed[:-1]):
            if self.cf.decoder_type == "PerceiverIO":
                # a single cross attention layer as per https://arxiv.org/pdf/2107.14795
                self.tte.append(
                    CrossAttentionBlock(
                        dim_q=dim,
                        dim_kv=dim_aux,
                        dim_aux=dim_aux,
                        num_heads=target_readout_num_heads,
                        with_self_attn=False,
                        with_adanorm=False,
                        with_mlp=False,
                        mlp_type=self.tr_mlp_type,
                        attention_kwargs=attention_kwargs,
                    )
                )
            elif self.cf.decoder_type == "AdaLayerNormConditioning":
                self.tte.append(
                    SelfAttentionBlock(
                        dim=dim,
                        dim_aux=dim_aux,
                        num_heads=target_readout_num_heads,
                        attention_kwargs=attention_kwargs,
                        with_adanorm=True,
                        dropout_rate=pred_dropout_rate,
                        mlp_type=self.tr_mlp_type,
                        use_xsa=self.cf.get("use_xsa", False),
                    )
                )
            elif self.cf.decoder_type == "CrossAttentionConditioning":
                self.tte.append(
                    CrossAttentionBlock(
                        dim_q=dim,
                        dim_kv=self.cf.ae_global_dim_embed,
                        dim_aux=dim_aux,
                        num_heads=target_readout_num_heads,
                        with_self_attn=True,
                        with_adanorm=False,
                        with_mlp=True,
                        dropout_rate=pred_dropout_rate,
                        mlp_type=self.tr_mlp_type,
                        use_xsa=self.cf.get("use_xsa", False),
                        attention_kwargs=attention_kwargs,
                    )
                )
            elif self.cf.decoder_type == "CrossAttentionAdaNormConditioning":
                self.tte.append(
                    CrossAttentionBlock(
                        dim_q=dim,
                        dim_kv=dim_aux,
                        dim_aux=dim_aux,
                        num_heads=target_readout_num_heads,
                        with_self_attn=True,
                        with_adanorm=True,
                        with_mlp=True,
                        dropout_rate=pred_dropout_rate,
                        mlp_type=self.tr_mlp_type,
                        use_xsa=self.cf.get("use_xsa", False),
                        attention_kwargs=attention_kwargs,
                    )
                )
            elif self.cf.decoder_type == "PerceiverIOCoordConditioning":
                self.tte.append(
                    OriginalPredictionBlock(
                        config=self.cf,
                        dim_in=dim,
                        dim_out=self.dims_embed[ith + 1],
                        dim_kv=dim_aux,
                        dim_aux=self.dim_coord_in,
                        num_heads=target_readout_num_heads,
                        attention_kwargs=attention_kwargs,
                        tr_dim_head_proj=tr_dim_head_proj,
                        tr_mlp_hidden_factor=tr_mlp_hidden_factor,
                        tr_mlp_type=tr_mlp_type,
                        mlp_norm_eps=self.cf.mlp_norm_eps,
                    )
                )
            else:
                raise NotImplementedError(
                    f"{self.cf.decoder_type} is not implemented for prediction heads"
                )

    def forward(
        self,
        latent,
        output,
        latent_lens,
        output_lens,
        coordinates,
        max_latent_len=None,
        max_output_len=None,
    ):
        latent = (
            self.dropout(self.latent_in_norm(latent + self.pos_embed))
            if self.cf.decoder_type != "PerceiverIOCoordConditioning"
            else latent
        )
        for layer in self.tte:
            if isinstance(layer, OriginalPredictionBlock):
                output = maybe_checkpoint(
                    self.ckpt_blocks,
                    layer,
                    latent=latent.flatten(0, 1),
                    output=output,
                    coords=coordinates,
                    latent_lens=latent_lens,
                    output_lens=output_lens,
                    max_latent_len=max_latent_len,
                    max_output_len=max_output_len,
                    use_reentrant=False,
                )
            elif isinstance(layer, CrossAttentionBlock):
                output = maybe_checkpoint(
                    self.ckpt_blocks,
                    layer,
                    x=output,
                    x_kv=latent.flatten(0, 1),
                    x_lens=output_lens,
                    aux=latent[:, 0],
                    x_kv_lens=latent_lens,
                    max_x_len=max_output_len,
                    max_kv_len=max_latent_len,
                    use_reentrant=False,
                )
            else:
                output = maybe_checkpoint(
                    self.ckpt_blocks,
                    layer,
                    x=output,
                    x_lens=output_lens,
                    aux=latent[:, 0],
                    max_x_len=max_output_len,
                    use_reentrant=False,
                )
        output = (
            self.final_norm(output)
            if self.cf.decoder_type != "PerceiverIOCoordConditioning"
            else output
        )
        return output


class DeepSSLFusion(nn.Module):
    """Concatenate multi-level representations along channel dim, fuse with MLP.

    Used by the student in deep self-supervision (V-JEPA 2.1 style): all intermediate
    encoder levels are concatenated and projected back to the embedding dimension.
    """

    def __init__(self, num_levels: int, dim_embed: int, hidden_factor: int = 2):
        super().__init__()
        # Intermediate encoder levels are tapped before the encoder's final LayerNorm, so they
        # arrive on very different (and much larger) scales than the final level. Normalize each
        # level before concatenating so the fusion and the downstream SSL head see a common scale.
        self.level_norms = nn.ModuleList([nn.LayerNorm(dim_embed) for _ in range(num_levels)])
        self.proj = nn.Sequential(
            nn.Linear(num_levels * dim_embed, hidden_factor * dim_embed, bias=False),
            nn.GELU(),
            nn.Linear(hidden_factor * dim_embed, dim_embed, bias=False),
        )

    def forward(self, levels: list[torch.Tensor]) -> torch.Tensor:
        normed = [norm(level) for norm, level in zip(self.level_norms, levels, strict=True)]
        return self.proj(torch.cat(normed, dim=-1))


@dataclasses.dataclass
class LatentState:
    """
    A dataclass to encapsulate the latent state aka the intput to latent heads.
    """

    class_token: torch.Tensor
    register_tokens: torch.Tensor
    patch_tokens: torch.Tensor
    z_pre_norm: torch.Tensor


class LatentPredictionHeadTransformer(nn.Module):
    def __init__(
        self,
        cf: Config,
        name: str,
        in_dim: int,
        loss_conf,
        use_class_token: bool,
        use_patch_token: bool,
    ):
        super().__init__()

        self.name = name
        self.ckpt_blocks = CheckpointPolicy.from_config(cf).blocks("latent_head")

        out_dim, num_blocks, num_heads, with_qk_lnorm, intermediate_dim, dropout_rate = (
            loss_conf["out_dim"],
            loss_conf["num_blocks"],
            loss_conf["num_heads"],
            loss_conf["with_qk_lnorm"],
            loss_conf["intermediate_dim"],
            loss_conf["dropout_rate"],
        )

        self.global_cf = cf
        self.use_class_token = use_class_token
        self.use_patch_token = use_patch_token

        self.blocks = nn.ModuleList()

        # first map to intermediate_dim to introduce a bottleneck
        self.blocks.append(nn.Linear(in_dim, intermediate_dim, bias=False))

        for _ in range(num_blocks):
            self.blocks.append(
                MultiSelfAttentionHead(
                    intermediate_dim,
                    num_heads=num_heads,
                    dropout_rate=dropout_rate,
                    with_qk_lnorm=with_qk_lnorm,
                    with_flash=self.global_cf.with_flash_attention,
                    use_xsa=self.global_cf.get("use_xsa", False),
                    norm_type=self.global_cf.norm_type,
                    qk_norm_type=self.global_cf.qk_norm_type,
                    # dim_aux=dim_aux,
                    norm_eps=self.global_cf.norm_eps,
                    attention_dtype=get_dtype(self.global_cf.attention_dtype),
                )
            )
            # Add MLP block
            self.blocks.append(
                MLP(
                    intermediate_dim,
                    intermediate_dim,
                    hidden_factor=4,
                    with_residual=True,
                    dropout_rate=dropout_rate,
                    mlp_type=loss_conf.get("mlp_type", self.global_cf.get("mlp_type", "mlp")),
                    norm_type=self.global_cf.norm_type,
                    # dim_aux=dim_aux,
                    norm_eps=self.global_cf.mlp_norm_eps,
                )
            )

        # finally map from intermediate_dim to the out_dim
        self.blocks.append(nn.Linear(intermediate_dim, out_dim, bias=False))

    def forward(self, x: LatentState):
        # we concatenate the patch and class tokens to process them together
        # We concatenate in the token dimension [Batch, Tokens, Dim]
        patch_class_tokens = []
        if self.use_class_token:
            patch_class_tokens.append(x.class_token)
        if self.use_patch_token:
            patch_class_tokens.append(x.patch_tokens)
        patch_class_tokens = torch.cat(patch_class_tokens, dim=1)

        for _b_idx, block in enumerate(self.blocks):
            if isinstance(block, torch.nn.modules.normalization.LayerNorm):
                patch_class_tokens = block(patch_class_tokens)
            else:
                patch_class_tokens = maybe_checkpoint(
                    self.ckpt_blocks, block, patch_class_tokens, use_reentrant=False
                )
        return patch_class_tokens


class LatentPredictionHeadIdentity(nn.Module):
    def __init__(self):
        super().__init__()

    def reset_parameters(self):
        return

    def forward(self, x: LatentState):
        return x.patch_tokens


class LatentPredictionHeadMLP(nn.Module):
    def __init__(
        self,
        name,
        in_dim: int,
        loss_conf,
        use_class_token: bool,
        use_patch_token: bool,
        default_mlp_type: str = "mlp",
    ):
        super().__init__()

        self.name = name

        out_dim, num_layers, hidden_factor = (
            loss_conf["out_dim"],
            loss_conf["num_layers"],
            loss_conf["hidden_factor"],
        )

        self.use_class_token = use_class_token
        self.use_patch_token = use_patch_token

        # Create an MLP block
        self.blocks = MLP(
            in_dim,
            out_dim,
            num_layers,
            hidden_factor,
            pre_layer_norm=False,
            mlp_type=loss_conf.get("mlp_type", default_mlp_type),
        )

    def forward(self, x: LatentState):
        outputs = []
        if self.use_class_token:
            outputs.append(self.blocks(x.class_token))
        if self.use_patch_token:
            outputs.append(self.blocks(x.patch_tokens))

        return torch.cat(outputs, dim=1)


class EfficientBilinear(torch.nn.Module):
    def __init__(self, in_dim_lhs, in_dim_rhs, out, bias=False):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out, in_dim_lhs, in_dim_rhs))
        self.bias = nn.Parameter(torch.zeros(out)) if bias else 0.0
        self.total_in = in_dim_lhs * in_dim_rhs

    def forward(self, x_lhs, x_rhs):
        return torch.einsum("bi,oij,bj->bo", x_lhs, self.weight, x_rhs) + self.bias

    def reset_parameters(self):
        if isinstance(self.weight, nn.Parameter):
            bound = math.sqrt(2.0 / self.total_in)
            nn.init.uniform_(self.weight, -bound, bound)
        if isinstance(self.bias, nn.Parameter):
            nn.init.zeros_(self.bias)


class BilinearDecoder(nn.Module):
    def __init__(self, stream_name, coord_dim, latent_dim, out_dim):
        super().__init__()

        self.name = f"BilinearDecoder_{stream_name}"
        self.latent_dim = latent_dim
        self.bilin = EfficientBilinear(coord_dim, latent_dim, out_dim)

    def forward(self, coords_md, latent_nd, tcs_lens_n1):
        """
        Using Noam Shazeer notation
        N = Number of latent tokens*batch_size (N1 means N+1)
        M = Number of coordinates to decode
        D = Hidden dimension
        """
        latent_md = torch.repeat_interleave(latent_nd, tcs_lens_n1[1:], 0)
        return self.bilin(coords_md, latent_md)
