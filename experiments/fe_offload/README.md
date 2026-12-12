# Forecast-engine checkpointing with CPU offloading (with Alejandro's offload work)

Prepared 2026-12-11, to launch when JUPITER is back. Nothing has run yet; all numbers below are
estimates.

## Question

On the hackathon data and model with all our options, how much GPU memory and GPU step time do
the offload variants of the forecast-engine (FE) checkpointing save or cost against per-layer
checkpoints, and how much host memory do they take?

## Setup (all runs)

- Data and model: `weathergen-configs/performance/base_performance_config.yml` (configs commit
  `b7fb5c40`, as in Matteo's notes): healpix level 5, latent width 2048, 16 FE blocks (all global
  attention, 2D RoPE, LayerNorm after block 7), 2 forecast steps, FSDP2 with bf16, 1 node (4 GH200).
- All our options: `--config config/optimizations.yml` (of the run branch).
- Same seed and batches (`data_loading.rng_seed=1794328803`), 4 workers per GPU as in Matteo's
  notes (the GPU step is measured without the data wait).
- FE checkpointing, the only thing that changes (every run sets all FE keys explicitly):

| label | FE checkpointing | what goes to host memory |
|---|---|---|
| `baseline_per_layer` | one checkpoint per layer, no per-step / per-block / nested | nothing (FE) |
| `offload_inputs_per_layer` | same | each checkpoint's input (`fe_checkpoint_offload_inputs`) |
| `hybrid_keep_all` | MLPs/norm: per-layer checkpoint; attention: none | MLP inputs + everything attention saves (`fe_offload_attention`) |
| `hybrid_keep_flash_inputs` | as hybrid; attention selective, variant B | MLP inputs + attention input, q/k/v after RoPE, flash output, lse |
| `hybrid_keep_proj_outputs` | as hybrid; attention selective, variant A | MLP inputs + attention input, q/k/v projection outputs, flash output, lse |

  Base keys of every run: `checkpoint_per_block=False fe_blocks_per_checkpoint=1
  fe_checkpoint_per_step=False fe_checkpoint_nested=False`. "Per layer and nothing else" is applied
  to the FE; the other engines keep the checkpoint options of `optimizations.yml`
  (`ae_local_checkpoint_outer`, `embed_checkpoint_per_chunk`). To switch those off too, uncomment the
  line in `submit.sh` (all runs).

- Two kinds per label (`runs.tsv`, column `kind`):
  - `time`: 40 steps, per-step line with `wait_ms`, `step_ms`, peak allocated/reserved GPU memory
    (measurement-only commit `40a3ff9e`, Matteo's port of Florian's step timing), host memory of
    every process every second (`--io-timing-memory`, node-wide PSS with
    `scripts/analyze_io_memory.py`).
  - `snap`: CUDA allocator snapshot of step 3 (wait 1, warmup 1, active 1), as Matteo's memory runs:
    where the peak is, and the FE backward burst.

## Code (branch `jonah/fe-combined-checkpoint-and-offload`)

- `AsyncCpuOffload` (`model/activation_offload.py`): Alejandro's `_AsyncCpuOffload` plus one host
  copy per tensor (repeated saves and full-size views share it), parameters stay on the GPU.
- `fe_checkpoint_offload_inputs`, `fe_offload_attention` (`model/engines.py`, `checkpoint_layers`).
- `fe_offload_attention_keep` (`model/attention.py`, `MultiSelfAttentionHead.saved_activations`):
  - `flash_inputs` (B): a checkpoint around norm, q/k/v projections, q/k norms and RoPE; flash
    attention then saves its inputs.
  - `proj_outputs` (A): `RecomputeInBackward` marks the norm input/output, the q/k-norm inputs and
    q/k after RoPE; the backward rebuilds them from the input and the projection outputs. PyTorch's
    selective checkpointing could not be used: it caches the tensors it keeps on the GPU, outside
    the saved-tensor hooks (checked in torch 2.9.1).
  - Only the global attention layers (all FE attention layers in this config); local attention
    keeps everything.
- Tests (CPU, gloo): `tests/test_checkpoint_layers.py`, `tests/test_attention_saved_activations.py`:
  gradients equal to the layer/model without offload (bitwise for the attention variants), exactly
  the named tensors offloaded (5 latent-sized tensors per attention layer for A and B, 8 for all on
  CPU, more on CUDA where autocast adds float32 copies).

## Checkout (JUPITER login node)

```bash
cd /e/scratch/weatherai/friberg1
git -C weathergen-configs fetch https://github.com/florianscheidl/weathergen-configs.git main
git -C weathergen-configs checkout --detach b7fb5c40fbf18d57c4193207a4a322277bb45a90
cd WeatherGenerator
git fetch origin jonah/fe-combined-checkpoint-and-offload
git checkout jonah/fe-combined-checkpoint-and-offload
jutil env activate -p e-ext-2025e01-128   # BUDGET_ACCOUNTS
```

The branch carries the code, Matteo's measurement-only step-timing port (`8fcaf007`, from
`40a3ff9e`, off by default) and this folder.

## Launchers used (2026-12-12)

- `snap` runs: `WeatherGenerator-private` `main` at `dffaf54` (the JUPITER clone then):
  `streams_directory` given as an absolute path to the same `weathergen-configs` checkout (that
  launcher does not copy it next to the staged code), no host-memory sampling (only `sacct` MaxRSS).
  GPU memory, which these runs measure, does not depend on the launcher.
- `time` runs: Matteo's launcher, `fs/launch-copy-weathergen-configs` at `b280e289` (pushed to the
  JUPITER clone from a local clone; JUPITER has no GitLab key), launched as in his notes with
  `--io-timing-memory`: host PSS of every process every second in
  `logs/<run_id>/profiling/io_timing/`. A first submission with `dffaf54` (run ids `z1woeeos`,
  `n90u839d`, `bm1bcn69`, `xksvl5sp`, `p3p7piy5`) was cancelled before it started.
- `submitted.tsv` records the launcher commit of every run (6th column).

## Launch

```bash
KIND=snap bash experiments/fe_offload/submit.sh   # first: 5 short runs, check they all finish
KIND=time bash experiments/fe_offload/submit.sh   # then the 40-step runs
tmux new-session -d -s fe_offload_reset bash experiments/fe_offload/reset_venv.sh
```

The snapshot runs first: they are short, run every new code path on the GPU, and show whether
the FE sets the peak at all. Locally afterwards: `bash experiments/fe_offload/fetch.sh` and
`bash experiments/fe_offload/analyze.sh`.

## What to compare

- Peak allocated GPU memory (max over ranks and steps) and where the peak is (snapshot): at L5 /
  w2048 the global peak was outside the FE (embedding / local attention recompute) in Matteo's runs,
  so the FE savings may show only in the FE backward burst of the snapshot, not in the peak.
- GPU step without the data wait (median of steps 8-39): recompute avoided (hybrids) against copy
  traffic (no prefetch: the backward waits for each tensor).
- Host memory (PSS, node): what the offload adds on top of `fsdp_cpu_offload`, `ema_on_cpu` and the
  workers.
- Loss at steps 10/20/30: must equal the baseline's up to GPU nondeterminism (the attention
  variants are bitwise equal on CPU).

## Estimates (L5 / w2048; one latent tensor 48 MiB bf16, 96 MiB float32)

| run | host memory per GPU | FE recompute |
|---|---|---|
| `baseline_per_layer` | 0 | every layer once more |
| `offload_inputs_per_layer` | ~3-6 GiB | every layer once more |
| `hybrid_keep_all` | ~15 GiB | MLPs and norm only (attention ~94 % of the FE recompute) |
| `hybrid_keep_flash_inputs` | ~9-11 GiB | + norms, projections, q/k norms, RoPE |
| `hybrid_keep_proj_outputs` | ~9-11 GiB | + norms, q/k norms, RoPE (not the projections) |

Reference: Matteo's combined 001/003 (all memory options, FE per step + 2-block groups) peaked at
27.3 GiB on this config.

## Risks

- First run of the code on a GPU: CUDA streams, pinned memory, the autocast probe of variant A.
- Host memory: 4 workers + `fsdp_cpu_offload` + `ema_on_cpu` + up to ~60 GiB per node for the
  hybrid; the node has ~478 GiB.
- Copy-back without prefetch may stall the backward, mostly in the hybrids.
