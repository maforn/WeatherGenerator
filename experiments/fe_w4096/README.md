# Forecast-engine checkpointing and offloading at width 4096

Same setup as `experiments/fe_offload` (width 2048), at `ae_global_dim_embed=4096` (as Matteo's
`checkpointing_008`: the global latent and the forecast engine (FE) double, the local engine stays
at 2048). Adds two nested checkpointing schemes, sized for the FE of this config.

## Setup

- Hackathon data and model: `weathergen-configs` `performance/base_performance_config.yml` at
  `b7fb5c40` (healpix level 5, 16 FE blocks, all global attention, 2 forecast steps,
  `era5_georing_avhrr_synop_highres_2`), 4 loader workers, fixed seed.
- All our options: `config/optimizations.yml`. Not the hackathon stack (Florian's Triton
  LayerNorm, fused RoPE/AdaLN, batched readout, GC options, K1): not on this branch.
- Per run: only the FE checkpoint/offload keys (`runs.tsv`), plus `options` of this folder.
- Launcher: `WeatherGenerator-private` `fs/launch-copy-weathergen-configs` at `b280e289` with
  `--io-timing-memory` (host PSS per process every second).

## Runs (`runs.tsv`)

The FE runs 2 steps x 33 layers (16 attention, 16 MLP, the norm after block 7) = 66 layers;
a saved layer input is ~96 MiB at width 4096. T = inputs live while the decoder runs backward
(the top-level checkpoint inputs; at width 2048 the decoder set the peak), F = inputs live at the
FE's own peak (plus the rebuild of one layer).

| Label | FE scheme | T | F | FE forwards |
|---|---|---|---|---|
| `baseline_per_layer` | one checkpoint per layer | 66 | 66 | 2 |
| `nested2_groups4` | 2 levels: groups of 4 blocks, each layer again inside | 8 | 16 | 3 |
| `nested3_step_groups3` | 3 levels: forecast step, groups of 3 blocks, layers | 2 | 13 | 4 |
| `offload_inputs_per_layer` | per layer, inputs in pinned host memory | 0 | 1 | 2 |
| `hybrid_keep_all` | attention not checkpointed, all its saved tensors offloaded | 0 | - | <2 |
| `hybrid_keep_flash_inputs` | hybrid, attention keeps x, q, k, v, out | 0 | - | <2 |
| `hybrid_keep_proj_outputs` | hybrid, attention keeps x, qp, kp, vp, out | 0 | - | <2 |

- Group sizes: 2 levels keep 2*ceil(16/k) + 2k inputs at the FE peak, least at k = 4 (16);
  3 levels keep 2 + ceil(16/k) + 2k, least at k = 3 (13).
- Each configuration: 1 snapshot run (step 3; submitted first, also an early out-of-memory
  check) and 3 timed runs of 40 steps, interleaved (r1 of all, then r2, then r3).

## Launch / retrieve / analyse

    D=experiments/fe_w4096 bash experiments/fe_offload/submit.sh   # on JUPITER
    D=experiments/fe_w4096 bash experiments/fe_offload/fetch.sh    # locally
    D=experiments/fe_w4096 bash experiments/fe_offload/analyze.sh

`submitted.tsv` (on JUPITER, fetched) lists run id, Slurm job id and launcher commit per run.
