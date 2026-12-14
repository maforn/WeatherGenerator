#!/bin/bash
# Submit the runs of runs.tsv on a JUPITER login node, from the WeatherGenerator folder:
#   bash experiments/fe_offload/submit.sh            # all runs (time + snap)
#   KIND=time bash experiments/fe_offload/submit.sh  # only the 40-step timing runs
#   KIND=snap bash experiments/fe_offload/submit.sh  # only the memory-snapshot runs
# Already submitted run ids (submitted.tsv) are skipped, so it can be rerun after a failure.
#
# Every run: the hackathon data and model (weathergen-configs performance/base_performance_config,
# healpix level 5, width 2048, 16 FE blocks, 2 forecast steps), all our options
# (config/optimizations.yml), and the forecast-engine checkpointing of its row in runs.tsv.
# Layout next to WeatherGenerator: ../weathergen-configs (b7fb5c40, as in Matteo's notes) and
# ../WeatherGenerator-private. With the launcher of Matteo's notes (fs/launch-copy-weathergen-configs,
# b280e289), which copies weathergen-configs next to the staged code and has --io-timing-memory,
# the runs launch as in his notes: host memory (PSS per process, every second) in
# logs/<run_id>/profiling/io_timing/. With an older launcher (main dffaf54, used for the snap runs
# of 2026-12-12) streams_directory is given as an absolute path and only sacct's MaxRSS is left.
# submitted.tsv records the launcher commit of every run.
#
# Uses the shared .venv (--link-venv): start reset_venv.sh in tmux afterwards (see README).
#
# Other experiment folders reuse this script: D=experiments/<folder> picks that folder's runs.tsv
# and submission files; options in <folder>/options (one key=value per line, # comments) are
# added to every run, and <folder>/time_limit (hh:mm:ss) replaces the 30-minute limit.
set -u
cd "$(dirname "$0")/../.." || exit 1
D=${D:-experiments/fe_offload}
KIND=${KIND:-all}
TIME_LIMIT=00:30:00
[ -s $D/time_limit ] && TIME_LIMIT=$(tr -d ' \n' < $D/time_limit)
FOLDER_OPTIONS=()
[ -s $D/options ] && read -r -a FOLDER_OPTIONS <<< "$(grep -vE '^\s*(#|$)' $D/options | tr '\n' ' ')"
# all runs: same seed and batches; 4 workers per GPU as in Matteo's notes (the GPU step is
# measured without the data wait)
COMMON=(data_loading.num_workers=4 data_loading.rng_seed=1794328803
        profiling.enabled=True profiling.stop_after_profiling=True
        profiling.pytorch_profiler.enabled=False profiling.repeat=1)
# timing: 40 steps, one line per step and rank (wait_ms, step_ms, peak GPU memory)
TIME=(profiling.wait_iteration=0 profiling.warmup_iteration=0 profiling.active_iteration=40
      performance_logging.step_timing.enabled=True)
# memory snapshot of step 3 (root rank), as in Matteo's memory runs
SNAP=(profiling.wait_iteration=1 profiling.warmup_iteration=1 profiling.active_iteration=1
      profiling.memory_snapshot.enabled=True performance_logging.memory.enabled=True
      train_logging.metrics=1)
# "per-layer checkpointing and nothing else" applies to the forecast engine. To also switch off
# the checkpoint options of the other engines in every run, uncomment:
# COMMON+=(ae_local_checkpoint_outer=False embed_checkpoint_per_chunk=False)

[ "$(git -C ../weathergen-configs rev-parse HEAD)" = b7fb5c40fbf18d57c4193207a4a322277bb45a90 ] \
    || { echo "../weathergen-configs is not at b7fb5c40"; exit 1; }
# the Python of the shared .venv (Stages/2025 module), as `make` on dphpc/dev
export UV_PYTHON_PREFERENCE=only-system
export PATH="$HOME/.local/bin:$PATH"  # uv (the launcher runs with `uv run --script`)
type module > /dev/null 2>&1 || . "$LMOD_ROOT/lmod/init/bash"
module load Stages/2025 GCCcore/.13.3.0 Python/3.12.3 > /dev/null 2>&1 || exit 1
LAUNCHER=../WeatherGenerator-private/hpc/launch-slurm.py
LAUNCHER_COMMIT=$(git -C ../WeatherGenerator-private rev-parse --short=8 HEAD)
if grep -q -- '"--io-timing-memory"' $LAUNCHER; then
    LAUNCH_EXTRA=(--io-timing-memory)
else
    LAUNCH_EXTRA=()
    COMMON+=(streams_directory=$(cd .. && pwd)/weathergen-configs/streams/era5_georing_avhrr_synop_highres_2/)
fi
touch $D/submitted.tsv; mkdir -p $D/submit_logs
while IFS='|' read -r label rid kind options; do
    [ "$label" = label ] && continue
    [ "$KIND" != all ] && [ "$KIND" != "$kind" ] && continue
    grep -q "	$rid	" $D/submitted.tsv && continue
    if [ "$kind" = time ]; then EXTRA=("${TIME[@]}"); else EXTRA=("${SNAP[@]}"); fi
    # shellcheck disable=SC2086  # options: space-separated key=value pairs
    $LAUNCHER \
        --nodes 1 --time $TIME_LIMIT --no-register --link-venv "${LAUNCH_EXTRA[@]}" \
        --run-id "$rid" \
        --base-config ../weathergen-configs/performance/base_performance_config.yml \
        --config config/optimizations.yml \
        --options "${COMMON[@]}" "${FOLDER_OPTIONS[@]}" "${EXTRA[@]}" $options \
        < /dev/null > $D/submit_logs/$rid.log 2>&1
    job=$(grep -oiE "submitted (with ID|batch job):? [0-9]+" $D/submit_logs/$rid.log | grep -oE "[0-9]+$" | tail -1)
    if [ -z "$job" ]; then
        echo "$(date '+%F %T') FAILED $label/$kind ($rid), see $D/submit_logs/$rid.log" | tee -a $D/submit.log
        continue
    fi
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$label" "$rid" "$kind" "$job" "$(date '+%F %T')" \
        "$LAUNCHER_COMMIT" >> $D/submitted.tsv
    echo "$(date '+%F %T') submitted $label/$kind ($rid) as job $job" | tee -a $D/submit.log
done < <(tr '\t' '|' < $D/runs.tsv)
echo "$(date '+%F %T') DONE" | tee -a $D/submit.log
