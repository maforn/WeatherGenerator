#!/bin/bash
# Copy the results of the runs in submitted.tsv from JUPITER (needs `ssh jupiter`), locally:
#   bash experiments/fe_offload/fetch.sh
# into experiments/fe_offload/results/<label>_<kind>_<run_id>/:
#   output.txt        run log; timing runs: one "Step time rank ..." line per step and rank
#   log.txt           the loss
#   err.txt           the job's stderr
#   *.pickle          CUDA allocator snapshot (snap runs) -> https://pytorch.org/memory_viz
#   io_timing/        host memory samples, every second per process (runs launched with
#                     --io-timing-memory) -> scripts/analyze_io_memory.py
#   sacct.txt         per job step: MaxRSS (peak host memory of the largest task, workers
#                     included), elapsed time, state
# Then: bash experiments/fe_offload/analyze.sh
# For another experiment folder: D=experiments/<folder> bash experiments/fe_offload/fetch.sh
set -u
cd "$(dirname "$0")/../.." || exit 1
D=${D:-experiments/fe_offload}
cd $D || exit 1
REPO=/e/scratch/weatherai/friberg1/WeatherGenerator
WORK=/e/scratch/weatherai/shared_work
rsync -a jupiter:$REPO/$D/{submitted.tsv,submit.log} . || exit 1
while IFS=$'\t' read -r label rid kind job _; do
    out=results/${label}_${kind}_${rid}
    mkdir -p "$out"
    state=$(ssh -n jupiter "sacct -X -n -P -j $job -o State,Elapsed" | head -1)
    echo "$label/$kind $rid job $job: $state"
    rsync -a "jupiter:$WORK/logs/$rid/output.$job.txt" "$out/output.txt" 2>/dev/null
    rsync -a "jupiter:$WORK/logs/$rid/log.txt" "$out/log.txt" 2>/dev/null
    rsync -a "jupiter:$WORK/logs/$rid/weathergen.part1.$job.err" "$out/err.txt" 2>/dev/null
    rsync -a "jupiter:$WORK/logs/$rid/profiling/io_timing/" "$out/io_timing/" 2>/dev/null
    ssh -n jupiter "sacct -j $job -P -o JobID,JobName%30,State,Elapsed,NTasks,MaxRSS,MaxRSSTask,AveRSS" > "$out/sacct.txt"
    if [ "$kind" = snap ]; then  # results/<run_id>/ on this branch, logs/<run_id>/ on dphpc/dev
        rsync -a "jupiter:$WORK/results/$rid/profiling_traces/" "$out/" 2>/dev/null \
            || rsync -a "jupiter:$WORK/logs/$rid/profiling_traces/" "$out/" 2>/dev/null \
            || echo "  no profiling_traces yet"
    fi
    ls -la "$out" | tail -n +4 | awk '{print "  " $5 "\t" $9}'
done < submitted.tsv
