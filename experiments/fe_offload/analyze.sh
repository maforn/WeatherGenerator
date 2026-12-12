#!/bin/bash
# Summarise the fetched runs (after fetch.sh), locally:
#   bash experiments/fe_offload/analyze.sh
# Timing runs: Matteo's steps.py (weathergenerator-experiments, martin/2026-11-dphpc-memory-notes):
# GPU step without the data wait (median of steps 8-39, and of the steps where no rank waited
# > 0.5 s), peak allocated / reserved GPU memory per rank. Host memory: scripts/analyze_io_memory.py.
# Snapshot runs: open the .pickle at https://pytorch.org/memory_viz (or snapshot_breakdown.py of
# the post-hackathon notes) to see where the peak is and whether the FE backward sets it.
set -u
cd "$(dirname "$0")" || exit 1
EXP=../../../weathergenerator-experiments
STEPS=results/steps.py
git -C $EXP show origin/martin/2026-11-dphpc-memory-notes:experiments/performance/2026-11-dphpc-memory/data-loading/analysis/steps.py > $STEPS || exit 1
for d in results/*_time_*/; do
    echo "== $(basename "$d")"
    [ -s "$d/output.txt" ] || { echo "  no output.txt"; continue; }
    python3 $STEPS "$d/output.txt" --first 8 --last 39 --ranks --csv "$d/steps.csv"
    [ -d "$d/io_timing" ] && (cd ../.. && uv run --no-sync python scripts/analyze_io_memory.py \
        "experiments/fe_offload/$d/io_timing" 2>/dev/null | tail -5)
    grep -hoE "loss = [0-9.E+-]+" "$d/output.txt" | tail -3 | tr '\n' ' '; echo
done
for d in results/*_snap_*/; do
    echo "== $(basename "$d"): $(ls "$d"/*.pickle 2>/dev/null | head -1)"
done
