#!/bin/bash
# Summarise the fetched runs (after fetch.sh), locally:
#   bash experiments/fe_offload/analyze.sh
# Timing runs: Matteo's steps.py (weathergenerator-experiments, martin/2026-11-dphpc-memory-notes):
# GPU step without the data wait (median of steps 8-39, and of the steps where no rank waited
# > 0.5 s), peak allocated / reserved GPU memory per rank. Host memory: scripts/analyze_io_memory.py on the io_timing samples (node-wide PSS), and sacct MaxRSS.
# Snapshot runs: snap_phases.py gives the peak of every model phase in absolute allocated memory
# (the trace is re-anchored to the allocator state at its end: traces are cut at 100000 events and
# start at different points), i.e. whether the FE or the decoder sets the peak. The .pickle also
# opens at https://pytorch.org/memory_viz.
# For another experiment folder: D=experiments/<folder> bash experiments/fe_offload/analyze.sh
set -u
cd "$(dirname "$0")/../.." || exit 1
REPO=$(pwd)
TOOLS=$REPO/experiments/fe_offload
D=${D:-experiments/fe_offload}
cd $D || exit 1
EXP=$REPO/../weathergenerator-experiments
# pandas/matplotlib for analyze_io_memory.py without the training venv
PY=(uv run -q --no-project --with pandas --with matplotlib python)
STEPS=results/steps.py
git -C $EXP show origin/martin/2026-11-dphpc-memory-notes:experiments/performance/2026-11-dphpc-memory/data-loading/analysis/steps.py > $STEPS || exit 1
for d in results/*_time_*/; do
    echo "== $(basename "$d")"
    [ -s "$d/output.txt" ] || { echo "  no output.txt"; continue; }
    python3 $STEPS "$d/output.txt" --first 8 --last 39 --ranks --csv "$d/steps.csv"
    if [ -d "$d/io_timing" ] && [ -n "$(ls "$d/io_timing")" ]; then  # node-wide PSS over time
        "${PY[@]}" $REPO/scripts/analyze_io_memory.py "$d/io_timing" \
            --memory-csv "$d/host_memory.csv" --plot "$d/host_memory.png" 2>/dev/null \
            | grep -E "Node-wide|GPU \(PyTorch"
    fi
    [ -s "$d/sacct.txt" ] && awk -F'|' 'NR>1 && $6!="" {print "  host MaxRSS " $6 " (" $1 ", task " $7 ")"}' "$d/sacct.txt"
    grep -hoE "loss = [0-9.E+-]+" "$d/output.txt" | tail -3 | tr '\n' ' '; echo
done
for d in results/*_snap_*/; do
    p=$(ls "$d"/*.pickle 2>/dev/null | head -1)
    echo "== $(basename "$d"): ${p:-no snapshot}"
    [ -n "$p" ] && python3 $TOOLS/snap_phases.py "$p" | head -12
done
