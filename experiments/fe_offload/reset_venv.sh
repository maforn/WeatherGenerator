#!/bin/bash
# Run in tmux on a JUPITER login node after submit.sh: waits until none of your jobs are queued
# (training and their cleanup jobs), then syncs the shared .venv again (scripts/actions.sh
# sync): the --link-venv submissions point it at their staging copies.
#   tmux new-session -d -s fe_offload_reset bash experiments/fe_offload/reset_venv.sh
cd "$(dirname "$0")/../.." || exit 1
D=experiments/fe_offload
while [ -n "$(squeue --me -h)" ]; do sleep 120; done
# as `make init` on dphpc/dev: the Stages/2025 Python module, then the repo's own sync
export UV_PYTHON_PREFERENCE=only-system
export PATH="$HOME/.local/bin:$PATH"  # uv (the launcher runs with `uv run --script`)
type module > /dev/null 2>&1 || . "$LMOD_ROOT/lmod/init/bash"
module load Stages/2025 GCCcore/.13.3.0 Python/3.12.3 || exit 1
./scripts/actions.sh sync > $D/reset_venv.log 2>&1
rc=$?
echo "$(date '+%F %T') uv sync rc=$rc" | tee -a $D/submit.log
