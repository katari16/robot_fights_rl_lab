#!/usr/bin/env bash
# One local recurring worker. A worker failure never ends the schedule.
set -eu
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=egl PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$PWD/fighter/output/planner/mpl"
root=fighter/output/planner/skill_loop
mkdir -p "$root"
exec 9>"$root/schedule.lock"
flock -n 9 || exit 0
while true; do
    if [[ ! -e fighter/output/planner/STOP && ! -e "$root/STOP" ]]; then
        fighter/.venv/bin/python -m fighter.planner.skill_loop "$@" >"$root/last.log" 2>&1 || tail -20 "$root/last.log"
    fi
    sleep 300
done
