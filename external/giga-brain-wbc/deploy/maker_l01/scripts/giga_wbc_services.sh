#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
source_ros_runtime

export GIGA_WBC_GMR_ROOT="${GIGA_WBC_GMR_ROOT:-$PROJECT_ROOT/../teleop/gmr}"

pids=()
cleanup() {
  for pid in "${pids[@]}"; do
    if kill -0 "$pid" >/dev/null 2>&1; then
      kill "$pid" >/dev/null 2>&1 || true
    fi
  done
  for pid in "${pids[@]}"; do
    wait "$pid" >/dev/null 2>&1 || true
  done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

"${GIGA_WBC_PICO_PYTHON:-python3}" "$PROJECT_ROOT/teleop.py" \
  --pico-host "${GIGA_WBC_PICO_HOST:-localhost}" \
  --pico-port "${GIGA_WBC_PICO_PORT:-5555}" &
pids+=("$!")

python3 "$PROJECT_ROOT/scripts/pico_bridge_node.py" &
pids+=("$!")

echo "GIGA_WBC PICO services started. Press Ctrl-C to stop."
wait -n "${pids[@]}"
echo "A GIGA_WBC PICO subprocess exited; stopping the remaining processes" >&2
exit 1
