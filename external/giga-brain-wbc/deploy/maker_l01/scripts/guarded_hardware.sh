#!/usr/bin/env bash
set -euo pipefail

if (( $# < 3 )) || [[ ! "$1" =~ ^[0-9]+$ ]]; then
  echo "Usage: guarded_hardware.sh <parent_pid> <stop_dir> <command> [args...]" >&2
  exit 2
fi

parent_pid="$1"
stop_dir="$2"
shift 2

if [[ ! -d "$stop_dir" ]] || [[ -e "$stop_dir/stop" ]] || ! kill -0 "$parent_pid" 2>/dev/null; then
  echo "Hardware guard startup conditions are no longer valid" >&2
  exit 1
fi

child_pid=""
stop_child() {
  local attempt
  if [[ -z "$child_pid" ]]; then
    return
  fi
  if kill -0 "$child_pid" 2>/dev/null; then
    kill -TERM "$child_pid" 2>/dev/null || true
    for ((attempt = 0; attempt < 40; attempt++)); do
      if ! kill -0 "$child_pid" 2>/dev/null; then
        break
      fi
      sleep 0.1
    done
    if kill -0 "$child_pid" 2>/dev/null; then
      echo "Hardware process did not respond to TERM; sending KILL" >&2
      kill -KILL "$child_pid" 2>/dev/null || true
    fi
  fi
  wait "$child_pid" 2>/dev/null || true
}
trap stop_child EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

"$@" &
child_pid="$!"
echo "Hardware process PID: $child_pid"

while kill -0 "$child_pid" 2>/dev/null; do
  if [[ -e "$stop_dir/stop" ]] || ! kill -0 "$parent_pid" 2>/dev/null; then
    exit 0
  fi
  sleep 0.2
done
wait "$child_pid"
