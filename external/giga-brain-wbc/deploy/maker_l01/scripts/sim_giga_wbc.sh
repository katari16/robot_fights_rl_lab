#!/usr/bin/env bash
set -euo pipefail

# Usage: sim_giga_wbc.sh [domain_id] [keyboard|gamepad] [joystick_device]
domain_id="${1:-${ROS_DOMAIN_ID:-10}}"
input_mode="${2:-keyboard}"
gamepad_device="${3:-/dev/input/jsBattleDragon}"

if (( $# > 3 )) || [[ "$input_mode" != keyboard && "$input_mode" != gamepad ]]; then
  echo "Usage: sim_giga_wbc.sh [domain_id] [keyboard|gamepad] [joystick_device]" >&2
  exit 2
fi
if [[ "$input_mode" == keyboard && $# -ge 3 ]]; then
  echo "Error: a joystick device may only be specified in gamepad mode" >&2
  exit 2
fi
if [[ "$input_mode" == gamepad && ( ! -c "$gamepad_device" || ! -r "$gamepad_device" ) ]]; then
  echo "Error: gamepad device is not readable: $gamepad_device; connect the gamepad and check /dev/input/js*" >&2
  exit 2
fi
keyboard_tty_fd=""
if [[ "$input_mode" == keyboard ]]; then
  if ! exec {keyboard_tty_fd}</dev/tty; then
    echo "Error: keyboard mode requires an interactive terminal" >&2
    exit 2
  fi
fi

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

mkdir -p "$PROJECT_ROOT/log/sim"
run_dir="$(mktemp -d "$PROJECT_ROOT/log/sim/$(date +%Y%m%d_%H%M%S)_XXXXXX")"
start_epoch="$(date +%s)"
export ROS_LOG_DIR="$run_dir/ros"
mkdir -p "$ROS_LOG_DIR"
# Keep the log sink alive while an outer timeout interrupts this script.
exec > >(setsid tee -a "$run_dir/console.log") 2>&1
echo "Simulation log: $run_dir"

mkdir -p "$PROJECT_ROOT/build"
exec {sim_lock_fd}> "$PROJECT_ROOT/build/sim_giga_wbc.lock"
if ! flock -n "$sim_lock_fd"; then
  echo "Another sim_giga_wbc.sh instance is running; stop it before starting a new one" >&2
  exit 1
fi

model_file="$MAKER_L01_ROS2_ROOT/scripts/maker_l01/l01.xml"
require_file "$model_file" "maker_l01 MuJoCo model"
ensure_controller_built
sim_model_file="$(python3 -B "$PROJECT_ROOT/scripts/prepare_sim_model.py" \
  "$model_file" "$PROJECT_ROOT/build/sim_model")"

source_ros_runtime
source_setup_file "$CONTROLLER_SETUP"
check_controller_runtime

export ROS_DOMAIN_ID="$domain_id"
export ROS_LOCALHOST_ONLY=1
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
unset FASTDDS_DEFAULT_PROFILES_FILE
export GIGA_WBC_GMR_ROOT="${GIGA_WBC_GMR_ROOT:-$PROJECT_ROOT/../teleop/gmr}"
prepare_gmr_model

sim_pid=""
controller_pid=""
remote_pid=""
remote_uses_process_group="true"
resource_pid=""
log_resources() {
  while :; do
    {
      date --iso-8601=seconds
      free -m
      ps -eo pid,ppid,rss,comm | awk 'NR == 1 || $4 == "simulation" || $4 == "python3" || $4 == "ros2"'
    } >> "$run_dir/resources.log"
    sleep 2
  done
}
cleanup() {
  local exit_status=$?
  local pid
  if [[ -n "$resource_pid" ]]; then
    kill -TERM "$resource_pid" >/dev/null 2>&1 || true
    wait "$resource_pid" >/dev/null 2>&1 || true
  fi
  for pid in "$remote_pid" "$controller_pid" "$sim_pid"; do
    if [[ -n "$pid" ]]; then
      # Simulator/controller/gamepad use process groups so their spawned nodes
      # cannot survive the wrapper. Keyboard stays in this terminal's group.
      if [[ "$pid" == "$remote_pid" && "$remote_uses_process_group" == false ]]; then
        kill -TERM -- "$pid" >/dev/null 2>&1 || true
      else
        kill -TERM -- "-$pid" >/dev/null 2>&1 || true
      fi
    fi
  done
  # The MuJoCo GUI can ignore TERM after its ros2 parent has already exited.
  # Wait for the whole process group, then bound cleanup to four seconds.
  local attempt alive
  for ((attempt = 0; attempt < 40; attempt++)); do
    alive=false
    for pid in "$remote_pid" "$controller_pid" "$sim_pid"; do
      if [[ -n "$pid" ]]; then
        if [[ "$pid" == "$remote_pid" && "$remote_uses_process_group" == false ]]; then
          if kill -0 -- "$pid" >/dev/null 2>&1; then
            alive=true
          fi
        else
          if kill -0 -- "-$pid" >/dev/null 2>&1; then
            alive=true
          fi
        fi
      fi
    done
    if [[ "$alive" == false ]]; then
      break
    fi
    sleep 0.1
  done
  for pid in "$remote_pid" "$controller_pid" "$sim_pid"; do
    if [[ -n "$pid" ]]; then
      if [[ "$pid" == "$remote_pid" && "$remote_uses_process_group" == false ]]; then
        if kill -0 -- "$pid" >/dev/null 2>&1; then
          echo "Process $pid did not exit after TERM; forcing shutdown" >&2
          kill -KILL -- "$pid" >/dev/null 2>&1 || true
        fi
      elif kill -0 -- "-$pid" >/dev/null 2>&1; then
        echo "Process group $pid did not exit after TERM; forcing shutdown" >&2
        kill -KILL -- "-$pid" >/dev/null 2>&1 || true
      fi
    fi
  done
  for pid in "$remote_pid" "$controller_pid" "$sim_pid"; do
    if [[ -n "$pid" ]]; then
      wait "$pid" >/dev/null 2>&1 || true
    fi
  done
  journalctl -k --since "@$start_epoch" --no-pager --output=short-iso \
    2>"$run_dir/journal_error.log" | \
    rg -i 'oom|out of memory|killed process' > "$run_dir/kernel_oom.log" || true
  echo "Simulation exited with status $exit_status; log: $run_dir"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

log_resources &
resource_pid="$!"

setsid ros2 run mujoco simulation "$sim_model_file" &
sim_pid="$!"

setsid ros2 launch maker_l01_controller controller.launch.py topic_prefix:=simulation/ &
controller_pid="$!"

if [[ "$input_mode" == keyboard ]]; then
  echo "Simulation keyboard: W/S forward/backward, A/D lateral, Q/E turn, Space stop, n/p/z/g state selection, Esc exit"
  "$REMOTE_EXECUTABLE" --driver keyboard --config \
    "$PROJECT_ROOT/src/remote_controller/config/xbox_default.yaml" <&"$keyboard_tty_fd" &
  remote_pid="$!"
  remote_uses_process_group="false"
  exec {keyboard_tty_fd}<&-
else
  remote_config="$(prepare_remote_config \
    "$PROJECT_ROOT/src/remote_controller/config/xbox_default.yaml" \
    "$run_dir/remote_controller.yaml" "$gamepad_device")"
  echo "Simulation gamepad: $gamepad_device; press LB+RB+X to enter GIGA_WBC"
  setsid "$REMOTE_EXECUTABLE" --driver joystick --config "$remote_config" &
  remote_pid="$!"
fi

pids=("$sim_pid" "$controller_pid" "$remote_pid")
wait -n "${pids[@]}" || true
echo "A simulation process exited; stopping the remaining processes" >&2
exit 1
