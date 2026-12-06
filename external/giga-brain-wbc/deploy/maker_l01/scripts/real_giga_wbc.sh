#!/usr/bin/env bash
set -euo pipefail

# Usage: real_giga_wbc.sh <--local|network_interface> <domain_id|auto> <input_mode> [joystick_device]
interface="${1:---local}"
domain_id="${2:-auto}"
input_mode="${3:-}"
gamepad_device="${4:-/dev/input/jsBattleDragon}"

# GIGA_WBC uses the two head joints. This matches the original launcher's
# enable_head=true path, which clears the 0x60000000 head-disable mask.
motor_disable=0

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

if (( $# < 3 || $# > 4 )); then
  echo "Usage: real_giga_wbc.sh <network_interface|--local> <domain_id|auto> <keyboard|gamepad> [joystick_device]" >&2
  exit 2
fi

domain_id_source="command line"
if [[ "$domain_id" == "auto" ]]; then
  if [[ -n "${ROS_DOMAIN_ID:-}" ]]; then
    domain_id="$ROS_DOMAIN_ID"
    domain_id_source="ROS_DOMAIN_ID environment variable"
  elif [[ -r "$PROJECT_ROOT/.robot_domain_id" ]]; then
    domain_id="$(<"$PROJECT_ROOT/.robot_domain_id")"
    domain_id_source="$PROJECT_ROOT/.robot_domain_id"
  else
    echo "Error: ROS Domain ID is not configured; write this robot's ID to $PROJECT_ROOT/.robot_domain_id" >&2
    exit 2
  fi
fi
if [[ -z "$domain_id" ]]; then
  echo "Error: ROS Domain ID must not be empty" >&2
  exit 2
fi
if [[ ! "$domain_id" =~ ^[0-9]+$ ]]; then
  echo "Error: ROS Domain ID must be an integer from 0 to 232: $domain_id" >&2
  exit 2
fi
domain_id=$((10#$domain_id))
if (( domain_id > 232 )); then
  echo "Error: ROS Domain ID must be an integer from 0 to 232: $domain_id" >&2
  exit 2
fi
echo "ROS Domain ID: $domain_id (source: $domain_id_source)"

if (( EUID == 0 )); then
  echo "Error: run this script as a regular user; only the hardware process uses sudo" >&2
  exit 1
fi

if [[ -z "${RMW_IMPLEMENTATION:-}" ]]; then
  if [[ "$interface" == "--local" ]]; then
    export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
  else
    export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
  fi
fi

if [[ "$interface" == "--local" ]]; then
  if [[ "$RMW_IMPLEMENTATION" != "rmw_cyclonedds_cpp" ]]; then
    echo "Error: --local requires CycloneDDS on loopback; unset RMW_IMPLEMENTATION or specify a network interface" >&2
    exit 2
  fi
else
  if ! ip link show "$interface" >/dev/null 2>&1; then
    echo "Error: specify a valid network interface, for example enp4s0" >&2
    ip -brief link
    exit 1
  fi
  local_ip="$(ip -4 -o address show "$interface" scope global | awk 'NR == 1 {sub(/\/.*/, "", $4); print $4}')"
  if [[ -z "$local_ip" ]]; then
    echo "Error: network interface $interface has no IPv4 address" >&2
    exit 1
  fi
fi

if [[ "$input_mode" != "keyboard" && "$input_mode" != "gamepad" ]]; then
  echo "Error: input mode must be keyboard or gamepad" >&2
  exit 2
fi
if [[ "$input_mode" == "keyboard" && $# -ge 4 ]]; then
  echo "Error: a joystick device may only be specified in gamepad mode" >&2
  exit 2
fi
if [[ "$input_mode" == "gamepad" && ( ! -c "$gamepad_device" || ! -r "$gamepad_device" ) ]]; then
  echo "Error: gamepad device is not readable: $gamepad_device; connect the gamepad and check /dev/input/js*" >&2
  exit 2
fi
keyboard_tty_fd=""
if [[ "$input_mode" == "keyboard" ]]; then
  if ! exec {keyboard_tty_fd}</dev/tty; then
    echo "Error: keyboard mode requires an interactive terminal" >&2
    exit 2
  fi
fi

ensure_controller_built

source_ros_runtime
source_setup_file "$CONTROLLER_SETUP"
check_controller_runtime

export ROS_DOMAIN_ID="$domain_id"
export ROS_LOCALHOST_ONLY=0
if [[ "$RMW_IMPLEMENTATION" == "rmw_fastrtps_cpp" ]]; then
  require_file "$MAKER_L01_ROS2_ROOT/scripts/fastdds_real.xml" "FastDDS physical-robot profile template"
  profile_file="/tmp/maker_fastdds_${UID}_${interface}.xml"
  sed "s/__MAKER_LOCAL_IP__/$local_ip/g" "$MAKER_L01_ROS2_ROOT/scripts/fastdds_real.xml" > "$profile_file"
  unset RMW_FASTRTPS_USE_QOS_FROM_XML
  export FASTDDS_DEFAULT_PROFILES_FILE="$profile_file"
elif [[ "$RMW_IMPLEMENTATION" == "rmw_cyclonedds_cpp" ]]; then
  local_cyclonedds_uri='<CycloneDDS><Domain Id="any"><General><Interfaces><NetworkInterface name="lo" multicast="true"/></Interfaces><AllowMulticast>true</AllowMulticast></General></Domain></CycloneDDS>'
  if [[ "$interface" == "--local" ]]; then
    export CYCLONEDDS_URI="$local_cyclonedds_uri"
  else
    export CYCLONEDDS_URI="${CYCLONEDDS_URI:-$local_cyclonedds_uri}"
  fi
else
  echo "Error: the physical-robot launcher supports only FastDDS or CycloneDDS: $RMW_IMPLEMENTATION" >&2
  exit 2
fi
export GIGA_WBC_GMR_ROOT="${GIGA_WBC_GMR_ROOT:-$PROJECT_ROOT/../teleop/gmr}"
prepare_gmr_model
require_file "$MAKER_L01_ROS2_ROOT/lib/hardware_l01/hardware_l01" "maker_l01 hardware executable"

conflicting_service="${MAKER_L01_CONFLICTING_SERVICE:-}"
if [[ -n "$conflicting_service" ]] && systemctl is-active --quiet "$conflicting_service"; then
  echo "Error: conflicting control service $conflicting_service is active; do not run two hardware controllers" >&2
  exit 1
fi
if pgrep -x hardware_l01 >/dev/null; then
  echo "Error: a hardware_l01 process is already running; identify and stop it first" >&2
  exit 1
fi
echo "Only the hardware process requires root privileges; validating sudo credentials"
sudo -v

hardware_pid=""
services_pid=""
remote_pid=""
controller_pid=""
hardware_stop_dir=""
remote_config_file=""
cleanup() {
  local pid attempt alive
  if [[ -n "$hardware_stop_dir" ]]; then
    mkdir "$hardware_stop_dir/stop" 2>/dev/null || true
  fi
  for pid in "$controller_pid" "$services_pid"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" >/dev/null 2>&1; then
      kill -TERM -- "-$pid" >/dev/null 2>&1 || true
    fi
  done
  if [[ -n "$remote_pid" ]]; then
    kill -TERM "$remote_pid" >/dev/null 2>&1 || true
  fi
  for ((attempt = 0; attempt < 40; attempt++)); do
    alive=false
    for pid in "$controller_pid" "$services_pid"; do
      if [[ -n "$pid" ]] && kill -0 -- "-$pid" >/dev/null 2>&1; then
        alive=true
      fi
    done
    if [[ -n "$remote_pid" ]] && kill -0 "$remote_pid" >/dev/null 2>&1; then
      alive=true
    fi
    if [[ "$alive" == false ]]; then
      break
    fi
    sleep 0.1
  done
  for pid in "$controller_pid" "$services_pid"; do
    if [[ -n "$pid" ]] && kill -0 -- "-$pid" >/dev/null 2>&1; then
      echo "Process group $pid did not exit after TERM; forcing shutdown" >&2
      kill -KILL -- "-$pid" >/dev/null 2>&1 || true
    fi
  done
  if [[ -n "$remote_pid" ]] && kill -0 "$remote_pid" >/dev/null 2>&1; then
    kill -KILL "$remote_pid" >/dev/null 2>&1 || true
  fi
  for pid in "$controller_pid" "$remote_pid" "$services_pid" "$hardware_pid"; do
    if [[ -n "$pid" ]]; then
      wait "$pid" >/dev/null 2>&1 || true
    fi
  done
  if [[ -n "$hardware_stop_dir" ]]; then
    rmdir "$hardware_stop_dir/stop" "$hardware_stop_dir" 2>/dev/null || true
  fi
  if [[ -n "$remote_config_file" ]]; then
    rm -f -- "$remote_config_file"
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

mkdir -p "$PROJECT_ROOT/build"
hardware_stop_dir="$(mktemp -d "$PROJECT_ROOT/build/l01_hardware_XXXXXXXX")"
remote_config="$PROJECT_ROOT/src/remote_controller/config/xbox_default.yaml"
if [[ "$input_mode" == "gamepad" ]]; then
  remote_config_file="$(mktemp "$PROJECT_ROOT/build/real_remote_XXXXXXXX")"
  remote_config="$(prepare_remote_config \
    "$remote_config" "$remote_config_file" "$gamepad_device")"
fi

if [[ "$interface" == "--local" ]]; then
  echo "Starting maker_l01 hardware on CycloneDDS/lo: Domain ID $domain_id, motors powered, head enabled"
else
  echo "Starting maker_l01 hardware on $interface ($local_ip): Domain ID $domain_id, motors powered, head enabled, DDS $RMW_IMPLEMENTATION"
fi
if [[ "$RMW_IMPLEMENTATION" == "rmw_fastrtps_cpp" ]]; then
  dds_configuration="$FASTDDS_DEFAULT_PROFILES_FILE"
else
  dds_configuration="$CYCLONEDDS_URI"
fi
sudo -n /bin/bash "$PROJECT_ROOT/scripts/guarded_hardware.sh" \
  "$$" "$hardware_stop_dir" /bin/bash -c '
    source "$1"
    source "$2"
    export ROS_DOMAIN_ID="$3" ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION="$4"
    if [[ "$4" == "rmw_fastrtps_cpp" ]]; then
      export FASTDDS_DEFAULT_PROFILES_FILE="$5"
      unset CYCLONEDDS_URI
    else
      export CYCLONEDDS_URI="$5"
      unset FASTDDS_DEFAULT_PROFILES_FILE
    fi
    exec "$6" --ros-args \
      -p hardware_config/imu:=true \
      -p hardware_config/motor_pwr:="$7" \
      -p hardware_config/motor_disable:="$8" \
      -p hardware_config/parallel_joint:=true
  ' hardware_l01 "$ROS_SETUP" "$MAKER_L01_ROS2_ROOT/setup.bash" \
  "$domain_id" "$RMW_IMPLEMENTATION" "$dds_configuration" \
  "$MAKER_L01_ROS2_ROOT/lib/hardware_l01/hardware_l01" true \
  "$motor_disable" &
hardware_pid="$!"

if [[ "$input_mode" == "keyboard" ]]; then
  echo "Starting keyboard input (motion_commands): W/S forward/backward, A/D lateral, Q/E turn, Space stop, n/p/z/g state selection, Esc exit"
  "$REMOTE_EXECUTABLE" --driver keyboard --config "$remote_config" <&"$keyboard_tty_fd" &
  remote_pid="$!"
  exec {keyboard_tty_fd}<&-
else
  echo "Starting gamepad input (motion_commands): $gamepad_device"
  setsid "$REMOTE_EXECUTABLE" --driver joystick --config "$remote_config" &
  remote_pid="$!"
fi

echo "Starting GIGA_WBC PICO services"
setsid "$PROJECT_ROOT/scripts/giga_wbc_services.sh" &
services_pid="$!"

echo "Starting maker_l01 GIGA_WBC controller"
setsid ros2 launch maker_l01_controller controller.launch.py topic_prefix:=hardware/ &
controller_pid="$!"

pids=("$hardware_pid" "$remote_pid" "$controller_pid" "$services_pid")
wait -n "${pids[@]}" || true
echo "A physical-robot process exited; stopping the remaining processes" >&2
exit 1
