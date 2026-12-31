#!/usr/bin/env bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ROS_SETUP="${ROS_SETUP:-/opt/ros/humble/setup.bash}"
MAKER_L01_ROS2_ROOT="${MAKER_L01_ROS2_ROOT:-/opt/maker_l01_ros2}"
CONTROLLER_SETUP="$PROJECT_ROOT/install/setup.bash"
REMOTE_EXECUTABLE="$PROJECT_ROOT/install/remote_controller/lib/remote_controller/remote_controller"

require_file() {
  local path="$1"
  local description="$2"
  if [[ ! -f "$path" ]]; then
    echo "Error: $description not found: $path" >&2
    exit 1
  fi
}

source_setup_file() {
  local setup_file="$1"
  if [[ $- == *u* ]]; then
    set +u
    source "$setup_file"
    set -u
  else
    source "$setup_file"
  fi
}

source_ros_runtime() {
  require_file "$ROS_SETUP" "ROS 2 environment"
  require_file "$MAKER_L01_ROS2_ROOT/setup.bash" "maker_l01 ROS 2 runtime"
  source_setup_file "$ROS_SETUP"
  source_setup_file "$MAKER_L01_ROS2_ROOT/setup.bash"
}

prepare_remote_config() {
  python3 -B - "$@" <<'PY'
from pathlib import Path
import sys

import yaml

source, destination, device = sys.argv[1:]
with Path(source).open(encoding="utf-8") as stream:
    config = yaml.safe_load(stream)
if not isinstance(config, dict):
    raise ValueError("remote controller config must be a mapping")
sources = config.get("sources")
gamepad = sources.get("gamepad") if isinstance(sources, dict) else None
if not isinstance(gamepad, dict):
    raise ValueError("remote controller config has no gamepad source")
gamepad["device"] = device
with Path(destination).open("w", encoding="utf-8") as stream:
    yaml.safe_dump(config, stream, allow_unicode=True, sort_keys=False)
print(destination)
PY
}

prepare_gmr_model() {
  export GIGA_WBC_GMR_MODEL="${GIGA_WBC_GMR_MODEL:-$(python3 -B \
    "$PROJECT_ROOT/scripts/prepare_sim_model.py" \
    "$PROJECT_ROOT/assets/maker_l01/xml/maker_l01.xml" \
    "$PROJECT_ROOT/build/gmr_model/xml")}"
  require_file "$GIGA_WBC_GMR_MODEL" "GIGA_WBC GMR model"
}

ensure_controller_built() {
  if [[ ! -f "$CONTROLLER_SETUP" || ! -x "$REMOTE_EXECUTABLE" ]]; then
    echo "Controller binaries not found; building the workspace first"
    "$PROJECT_ROOT/scripts/build.sh"
  fi
}

check_controller_runtime() {
  python3 -c '
import importlib.util
import sys

required = ("numpy", "yaml", "zmq", "mujoco", "mink", "qpsolvers", "daqp", "rich", "scipy", "rclpy", "communication")
missing = [name for name in required if importlib.util.find_spec(name) is None]
if not any(importlib.util.find_spec(name) is not None for name in ("onnxruntime", "openvino", "rknn")):
    missing.append("onnxruntime / openvino / rknn (at least one)")
if missing:
    print("Controller runtime dependencies are missing: " + ", ".join(missing), file=sys.stderr)
    sys.exit(1)
'
}
