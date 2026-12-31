#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
source_ros_runtime

cd "$PROJECT_ROOT"
colcon build --symlink-install --packages-select maker_l01_controller remote_controller

echo "Build complete: $CONTROLLER_SETUP"
