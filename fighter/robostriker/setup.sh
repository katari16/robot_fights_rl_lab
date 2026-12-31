#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

ROBOSTRIKER_UV="${ROBOSTRIKER_UV:-uv}"
ROBOSTRIKER_LAB_DIR="${ROBOSTRIKER_LAB_DIR:-/tmp/robostriker-IsaacLab}"
ROBOSTRIKER_PYTHON="$PWD/fighter/robostriker/.venv/bin/python"
ROBOSTRIKER_LAB_COMMIT=37ddf626871758333d6ed89cf64ad702aef127d0

if [ ! -x "$ROBOSTRIKER_PYTHON" ]; then
    "$ROBOSTRIKER_UV" venv --python 3.11 fighter/robostriker/.venv
fi
"$ROBOSTRIKER_UV" pip install --python "$ROBOSTRIKER_PYTHON" gdown
"$ROBOSTRIKER_PYTHON" fighter/robostriker/bootstrap.py
if [ ! -d "$ROBOSTRIKER_LAB_DIR" ]; then
    git clone --branch v2.3.2 --depth 1 https://github.com/isaac-sim/IsaacLab.git "$ROBOSTRIKER_LAB_DIR"
fi
test "$(git -C "$ROBOSTRIKER_LAB_DIR" rev-parse HEAD)" = "$ROBOSTRIKER_LAB_COMMIT"
"$ROBOSTRIKER_UV" pip install --python "$ROBOSTRIKER_PYTHON" \
    --no-deps -r fighter/robostriker/requirements.lock --extra-index-url https://pypi.nvidia.com \
    --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
printf 'setuptools<81\n' > fighter/robostriker/.venv/build-constraints.txt
"$ROBOSTRIKER_UV" pip install --python "$ROBOSTRIKER_PYTHON" \
    -b fighter/robostriker/.venv/build-constraints.txt --no-deps \
    -e "$ROBOSTRIKER_LAB_DIR/source/isaaclab" \
    -e "$ROBOSTRIKER_LAB_DIR/source/isaaclab_assets" \
    -e "$ROBOSTRIKER_LAB_DIR/source/isaaclab_tasks" \
    -e "$ROBOSTRIKER_LAB_DIR/source/isaaclab_rl" \
    -e external/RoboStriker-Preview/source/whole_body_tracking \
    -e external/RoboStriker-Preview/source/whole_body_tracking/whole_body_tracking/rsl_rl
"$ROBOSTRIKER_PYTHON" fighter/robostriker/bootstrap.py --verify-only
