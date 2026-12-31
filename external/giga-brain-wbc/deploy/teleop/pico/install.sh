#!/usr/bin/env bash
# Install the XRoboToolkit PC service and a dedicated PICO teleop environment.
set -Eeuo pipefail
trap 'status=$?; echo "ERROR: PICO setup failed at line $LINENO: $BASH_COMMAND (exit $status)" >&2' ERR

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../" && pwd)"
cd "$ROOT"

ARCH="$(uname -m)"
if [[ -n "${WBC_UBUNTU_VERSION:-}" ]]; then
    UBUNTU="$WBC_UBUNTU_VERSION"
else
    UBUNTU="$(. /etc/os-release && echo "$VERSION_ID")"
fi

mkdir -p "$ROOT/deploy/teleop/pico/third_party/downloads"
case "$ARCH" in
    x86_64)
        [[ "$UBUNTU" == 22.04 || "$UBUNTU" == 24.04 ]] || {
            echo "Set WBC_UBUNTU_VERSION to 22.04 or 24.04 for the XRoboToolkit package." >&2
            exit 1
        }
        SERVICE_URL="https://github.com/XR-Robotics/XRoboToolkit-PC-Service/releases/download/v1.0.0/XRoboToolkit_PC_Service_1.0.0_ubuntu_${UBUNTU}_amd64.deb"
        SERVICE_DEB="$ROOT/deploy/teleop/pico/third_party/downloads/XRoboToolkit_PC_Service_1.0.0_ubuntu_${UBUNTU}_amd64.deb"
        ;;
    aarch64|arm64)
        SERVICE_URL="https://github.com/XR-Robotics/XRoboToolkit-PC-Service/releases/download/v1.0.0/XRoboToolkit-PC-Service_1.0.0.0_arm64.deb"
        SERVICE_DEB="$ROOT/deploy/teleop/pico/third_party/downloads/XRoboToolkit-PC-Service_1.0.0.0_arm64.deb"
        ;;
    *)
        echo "Unsupported PICO host architecture: $ARCH" >&2
        exit 1
        ;;
esac

if [[ ! -f "$SERVICE_DEB" ]]; then
    echo "Downloading $(basename "$SERVICE_DEB")..."
    if ! curl -fL --retry 3 --retry-delay 2 --connect-timeout 15 \
        "$SERVICE_URL" -o "$SERVICE_DEB"; then
        rm -f "$SERVICE_DEB"
        echo "ERROR: failed to download $SERVICE_URL" >&2
        echo "Check network access, or place the package manually at:" >&2
        echo "  $SERVICE_DEB" >&2
        exit 1
    fi
fi
INSTALLED_SERVICE="$(dpkg-query -W -f='${Status} ${Version}' roboticsservice 2>/dev/null || true)"
if [[ "$INSTALLED_SERVICE" == "install ok installed 1.0.0.0" ]]; then
    echo "RoboticsService 1.0.0.0 is already installed."
elif ! sudo apt-get install -y "$SERVICE_DEB"; then
    echo "ERROR: failed to install $SERVICE_DEB" >&2
    exit 1
fi

PICO_VENV="$ROOT/.venv-pico"
PY="$PICO_VENV/bin/python"
if [[ -x "$PY" ]]; then
    VENV_VERSION="$("$PY" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' 2>/dev/null || true)"
    if [[ "$VENV_VERSION" != "3.11" ]]; then
        echo "Recreating .venv-pico (found Python ${VENV_VERSION:-unknown})..."
        rm -rf "$PICO_VENV"
    fi
fi

if [[ ! -x "$PY" ]]; then
    PYTHON_BIN=""
    if command -v uv >/dev/null 2>&1; then
        PYTHON_BIN="$(uv python find 3.11 2>/dev/null || true)"
        if [[ -z "$PYTHON_BIN" ]]; then
            echo "Installing Python 3.11 via uv..."
            uv python install 3.11
            PYTHON_BIN="$(uv python find 3.11)"
        fi
    elif command -v python3.11 >/dev/null 2>&1; then
        PYTHON_BIN="$(command -v python3.11)"
    else
        echo "ERROR: Python 3.11 was not found." >&2
        echo "Install it with 'uv python install 3.11' or your package manager." >&2
        exit 1
    fi
    "$PYTHON_BIN" -m venv "$PICO_VENV"
fi

source "$PICO_VENV/bin/activate"

# PICO retargeting runs comfortably on CPU. Use the CPU wheel on aarch64 so
# the installer does not pull the full CUDA 13 dependency set on Orin.
PICO_TORCH_VERSION="${WBC_PICO_TORCH_VERSION:-2.9.1+cpu}"
if ! "$PY" -c "import torch" >/dev/null 2>&1; then
    echo "Installing PyTorch ${PICO_TORCH_VERSION}..."
    "$PY" -m pip install \
        --index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url "${PIP_INDEX_URL:-https://pypi.org/simple}" \
        "torch==${PICO_TORCH_VERSION}"
fi

echo "Installing PICO Python dependencies..."
"$PY" -m pip install -e ".[pico]"
"$PY" -m pip install cmake scikit-build-core

PYBIND="$ROOT/deploy/teleop/pico/third_party/XRoboToolkit-PC-Service-Pybind"
if [[ ! -d "$PYBIND/.git" ]]; then
    if ! git clone --depth 1 \
        https://github.com/XR-Robotics/XRoboToolkit-PC-Service-Pybind.git "$PYBIND"; then
        rm -rf "$PYBIND"
        echo "ERROR: failed to clone $PYBIND" >&2
        exit 1
    fi
fi
"$PY" -m pip install --no-build-isolation -e "$PYBIND"

mkdir -p "$ROOT/local"
cat > "$ROOT/local/pico-env.sh" <<EOF
if [[ -f "$ROOT/local/deploy-env.sh" ]]; then
    source "$ROOT/local/deploy-env.sh"
fi
source "$ROOT/.venv-pico/bin/activate"
EOF
source "$ROOT/local/pico-env.sh"
"$PY" -c "import xrobotoolkit_sdk; print('PICO teleop dependencies ready')"
echo "PICO setup complete. Source local/pico-env.sh before running the PICO manager."

