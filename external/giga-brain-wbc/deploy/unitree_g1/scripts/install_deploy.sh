#!/usr/bin/env bash
# Install and build the G1 deployment stack.
#
# TensorRT cannot be downloaded here because NVIDIA requires its own download
# terms/login. The installer detects x86_64 desktop vs Jetson/Orin and expects
# TensorRT 10.13.x or 10.7.x respectively.
set -Eeuo pipefail
trap 'status=$?; echo "ERROR: deployment setup failed at line $LINENO: $BASH_COMMAND (exit $status)" >&2' ERR

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

WITH_SIM=false
PLATFORM=""
IS_JETSON=false
SKIP_APT=false
SKIP_BUILD=false
ORT_VERSION="${WBC_ORT_VERSION:-1.16.3}"
CPPZMQ_VERSION="${WBC_CPPZMQ_VERSION:-4.10.0}"
TENSORRT_EXPECTED=""
JETSON_CUDA_LIB_DIR=""
JETSON_NVIDIA_LIB_DIR=""

usage() {
    cat <<'USAGE'
Usage: bash deploy/unitree_g1/scripts/install_deploy.sh [OPTIONS]

Options:
  --with-sim      Install the Python/MuJoCo/Unitree Python environment.
  --no-sim        Install only the C++ controller runtime (default).
  --skip-apt      Do not install packages with apt-get.
  --skip-build    Install dependencies and write local/deploy-env.sh only.
  -h, --help      Show this help.

Platform and TensorRT version are detected automatically:
  x86_64 desktop       -> TensorRT 10.13.x (required)
  Jetson / G1 Orin     -> TensorRT 10.7.x  (required)
  Mismatched versions can produce incorrect inference and unsafe motion.
  WBC_ALLOW_UNTESTED_TENSORRT=1 bypasses the check for debugging only.

Before running:
  export TensorRT_ROOT=$HOME/TensorRT-10.13   # x86_64 desktop
  export TensorRT_ROOT=$HOME/TensorRT-10.7    # Jetson / G1 Orin

Examples:
  bash deploy/unitree_g1/scripts/install_deploy.sh
  bash deploy/unitree_g1/scripts/install_deploy.sh --with-sim

Environment overrides:
  WBC_ORT_VERSION      ONNX Runtime version (default: 1.16.3)
  WBC_CPPZMQ_VERSION   cppzmq version (default: 4.10.0)
USAGE
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --with-sim) WITH_SIM=true ;;
        --no-sim) WITH_SIM=false ;;
        --skip-apt) SKIP_APT=true ;;
        --skip-build) SKIP_BUILD=true ;;
        --desktop|--orin)
            echo "WARNING: $1 is deprecated; the platform is detected automatically." >&2
            ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

detect_platform() {
    local arch model
    arch="$(uname -m)"
    case "$arch" in
        x86_64|amd64)
            PLATFORM="x86_64"
            ;;
        aarch64|arm64)
            PLATFORM="aarch64"
            if [[ -f /etc/nv_tegra_release ]] ||
                [[ -d /usr/src/jetson_multimedia_api ]] ||
                command -v jetson_release >/dev/null 2>&1; then
                IS_JETSON=true
            elif [[ -f /proc/device-tree/model ]]; then
                model="$(tr -d '\0' </proc/device-tree/model)"
                if [[ "$model" =~ (Jetson|Orin|Thor) ]]; then
                    IS_JETSON=true
                fi
            fi
            if [[ "$IS_JETSON" == true ]]; then
                PLATFORM="jetson"
            fi
            ;;
        *)
            echo "ERROR: unsupported architecture: $arch" >&2
            exit 1
            ;;
    esac
    if [[ "$IS_JETSON" == true ]]; then
        echo "==> Detected Jetson/Orin (aarch64)"
    else
        echo "==> Detected $PLATFORM"
    fi
}

detect_platform

if [[ -z "${TensorRT_ROOT:-}" ]]; then
    for candidate in \
        "$HOME/TensorRT" "$HOME"/TensorRT-* "$HOME"/TensorRT/* \
        /opt/TensorRT* /opt/TensorRT/* \
        /usr/local/TensorRT* /usr/local/TensorRT/*; do
        if [[ -f "$candidate/include/NvInfer.h" ]]; then
            TensorRT_ROOT="$candidate"
            export TensorRT_ROOT
            break
        fi
    done
fi
if [[ -z "${TensorRT_ROOT:-}" || ! -f "$TensorRT_ROOT/include/NvInfer.h" ]]; then
    echo "TensorRT was not found." >&2
    echo "Download the matching NVIDIA TAR archive and set TensorRT_ROOT first:" >&2
    if [[ "$PLATFORM" == x86_64 ]]; then
        echo "  export TensorRT_ROOT=$HOME/TensorRT-10.13" >&2
    else
        echo "  export TensorRT_ROOT=$HOME/TensorRT-10.7" >&2
    fi
    exit 1
fi
TensorRT_ROOT="${TensorRT_ROOT%/}"
export TensorRT_ROOT

tensorrt_version_part() {
    local part="$1"
    local version_file="$TensorRT_ROOT/include/NvInferVersion.h"
    local value
    # TensorRT 10.13 aliases NV_TENSORRT_* to TRT_*_ENTERPRISE macros.
    value=$(sed -n -E "/^[[:space:]]*#[[:space:]]*define[[:space:]]+TRT_${part}_ENTERPRISE[[:space:]]+([0-9]+).*/{s//\1/p;q}" "$version_file")
    if [[ -z "$value" ]]; then
        value=$(sed -n -E "/^[[:space:]]*#[[:space:]]*define[[:space:]]+NV_TENSORRT_${part}[[:space:]]+([0-9]+).*/{s//\1/p;q}" "$version_file")
    fi
    printf '%s' "$value"
}

validate_tensorrt() {
    local version_file="$TensorRT_ROOT/include/NvInferVersion.h"
    if [[ ! -f "$version_file" ]]; then
        echo "ERROR: $version_file not found; the TensorRT archive is incomplete." >&2
        echo "Re-extract the TensorRT TAR package and point TensorRT_ROOT at its top-level directory." >&2
        exit 1
    fi

    local major minor patch build
    major="$(tensorrt_version_part MAJOR)"
    minor="$(tensorrt_version_part MINOR)"
    patch="$(tensorrt_version_part PATCH)"
    build="$(tensorrt_version_part BUILD)"
    if [[ -z "$major" || -z "$minor" ]]; then
        echo "ERROR: could not read the TensorRT version from $version_file" >&2
        exit 1
    fi

    local expected label
    if [[ "$PLATFORM" == x86_64 ]]; then
        expected="10.13"
        label="x86_64 desktop"
    else
        expected="10.7"
        label="Jetson/Orin"
    fi

    echo "==> Found TensorRT ${major}.${minor}.${patch}.${build} at $TensorRT_ROOT"
    if [[ "${major}.${minor}" != "$expected" ]]; then
        echo "ERROR: TensorRT ${major}.${minor}.${patch}.${build} is not supported for $label." >&2
        echo "Required: TensorRT ${expected}.x." >&2
        echo "A mismatched TensorRT version can produce incorrect inference results and unsafe motion." >&2
        echo "Download the matching TAR package: https://developer.nvidia.com/tensorrt/downloads" >&2
        if [[ "$PLATFORM" == x86_64 ]]; then
            echo "This host requires the x86_64 desktop TensorRT TAR." >&2
        else
            echo "This host requires the Jetson/Orin TensorRT TAR." >&2
        fi
        if [[ "${WBC_ALLOW_UNTESTED_TENSORRT:-0}" == "1" ]]; then
            echo "WARNING: WBC_ALLOW_UNTESTED_TENSORRT=1; continuing with an untested version." >&2
        else
            echo "Set WBC_ALLOW_UNTESTED_TENSORRT=1 only for debugging, never for robot deployment." >&2
            exit 1
        fi
    fi
    TENSORRT_EXPECTED="$expected"
    export TENSORRT_EXPECTED
}

detect_cuda() {
    if [[ -n "${CUDAToolkit_ROOT:-}" && -x "$CUDAToolkit_ROOT/bin/nvcc" ]]; then
        CUDAToolkit_ROOT="${CUDAToolkit_ROOT%/}"
        export CUDAToolkit_ROOT
        return 0
    fi
    if command -v nvcc >/dev/null 2>&1; then
        CUDAToolkit_ROOT="$(dirname "$(dirname "$(command -v nvcc)")")"
    elif [[ -x /usr/local/cuda/bin/nvcc ]]; then
        CUDAToolkit_ROOT=/usr/local/cuda
    else
        while IFS= read -r candidate; do
            if [[ -x "$candidate/bin/nvcc" ]]; then
                CUDAToolkit_ROOT="$candidate"
                break
            fi
        done < <(find /usr/local /opt -maxdepth 1 -type d -name 'cuda*' 2>/dev/null | sort -Vr)
    fi
    CUDAToolkit_ROOT="${CUDAToolkit_ROOT:-}"
    CUDAToolkit_ROOT="${CUDAToolkit_ROOT%/}"
    export CUDAToolkit_ROOT
    if [[ -z "$CUDAToolkit_ROOT" || ! -x "$CUDAToolkit_ROOT/bin/nvcc" ]]; then
        echo "ERROR: CUDA Toolkit was not found. Install CUDA/JetPack 6 or set CUDAToolkit_ROOT." >&2
        exit 1
    fi
    echo "==> Using CUDA Toolkit at $CUDAToolkit_ROOT"
}

install_apt_packages() {
    if [[ "$SKIP_APT" == true ]]; then
        echo "==> Skipping apt package installation (--skip-apt)."
        return 0
    fi
    if ! command -v apt-get >/dev/null 2>&1; then
        echo "ERROR: apt-get was not found. This installer supports Debian/Ubuntu hosts." >&2
        echo "Install the dependencies manually, then re-run with --skip-apt." >&2
        exit 1
    fi

    echo "==> Installing system packages with apt..."
    if ! sudo apt-get update; then
        echo "ERROR: apt-get update failed. Check your network and apt sources." >&2
        exit 1
    fi
    if ! sudo apt-get install -y \
        build-essential cmake git pkg-config wget curl \
        libeigen3-dev libmsgpack-dev libzmq3-dev \
        nlohmann-json3-dev zlib1g-dev; then
        echo "ERROR: failed to install the required apt packages." >&2
        exit 1
    fi
    if [[ "$WITH_SIM" == true ]] &&
        ! command -v python3.11 >/dev/null 2>&1 &&
        ! command -v uv >/dev/null 2>&1; then
        if ! sudo apt-get install -y python3.11 python3.11-venv; then
            echo "ERROR: failed to install python3.11; install it manually or use uv." >&2
            exit 1
        fi
    fi
}

download_file() {
    local url="$1" destination="$2"
    echo "==> Downloading $(basename "$destination")..."
    if ! curl -fL --retry 3 --retry-delay 2 "$url" -o "$destination"; then
        rm -f "$destination"
        echo "ERROR: failed to download $url" >&2
        echo "Check your network connection and retry." >&2
        exit 1
    fi
}

find_onnxruntime() {
    if [[ -n "${onnxruntime_ROOT:-}" && -f "$onnxruntime_ROOT/include/onnxruntime_cxx_api.h" ]]; then
        onnxruntime_ROOT="${onnxruntime_ROOT%/}"
        export onnxruntime_ROOT
        echo "==> Using ONNX Runtime at $onnxruntime_ROOT"
        return 0
    fi
    for candidate in \
        "$ROOT/local/onnxruntime" \
        /opt/onnxruntime \
        /usr/local/onnxruntime \
        /usr/local; do
        if [[ -f "$candidate/include/onnxruntime_cxx_api.h" ]]; then
            onnxruntime_ROOT="$candidate"
            export onnxruntime_ROOT
            echo "==> Using ONNX Runtime at $onnxruntime_ROOT"
            return 0
        fi
    done

    local asset
    case "$(uname -m)" in
        x86_64) asset=x64 ;;
        aarch64|arm64) asset=aarch64 ;;
        *) echo "ERROR: unsupported architecture for automatic ONNX Runtime download: $(uname -m)" >&2; exit 1 ;;
    esac
    local archive="$ROOT/local/onnxruntime-linux-${asset}-${ORT_VERSION}.tgz"
    local extracted="$ROOT/local/onnxruntime-linux-${asset}-${ORT_VERSION}"
    mkdir -p "$ROOT/local"
    if [[ ! -f "$extracted/include/onnxruntime_cxx_api.h" ]]; then
        if [[ ! -f "$archive" ]]; then
            download_file \
                "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-${asset}-${ORT_VERSION}.tgz" \
                "$archive"
        fi
        if ! tar -xzf "$archive" -C "$ROOT/local"; then
            rm -f "$archive"
            rm -rf "$extracted"
            echo "ERROR: failed to extract $archive; the download may be corrupted." >&2
            exit 1
        fi
    fi
    if [[ ! -f "$extracted/include/onnxruntime_cxx_api.h" ]]; then
        echo "ERROR: ONNX Runtime extraction did not produce $extracted/include/onnxruntime_cxx_api.h" >&2
        exit 1
    fi
    onnxruntime_ROOT="$extracted"
    export onnxruntime_ROOT
}

install_cppzmq() {
    # cppzmq is header-only and is not packaged for Ubuntu 22.04 (JetPack 6).
    local system_header
    for system_header in /usr/include/zmq.hpp /usr/local/include/zmq.hpp; do
        if [[ -f "$system_header" ]]; then
            echo "==> Using cppzmq headers from $(dirname "$system_header")"
            return 0
        fi
    done
    if [[ -n "${cppzmq_ROOT:-}" && -f "$cppzmq_ROOT/zmq.hpp" ]]; then
        return 0
    fi

    local archive="$ROOT/local/cppzmq-${CPPZMQ_VERSION}.tar.gz"
    local extracted="$ROOT/local/cppzmq-${CPPZMQ_VERSION}"
    mkdir -p "$ROOT/local"
    if [[ ! -f "$extracted/zmq.hpp" ]]; then
        if [[ ! -f "$archive" ]]; then
            download_file \
                "https://github.com/zeromq/cppzmq/archive/refs/tags/v${CPPZMQ_VERSION}.tar.gz" \
                "$archive"
        fi
        if ! tar -xzf "$archive" -C "$ROOT/local"; then
            rm -f "$archive"
            rm -rf "$extracted"
            echo "ERROR: failed to extract $archive; the download may be corrupted." >&2
            exit 1
        fi
    fi
    if [[ ! -f "$extracted/zmq.hpp" ]]; then
        echo "ERROR: cppzmq extraction did not produce $extracted/zmq.hpp" >&2
        exit 1
    fi
    cppzmq_ROOT="$extracted"
    export cppzmq_ROOT
}

setup_jetson_libraries() {
    # Orin needs both the CUDA aarch64 libraries and NVIDIA's runtime directory.
    # TensorRT expects libcudla.so.1, which some JetPack images only ship as
    # libnvcudla.so; create the compatibility symlink when needed.
    if [[ "$IS_JETSON" != true ]]; then
        return 0
    fi

    local cuda_target_lib="$CUDAToolkit_ROOT/targets/aarch64-linux/lib"
    if [[ -d "$cuda_target_lib" ]]; then
        JETSON_CUDA_LIB_DIR="$cuda_target_lib"
        echo "==> Adding CUDA aarch64 libraries for DLA: $JETSON_CUDA_LIB_DIR"
    fi

    local nvidia_lib_dir="/usr/lib/aarch64-linux-gnu/nvidia"
    if [[ -d "$nvidia_lib_dir" ]]; then
        JETSON_NVIDIA_LIB_DIR="$nvidia_lib_dir"
        echo "==> Adding NVIDIA runtime libraries for DLA: $JETSON_NVIDIA_LIB_DIR"
        local cuda_has_cudla=false
        if [[ -e "$CUDAToolkit_ROOT/lib64/libcudla.so.1" ||
              -e "$CUDAToolkit_ROOT/lib/libcudla.so.1" ||
              -e "$CUDAToolkit_ROOT/targets/aarch64-linux/lib/libcudla.so.1" ]]; then
            cuda_has_cudla=true
        fi
        if [[ -f "$nvidia_lib_dir/libnvcudla.so" ]]; then
            if [[ "$cuda_has_cudla" == false && ! -e "$nvidia_lib_dir/libcudla.so.1" ]]; then
                echo "==> Creating DLA compatibility symlink: $nvidia_lib_dir/libcudla.so.1"
                if ! sudo ln -sf libnvcudla.so "$nvidia_lib_dir/libcudla.so.1"; then
                    echo "WARNING: could not create $nvidia_lib_dir/libcudla.so.1" >&2
                    echo "  Run: sudo ln -sf libnvcudla.so $nvidia_lib_dir/libcudla.so.1" >&2
                fi
            fi
            if [[ "$cuda_has_cudla" == false && ! -e "$nvidia_lib_dir/libcudla.so" ]]; then
                if ! sudo ln -sf libnvcudla.so "$nvidia_lib_dir/libcudla.so"; then
                    echo "WARNING: could not create $nvidia_lib_dir/libcudla.so" >&2
                fi
            fi
        fi
    elif [[ -z "$JETSON_CUDA_LIB_DIR" ]]; then
        echo "WARNING: no Jetson DLA library directory was found." >&2
        echo "  Checked: $cuda_target_lib" >&2
        echo "  Checked: $nvidia_lib_dir" >&2
        echo "  TensorRT DLA may fail at runtime; install the full JetPack 6 SDK." >&2
    fi
}

install_python_environment() {
    [[ "$WITH_SIM" == true ]] || return 0
    echo "==> Setting up the Python/MuJoCo environment..."

    local python_bin=""
    if command -v uv >/dev/null 2>&1; then
        python_bin="$(uv python find 3.11 2>/dev/null || true)"
        if [[ -z "$python_bin" ]]; then
            echo "==> Installing Python 3.11 via uv..."
            if ! uv python install 3.11; then
                echo "ERROR: failed to install Python 3.11 with uv." >&2
                exit 1
            fi
            python_bin="$(uv python find 3.11)"
        fi
    elif command -v python3.11 >/dev/null 2>&1; then
        python_bin="$(command -v python3.11)"
    else
        echo "ERROR: Python 3.11 was not found." >&2
        echo "Install it with 'uv python install 3.11' or your package manager, then retry." >&2
        exit 1
    fi
    if [[ -z "$python_bin" || ! -x "$python_bin" ]]; then
        echo "ERROR: could not locate a usable Python 3.11 interpreter." >&2
        exit 1
    fi

    if [[ -x "$ROOT/.venv-deploy/bin/python" ]]; then
        local venv_version
        venv_version="$("$ROOT/.venv-deploy/bin/python" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' 2>/dev/null || true)"
        if [[ "$venv_version" != "3.11" && "$venv_version" != "3.12" ]]; then
            echo "==> Recreating .venv-deploy (found Python ${venv_version:-unknown})..."
            rm -rf "$ROOT/.venv-deploy"
        fi
    fi
    if [[ ! -x "$ROOT/.venv-deploy/bin/python" ]]; then
        if ! "$python_bin" -m venv "$ROOT/.venv-deploy"; then
            echo "ERROR: failed to create $ROOT/.venv-deploy with $python_bin." >&2
            exit 1
        fi
    fi

    source "$ROOT/.venv-deploy/bin/activate"
    if ! python -m pip install -U pip; then
        echo "ERROR: failed to upgrade pip in $ROOT/.venv-deploy." >&2
        exit 1
    fi
    if ! python -m pip install -e ".[sim]"; then
        echo "ERROR: failed to install the [sim] Python dependencies." >&2
        exit 1
    fi
}

install_unitree_dependencies() {
    echo "==> Setting up Unitree SDK dependencies..."
    local install_python_sdk=0
    if [[ "$WITH_SIM" == true ]]; then
        install_python_sdk=1
    fi
    if ! WBC_INSTALL_PYTHON_SDK="$install_python_sdk" \
        bash "$ROOT/deploy/unitree_g1/scripts/setup_dependencies.sh"; then
        echo "ERROR: Unitree SDK dependency setup failed." >&2
        exit 1
    fi
    [[ "$WITH_SIM" == true ]] || return 0

    if [[ ! -d "$ROOT/deploy/unitree_g1/third_party/cyclonedds" ]]; then
        if ! git clone --depth 1 --branch 0.10.2 \
            https://github.com/eclipse-cyclonedds/cyclonedds.git \
            "$ROOT/deploy/unitree_g1/third_party/cyclonedds"; then
            echo "ERROR: failed to clone CycloneDDS." >&2
            exit 1
        fi
    fi
    # Orin images may ship a partial iceoryx installation. DDS shared memory
    # is not used by the controller, so disable it instead of failing the build.
    cmake -S "$ROOT/deploy/unitree_g1/third_party/cyclonedds" \
        -B "$ROOT/deploy/unitree_g1/third_party/cyclonedds/build" \
        -DCMAKE_INSTALL_PREFIX="$ROOT/deploy/unitree_g1/third_party/cyclonedds/install" \
        -DBUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF -DENABLE_SHM=OFF
    cmake --build "$ROOT/deploy/unitree_g1/third_party/cyclonedds/build" \
        --target install --parallel
    export CYCLONEDDS_HOME="$ROOT/deploy/unitree_g1/third_party/cyclonedds/install"
    source "$ROOT/.venv-deploy/bin/activate"
    python -m pip install -e "$ROOT/deploy/unitree_g1/third_party/unitree_sdk2_python"
}

write_environment() {
    mkdir -p "$ROOT/local"
    local ld_paths=("$TensorRT_ROOT/lib" "$onnxruntime_ROOT/lib" "$CUDAToolkit_ROOT/lib64")
    if [[ -n "$JETSON_CUDA_LIB_DIR" ]]; then
        ld_paths+=("$JETSON_CUDA_LIB_DIR")
    fi
    if [[ -n "$JETSON_NVIDIA_LIB_DIR" ]]; then
        ld_paths+=("$JETSON_NVIDIA_LIB_DIR")
    fi
    local ld_library_path="${ld_paths[0]}"
    local path
    for path in "${ld_paths[@]:1}"; do
        ld_library_path+=":$path"
    done

    echo "==> Writing $ROOT/local/deploy-env.sh"
    cat > "$ROOT/local/deploy-env.sh" <<EOF
export CUDAToolkit_ROOT="$CUDAToolkit_ROOT"
export TensorRT_ROOT="$TensorRT_ROOT"
export onnxruntime_ROOT="$onnxruntime_ROOT"
export PATH="$CUDAToolkit_ROOT/bin:\$PATH"
export LD_LIBRARY_PATH="$ld_library_path:\${LD_LIBRARY_PATH:-}"
EOF
    if [[ "$WITH_SIM" == true ]]; then
        cat >> "$ROOT/local/deploy-env.sh" <<EOF
export CYCLONEDDS_HOME="$CYCLONEDDS_HOME"
export LD_LIBRARY_PATH="$CYCLONEDDS_HOME/lib:\$LD_LIBRARY_PATH"
EOF
    fi
    source "$ROOT/local/deploy-env.sh"
}

build_controller() {
    if [[ "$SKIP_BUILD" == true ]]; then
        return 0
    fi
    echo "==> Configuring the controller build..."
    if ! cmake -S "$ROOT/deploy/unitree_g1" -B "$ROOT/deploy/unitree_g1/build" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCUDAToolkit_ROOT="$CUDAToolkit_ROOT" \
        -DTensorRT_ROOT="$TensorRT_ROOT" \
        -DTENSORRT_EXPECTED_VERSION="$TENSORRT_EXPECTED" \
        -Donnxruntime_ROOT="$onnxruntime_ROOT" \
        -Dcppzmq_ROOT="${cppzmq_ROOT:-}"; then
        echo "ERROR: CMake configuration failed. See the CMake output above." >&2
        exit 1
    fi
    echo "==> Building the controller..."
    if ! cmake --build "$ROOT/deploy/unitree_g1/build" --parallel; then
        echo "ERROR: controller build failed. See the compiler output above." >&2
        exit 1
    fi

    echo "==> Verifying the controller binary..."
    local binary="$ROOT/deploy/unitree_g1/build/bin/g1_controller"
    local missing
    missing=$(ldd "$binary" | grep 'not found' || true)
    if [[ -n "$missing" ]]; then
        echo "ERROR: missing shared libraries for $binary:" >&2
        echo "$missing" >&2
        echo "Source local/deploy-env.sh and check the TensorRT/CUDA/ONNX Runtime paths." >&2
        if [[ "$IS_JETSON" == true ]]; then
            echo "On Orin, verify that JetPack provides libcudla.so.1 in" >&2
            echo "  /usr/local/cuda/lib64 or /usr/lib/aarch64-linux-gnu/nvidia." >&2
        fi
        exit 1
    fi
    if ! "$binary" --help >/dev/null 2>&1; then
        echo "ERROR: $binary failed to start. Run it without redirection to see the error." >&2
        exit 1
    fi
    if [[ "$WITH_SIM" == true ]]; then
        if ! "$ROOT/.venv-deploy/bin/python" "$ROOT/deploy/unitree_g1/simulate.py" --help >/dev/null; then
            echo "ERROR: $ROOT/deploy/unitree_g1/simulate.py failed to start." >&2
            exit 1
        fi
    fi
}

echo "==> Preparing the deployment environment"
detect_cuda
validate_tensorrt
install_apt_packages
install_cppzmq
find_onnxruntime
setup_jetson_libraries
install_python_environment
install_unitree_dependencies
write_environment
build_controller

echo
echo "Deployment setup complete."
echo "Source the environment before each controller/simulator terminal:"
echo "  source $ROOT/local/deploy-env.sh"
if [[ "$WITH_SIM" == true ]]; then
    echo "For MuJoCo/PICO Python commands also run:"
    echo "  source $ROOT/.venv-deploy/bin/activate"
else
    echo "The Python/MuJoCo environment was not installed."
    echo "To run MuJoCo on this machine, re-run with --with-sim."
fi

