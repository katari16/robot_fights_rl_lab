#!/usr/bin/env bash
set -Eeuo pipefail
trap 'status=$?; echo "ERROR: dependency setup failed at line $LINENO: $BASH_COMMAND (exit $status)" >&2' ERR
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# Downloads are local build inputs, excluded from Git and the training image.
mkdir -p third_party

# Pin these refs in the release environment to reproduce a tested deployment.
# When unset, clone the upstream default branch for convenience and print the
# resulting commit below; the default branch is intentionally not treated as a
# reproducible release input.
unitree_sdk2_ref="${UNITREE_SDK2_REF:-}"
unitree_sdk2_python_ref="${UNITREE_SDK2_PYTHON_REF:-}"
# Set WBC_INSTALL_PYTHON_SDK=0 on C++-only hosts (for example the G1 Orin).
install_python_sdk="${WBC_INSTALL_PYTHON_SDK:-1}"

clone_unitree_repo() {
    local url="$1" destination="$2" ref="$3"
    if ! git clone --depth 1 "$url" "$destination"; then
        rm -rf "$destination"
        echo "ERROR: failed to clone $url" >&2
        echo "Check network access to GitHub (including proxy settings) and retry." >&2
        exit 1
    fi
    if [[ -n "$ref" ]]; then
        # Fetching then checking out FETCH_HEAD supports both tags/branches and
        # immutable commit IDs; `git clone --branch` does not accept a SHA.
        if ! git -C "$destination" fetch --depth 1 origin "$ref"; then
            echo "ERROR: failed to fetch ref '$ref' from $url" >&2
            exit 1
        fi
        if ! git -C "$destination" checkout --detach FETCH_HEAD; then
            echo "ERROR: failed to check out ref '$ref' from $url" >&2
            exit 1
        fi
    fi
}

if [[ ! -d third_party/unitree_sdk2 ]]; then
    clone_unitree_repo \
        https://github.com/unitreerobotics/unitree_sdk2.git \
        third_party/unitree_sdk2 "$unitree_sdk2_ref"
fi
if [[ "$install_python_sdk" == "1" && ! -d third_party/unitree_sdk2_python ]]; then
    clone_unitree_repo \
        https://github.com/unitreerobotics/unitree_sdk2_python.git \
        third_party/unitree_sdk2_python "$unitree_sdk2_python_ref"
fi

printf '%s\n' 'Downloaded deployment dependency commits:'
git -C third_party/unitree_sdk2 rev-parse HEAD
if [[ "$install_python_sdk" == "1" ]]; then
    git -C third_party/unitree_sdk2_python rev-parse HEAD
    printf '%s\n' 'Install the Python SDK in the simulation environment:' \
        'python -m pip install -e deploy/unitree_g1/third_party/unitree_sdk2_python'
fi
