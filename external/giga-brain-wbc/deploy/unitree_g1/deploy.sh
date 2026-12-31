#!/usr/bin/env bash
set -euo pipefail
DEPLOY_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

get_ipv4_interfaces() {
    # Prints one "interface:ipv4" pair per line.
    ip -o -4 addr show 2>/dev/null |
        awk '{ gsub(/:$/, "", $2); split($4, addr, "/"); print $2 ":" addr[1] }'
}

find_interface_by_ip() {
    local requested_ip="$1" iface ip
    while IFS=: read -r iface ip; do
        if [[ "$ip" == "$requested_ip" ]]; then
            printf '%s\n' "$iface"
            return 0
        fi
    done < <(get_ipv4_interfaces)
    return 1
}

find_interface_by_ip_prefix() {
    local prefix="$1" iface ip
    while IFS=: read -r iface ip; do
        if [[ "$ip" == "$prefix"* ]]; then
            printf '%s\n' "$iface"
            return 0
        fi
    done < <(get_ipv4_interfaces)
    return 1
}

is_ipv4_address() {
    [[ "$1" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]
}

usage() {
    cat >&2 <<EOF
Usage: $0 sim|real|INTERFACE|IP POLICY [MOTION_DIRECTORY] [controller options...]

POLICY may be an export prefix such as
  models/release/unitree_g1_model/exported/policy
  logs_rl/.../<run>/exported/model_step_XXXXXX
or a run directory containing exported/, an exported/ directory, a released
stage directory, or either encoder/decoder ONNX file.

MOTION_DIRECTORY defaults to deploy/unitree_g1/reference. It is only used for
keyboard reference replay; planner and streamed ZMQ modes do not use it.

Examples:
  $0 sim models/release/unitree_g1_model/exported/policy
  $0 real models/release/unitree_g1_model/exported/policy --input-type zmq_manager
EOF
}

# Set WBC_ENCODER/WBC_DECODER from one directory. Returns 0 on success,
# 1 when several exports are ambiguous, and 2 when no pair is present.
policy_pair_in_directory() {
    local directory=$1 encoder decoder
    local encoders=() matches=()
    if [[ -f "$directory/policy_encoder.onnx" && -f "$directory/policy_decoder.onnx" ]]; then
        WBC_ENCODER="$directory/policy_encoder.onnx"
        WBC_DECODER="$directory/policy_decoder.onnx"
        return 0
    fi
    shopt -s nullglob
    encoders=("$directory"/*_encoder.onnx)
    shopt -u nullglob
    for encoder in "${encoders[@]}"; do
        decoder="${encoder%_encoder.onnx}_decoder.onnx"
        if [[ -f "$decoder" ]]; then
            matches+=("$encoder")
        fi
    done
    if [[ ${#matches[@]} -eq 1 ]]; then
        WBC_ENCODER="${matches[0]}"
        WBC_DECODER="${matches[0]%_encoder.onnx}_decoder.onnx"
        return 0
    fi
    if [[ ${#matches[@]} -gt 1 ]]; then
        echo "Multiple exported policies found in $directory:" >&2
        printf '  %s\n' "${matches[@]##*/}" >&2
        echo "Pass one export prefix explicitly, for example ${matches[0]%_encoder.onnx}." >&2
        return 1
    fi
    return 2
}

has_option() {
    local option=$1 argument
    shift
    for argument in "$@"; do
        if [[ "$argument" == "$option" ]]; then
            return 0
        fi
    done
    return 1
}

if [[ $# -lt 2 ]]; then
    usage
    exit 2
fi
WBC_INTERFACE=$1
WBC_POLICY=$(realpath -m "$2")
shift 2
WBC_MOTIONS=$(realpath -m "$DEPLOY_DIR/reference")
if [[ $# -gt 0 && "$1" != -* ]]; then
    WBC_MOTIONS=$(realpath -m "$1")
    shift
fi
WBC_ARGS=()
case "$WBC_INTERFACE" in
    sim)
        WBC_INTERFACE=lo
        WBC_ARGS+=(--disable-crc-check)
        ;;
    real)
        if ! WBC_INTERFACE="$(find_interface_by_ip_prefix "192.168.123.")"; then
            WBC_INTERFACE="$(get_ipv4_interfaces | awk -F: '$2 != "127.0.0.1" { print $1; exit }')"
            if [[ -z "$WBC_INTERFACE" ]]; then
                echo "ERROR: could not auto-detect a network interface for the G1." >&2
                echo "Pass one explicitly, for example: $0 eth0 ..." >&2
                exit 1
            fi
            echo "WARNING: no 192.168.123.x interface found; using $WBC_INTERFACE." >&2
        fi
        ;;
    *)
        if is_ipv4_address "$WBC_INTERFACE"; then
            requested_ip="$WBC_INTERFACE"
            if ! WBC_INTERFACE="$(find_interface_by_ip "$requested_ip")"; then
                echo "ERROR: no network interface has IP $requested_ip." >&2
                exit 1
            fi
        elif ! ip link show "$WBC_INTERFACE" >/dev/null 2>&1; then
            echo "ERROR: network interface '$WBC_INTERFACE' does not exist." >&2
            echo "Use 'sim', 'real', an interface name, or a local IPv4 address." >&2
            exit 1
        fi
        ;;
esac
echo "Using DDS interface: $WBC_INTERFACE"

# The planner is optional and is downloaded by
# giga_brain_wbc/scripts/download_release.py. Automatically use the standard
# location when present; an explicit --planner-file still wins.
DEFAULT_PLANNER="$DEPLOY_DIR/models/planner.onnx"
if ! has_option --planner-file "$@" && [[ -f "$DEFAULT_PLANNER" ]]; then
    WBC_ARGS+=(--planner-file "$DEFAULT_PLANNER")
    echo "Using downloaded planner: $DEFAULT_PLANNER"
fi

# Resolve the unified export layout first (a stage/run directory with an
# exported/ folder, or an exported/ prefix such as .../exported/policy or
# .../exported/model_step_XXXXXX), then fall back to ONNX files directly in
# the directory.
WBC_ENCODER=""
WBC_DECODER=""
if [[ -d "$WBC_POLICY" ]]; then
    WBC_POLICY_STATUS=2
    if [[ -d "$WBC_POLICY/exported" ]]; then
        policy_pair_in_directory "$WBC_POLICY/exported" \
            && WBC_POLICY_STATUS=0 || WBC_POLICY_STATUS=$?
    fi
    if [[ $WBC_POLICY_STATUS -eq 2 ]]; then
        policy_pair_in_directory "$WBC_POLICY" \
            && WBC_POLICY_STATUS=0 || WBC_POLICY_STATUS=$?
    fi
    if [[ $WBC_POLICY_STATUS -eq 1 ]]; then
        exit 1
    fi
    if [[ $WBC_POLICY_STATUS -ne 0 ]]; then
        echo "No policy ONNX pair found in $WBC_POLICY/exported or $WBC_POLICY." >&2
        echo "Expected policy_encoder.onnx/policy_decoder.onnx or <prefix>_encoder.onnx/<prefix>_decoder.onnx." >&2
        exit 1
    fi
else
    WBC_POLICY_PREFIX=$WBC_POLICY
    case "$WBC_POLICY_PREFIX" in
        *_encoder.onnx) WBC_POLICY_PREFIX=${WBC_POLICY_PREFIX%_encoder.onnx} ;;
        *_decoder.onnx) WBC_POLICY_PREFIX=${WBC_POLICY_PREFIX%_decoder.onnx} ;;
    esac
    WBC_ENCODER="${WBC_POLICY_PREFIX}_encoder.onnx"
    WBC_DECODER="${WBC_POLICY_PREFIX}_decoder.onnx"
fi
for WBC_FILE in "$WBC_ENCODER" "$WBC_DECODER"; do
    [[ -f "$WBC_FILE" ]] || { echo "Missing model: $WBC_FILE" >&2; exit 1; }
done
[[ -d "$WBC_MOTIONS" ]] || { echo "Missing motion directory: $WBC_MOTIONS" >&2; exit 1; }
echo "Using policy decoder: $WBC_DECODER"
echo "Using policy encoder: $WBC_ENCODER"
echo "Using reference motions: $WBC_MOTIONS"
[[ -x "$DEPLOY_DIR/build/bin/g1_controller" ]] || {
    echo "Build the controller first; see docs/sim2sim.md" >&2; exit 1;
}
if ! has_option --input-type "$@"; then
    WBC_ARGS+=(--input-type keyboard)
fi
if ! has_option --output-type "$@"; then
    WBC_ARGS+=(--output-type zmq)
fi
exec "$DEPLOY_DIR/build/bin/g1_controller" \
    "$WBC_INTERFACE" "$WBC_DECODER" "$WBC_MOTIONS" \
    --encoder-file "$WBC_ENCODER" \
    --obs-config "$DEPLOY_DIR/config/observations.yaml" \
    "${WBC_ARGS[@]}" "$@"
