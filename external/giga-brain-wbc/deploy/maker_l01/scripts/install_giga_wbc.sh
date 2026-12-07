#!/usr/bin/env bash
set -euo pipefail

# PICO capture is installed separately through deploy/teleop/pico/install.sh.
l01_python="${GIGA_WBC_PICO_PYTHON:-python3}"
install=false
while (($#)); do
  case "$1" in
    --check) install=false; shift ;;
    --install) install=true; shift ;;
    --python)
      [[ $# -ge 2 ]] || { echo "--python requires a path" >&2; exit 2; }
      l01_python="$2"
      shift 2
      ;;
    -h|--help)
      echo "Usage: $0 [--check|--install] [--python PATH]"
      echo "Check (default) or install the L01 adapter's Python dependencies."
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ "$install" == true ]]; then
  "$l01_python" -m pip install \
    'numpy>=1.26,<2' 'scipy>=1.10' 'pyzmq>=25' 'msgpack>=1.0' 'pin>=2.7'
fi

"$l01_python" - <<'PY'
import importlib
import sys

failed = []
for name in ("numpy", "scipy", "zmq", "msgpack", "pinocchio"):
    try:
        importlib.import_module(name)
    except Exception as exc:
        failed.append(f"{name}: {exc}")
if failed:
    raise SystemExit("L01 adapter dependencies are missing:\n" + "\n".join(failed))
print(f"L01 adapter dependencies ready: {sys.executable}")
PY
