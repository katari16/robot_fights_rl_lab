"""XRoboToolkit service lifecycle and device access; no robot dependencies."""

import socket
import subprocess
import time

try:
    import xrobotoolkit_sdk as xrt
except ImportError:
    xrt = None

_ROBOTICS_SERVICE_SCRIPT = "/opt/apps/roboticsservice/runService.sh"
_ROBOTICS_SERVICE_DATA_PORT = 63901
_ROBOTICS_SERVICE_GRPC_PORT = 60061

def _is_local_tcp_port_open(port: int, timeout_s: float = 0.2) -> bool:
    """Return whether a local RoboticsService TCP endpoint is accepting clients."""
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout_s):
            return True
    except OSError:
        return False

def initialize() -> None:
    """Start one RoboticsService instance, initialize XRT, and await body data.

    ``runService.sh`` backgrounds the actual service.  Calling ``xrt.init()``
    immediately used to race service startup, and every script invocation also
    launched a duplicate instance.  A duplicate started under another user
    (especially via sudo) can own the PICO and gRPC ports while providing no
    frames to this SDK client.
    """
    if xrt is None:
        raise ImportError("XRoboToolkit SDK not available. Install xrobotoolkit_sdk first.")

    data_ready = _is_local_tcp_port_open(_ROBOTICS_SERVICE_DATA_PORT)
    grpc_ready = _is_local_tcp_port_open(_ROBOTICS_SERVICE_GRPC_PORT)
    service_was_running = data_ready and grpc_ready

    if data_ready != grpc_ready:
        raise RuntimeError(
            "RoboticsService is only partially running: expected both ports "
            f"{_ROBOTICS_SERVICE_DATA_PORT} (PICO data) and "
            f"{_ROBOTICS_SERVICE_GRPC_PORT} (Python SDK). Stop the stale "
            "RoboticsServiceProcess and retry."
        )

    if service_was_running:
        print("[PICO] Reusing the existing RoboticsServiceProcess; " "not starting a duplicate.")
    else:
        print(f"[PICO] Starting RoboticsService with {_ROBOTICS_SERVICE_SCRIPT}")
        subprocess.Popen(["bash", _ROBOTICS_SERVICE_SCRIPT])
        startup_deadline = time.monotonic() + 10.0
        while time.monotonic() < startup_deadline:
            data_ready = _is_local_tcp_port_open(_ROBOTICS_SERVICE_DATA_PORT)
            grpc_ready = _is_local_tcp_port_open(_ROBOTICS_SERVICE_GRPC_PORT)
            if data_ready and grpc_ready:
                break
            time.sleep(0.1)
        else:
            raise RuntimeError(
                "RoboticsService did not open ports "
                f"{_ROBOTICS_SERVICE_DATA_PORT}/{_ROBOTICS_SERVICE_GRPC_PORT} "
                "within 10 seconds. Check "
                "~/.local/share/PICOBusinessSuitData/log/ for the bind error."
            )

    # The SDK does not reliably reconnect when init happens before the gRPC
    # endpoint exists, so initialize only after both service ports are ready.
    xrt.init()
    print("Waiting for PICO body tracking data...")
    wait_started = time.monotonic()
    next_diagnostic = wait_started + 10.0
    try:
        while not xrt.is_body_data_available():
            now = time.monotonic()
            if now >= next_diagnostic:
                elapsed = int(now - wait_started)
                print(
                    f"[PICO] No body frame after {elapsed}s. In XRoboToolkit on "
                    "the headset, verify Status=WORKING, Data/Control=Send, and "
                    "Pico Motion Tracker=Full body."
                )
                if service_was_running:
                    print(
                        "[PICO] An existing PC service owns the ports. If it was "
                        "started with sudo or from another login, stop that "
                        "RoboticsServiceProcess, then restart this command as "
                        "your current user."
                    )
                next_diagnostic = now + 10.0
            time.sleep(0.1)
    except BaseException:
        xrt.close()
        raise

    print("PICO body tracking data available.")
