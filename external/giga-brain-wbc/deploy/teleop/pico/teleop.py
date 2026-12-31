"""Publish raw PICO body and controller frames for any robot adapter."""

import argparse
from dataclasses import replace
from pathlib import Path
import sys
import time
import uuid

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import zmq

from deploy.teleop.pico import sdk
from deploy.teleop.pico.protocol import BUTTON_NAMES, PicoFrame, pack_frame


def capture_frame(stream_id: str) -> PicoFrame | None:
    """Read one consistent SDK update. No robot logic runs in the publisher."""
    xrt = sdk.xrt
    if not xrt.is_body_data_available():
        return None
    stamp = int(xrt.get_time_stamp_ns())
    body = np.asarray(xrt.get_body_joints_pose(), dtype=np.float32)
    buttons = frozenset(name for name, method in zip(BUTTON_NAMES, (
        "get_A_button", "get_B_button", "get_X_button", "get_Y_button",
        "get_left_menu_button", "get_left_axis_click", "get_right_axis_click",
    )) if bool(getattr(xrt, method, lambda: False)()))
    left_axis = xrt.get_left_axis()
    right_axis = xrt.get_right_axis()
    frame = PicoFrame(
        stream_id=stream_id, timestamp_ns=stamp, body_poses=body,
        axes=tuple(left_axis[:2]) + tuple(right_axis[:2]),
        triggers=(xrt.get_left_trigger(), xrt.get_right_trigger()),
        grips=(xrt.get_left_grip(), xrt.get_right_grip()), buttons=buttons,
    )
    if int(xrt.get_time_stamp_ns()) != stamp:
        return None
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=5555, help="Raw PICO PUB port (default: 5555)")
    parser.add_argument("--bind-host", default="*", help="Network address to bind")
    args = parser.parse_args()
    sdk.initialize()
    context = zmq.Context()
    publisher = context.socket(zmq.PUB)
    publisher.setsockopt(zmq.LINGER, 0)
    publisher.setsockopt(zmq.SNDHWM, 2)
    try:
        publisher.bind(f"tcp://{args.bind_host}:{args.port}")
        print(f"[PICO] Publishing raw frames on port {args.port}")
        stream_id = uuid.uuid4().hex
        last_stamp = None
        last_warning = float("-inf")
        while True:
            try:
                frame = capture_frame(stream_id)
            except ValueError as exc:
                if time.monotonic() - last_warning >= 2.0:
                    print(f"[PICO] Dropped invalid SDK frame: {exc}")
                    last_warning = time.monotonic()
                time.sleep(0.001)
                continue
            if frame is not None and frame.timestamp_ns != last_stamp:
                if last_stamp is not None and frame.timestamp_ns < last_stamp:
                    # The device/service restarted without restarting this process.
                    stream_id = uuid.uuid4().hex
                    frame = replace(frame, stream_id=stream_id)
                publisher.send(pack_frame(frame))
                last_stamp = frame.timestamp_ns
            time.sleep(0.001)
    except KeyboardInterrupt:
        pass
    finally:
        publisher.close()
        context.term()
        sdk.xrt.close()


if __name__ == "__main__":
    main()
