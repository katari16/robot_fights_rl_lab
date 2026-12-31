"""Capture PICO frames and run the selected robot retargeting adapter.

The raw PICO publisher remains available in :mod:`teleop` for custom users.
This entry point is the convenient path for the supported robot adapters: it
keeps capture, retargeting, and the robot command publisher in one process.
"""

import argparse
import sys
import time
import uuid
from dataclasses import replace
from pathlib import Path

import zmq

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from deploy.teleop.pico import sdk
from deploy.teleop.pico.teleop import capture_frame


def _build_g1_adapter(args, publisher):
    from deploy.unitree_g1.runtime.teleop.manager import G1TeleopManager
    from deploy.unitree_g1.runtime.teleop.retargeting import G1Retargeter
    from deploy.unitree_g1.runtime.teleop.streamers import PlannerStreamer, PoseStreamer

    retargeter = G1Retargeter(human_height=args.human_height)
    pose = PoseStreamer(
        publisher,
        retargeter,
        num_frames=args.num_frames,
        record_dir=args.record_dir,
    )
    return G1TeleopManager(
        publisher,
        pose,
        PlannerStreamer(publisher),
    )


def _build_adapter(args, publisher):
    if args.robot == "g1":
        return _build_g1_adapter(args, publisher)
    if args.robot == "l01":
        raise NotImplementedError(
            "The Maker L01 PICO retargeting adapter is reserved for a future release."
        )
    raise ValueError(f"Unsupported robot adapter: {args.robot}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--robot",
        choices=("g1", "l01"),
        default="g1",
        help="Robot-specific retargeting adapter (default: g1; l01 is a placeholder).",
    )
    parser.add_argument("--port", type=int, default=5556, help="Robot adapter PUB port")
    parser.add_argument("--bind-host", default="*", help="Address on which to publish adapter data")
    parser.add_argument("--human-height", "--human_height", type=float, default=None)
    parser.add_argument("--num-frames", type=int, default=10)
    parser.add_argument("--record-dir", "--record_dir", default="", help="Record outgoing pose batches as NPZ")
    args = parser.parse_args()

    if args.robot == "l01":
        parser.error("The Maker L01 PICO retargeting adapter is reserved for a future release.")

    sdk.initialize()
    context = zmq.Context()
    publisher = context.socket(zmq.PUB)
    publisher.setsockopt(zmq.LINGER, 0)
    try:
        publisher.bind(f"tcp://{args.bind_host}:{args.port}")
        manager = _build_adapter(args, publisher)
        print(f"[PICO] {args.robot} adapter publishing on port {args.port}")
        last_stamp = None
        stream_id = uuid.uuid4().hex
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
            if frame is None or frame.timestamp_ns == last_stamp:
                time.sleep(0.001)
                continue
            if last_stamp is not None and frame.timestamp_ns < last_stamp:
                stream_id = uuid.uuid4().hex
                frame = replace(frame, stream_id=stream_id)
            last_stamp = frame.timestamp_ns
            if not manager.process(frame, time.monotonic()):
                break
            time.sleep(0.001)
    except KeyboardInterrupt:
        pass
    finally:
        publisher.close()
        context.term()
        if sdk.xrt is not None:
            sdk.xrt.close()


if __name__ == "__main__":
    main()
