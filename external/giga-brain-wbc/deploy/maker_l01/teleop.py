"""Receive shared PICO frames and publish L01 pose/planner references."""

import argparse
import signal
import sys
import threading
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pico-host", default="localhost")
    parser.add_argument("--pico-port", type=int, default=5555)
    parser.add_argument("--port", type=int, default=5556, help="L01 pose/planner PUB port")
    parser.add_argument("--bind-host", default="*")
    parser.add_argument("--num-frames", "--num_frames_to_send", type=int, default=11)
    parser.add_argument("--target-fps", "--target_fps", type=int, default=50)
    parser.add_argument("--record-dir", "--record_dir", default="")
    parser.add_argument("--feedback-host", "--zmq_feedback_host", default="localhost")
    parser.add_argument("--feedback-port", "--zmq_feedback_port", type=int, default=5557)
    return parser


def main():
    parser = _parser()
    args = parser.parse_args()
    if args.target_fps != 50 or args.num_frames != 11:
        parser.error("L01 requires 11 body frames at 50 Hz")
    import zmq

    from deploy.maker_l01.runtime.teleop.input import PicoFrameInput
    from deploy.maker_l01.runtime.teleop.manager import MANAGER_POLL_PERIOD_SECONDS, L01TeleopManager
    from deploy.maker_l01.runtime.teleop.streamers import PlannerStreamer, PoseStreamer, ThreePointPose
    from deploy.teleop.pico.protocol import PicoSubscriber

    stop = threading.Event()
    previous_handlers = {}
    for signum in (signal.SIGINT, signal.SIGTERM):
        previous_handlers[signum] = signal.signal(signum, lambda *_: stop.set())

    context = zmq.Context()
    publisher = context.socket(zmq.PUB)
    publisher.setsockopt(zmq.LINGER, 0)
    receiver = planner = None
    try:
        publisher.bind(f"tcp://{args.bind_host}:{args.port}")
        reader = PicoFrameInput()
        receiver = PicoSubscriber(f"tcp://{args.pico_host}:{args.pico_port}", context=context)

        three_point = ThreePointPose(log_prefix="L01 Pose")
        pose = PoseStreamer(
            publisher, reader, three_point, args.num_frames, args.target_fps, args.record_dir, log_prefix="L01 Pose"
        )
        planner = PlannerStreamer(publisher, reader, three_point, zmq_feedback_host=args.feedback_host, zmq_feedback_port=args.feedback_port)
        manager = L01TeleopManager(publisher, reader, three_point, pose, planner)
        print(f"[L01 PICO] PICO {args.pico_host}:{args.pico_port} -> L01 port {args.port}", flush=True)
        print("A+B+X+Y: calibrate/start/stop; A+X: pose/planner", flush=True)
        last_warning = float("-inf")
        while not stop.is_set():
            started = time.monotonic()
            try:
                frame = receiver.receive(timeout_ms=100)
            except ValueError as exc:
                if time.monotonic() - last_warning > 2.0:
                    print(f"[L01 PICO] Dropped invalid PICO frame: {exc}", flush=True)
                    last_warning = time.monotonic()
                continue
            if frame is None:
                continue  # Do not replay network controller events or renew sample freshness.
            if reader.accept(frame):
                pose.on_mode_exit()
            manager.tick()
            stop.wait(max(0, MANAGER_POLL_PERIOD_SECONDS - (time.monotonic() - started)))
    except KeyboardInterrupt:
        stop.set()
    finally:
        resources = [
            ("planner", planner.close if planner else None),
            ("receiver", receiver.close if receiver else None),
            ("publisher", lambda: publisher.close(linger=0)),
            ("context", context.term),
        ]
        for name, close in resources:
            if close is not None:
                try:
                    close()
                except Exception as exc:
                    print(f"[L01 PICO] Failed to close {name}: {exc}", flush=True)
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)


if __name__ == "__main__":
    main()
