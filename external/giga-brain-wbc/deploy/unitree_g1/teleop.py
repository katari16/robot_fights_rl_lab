"""Receive PICO frames, retarget to G1, and publish controller commands."""

import argparse
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import zmq

from deploy.teleop.pico.protocol import PicoSubscriber
from deploy.unitree_g1.runtime.teleop.manager import G1TeleopManager
from deploy.unitree_g1.runtime.teleop.retargeting import G1Retargeter
from deploy.unitree_g1.runtime.teleop.streamers import PlannerStreamer, PoseStreamer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pico-host", default="localhost")
    parser.add_argument("--pico-port", type=int, default=5555)
    parser.add_argument("--port", type=int, default=5556, help="G1 controller PUB port")
    parser.add_argument("--bind-host", default="*")
    parser.add_argument("--human-height", "--human_height", type=float, default=None)
    parser.add_argument("--num-frames", type=int, default=10)
    parser.add_argument("--record-dir", "--record_dir", default="", help="Record outgoing pose batches as NPZ")
    args = parser.parse_args()

    retargeter = G1Retargeter(human_height=args.human_height)
    context = zmq.Context()
    publisher = context.socket(zmq.PUB)
    publisher.setsockopt(zmq.LINGER, 0)
    receiver = PicoSubscriber(f"tcp://{args.pico_host}:{args.pico_port}", context=context)
    try:
        publisher.bind(f"tcp://{args.bind_host}:{args.port}")
        pose = PoseStreamer(publisher, retargeter, num_frames=args.num_frames, record_dir=args.record_dir)
        manager = G1TeleopManager(publisher, pose, PlannerStreamer(publisher))
        print(f"[G1 teleop] PICO {args.pico_host}:{args.pico_port} -> G1 port {args.port}")
        print("A+B+X+Y: start/stop; A+X: pose/planner")
        print("Triggers: Dex3 open/close; right-stick click/double click: elastic band/reset")
        last_warning = float("-inf")
        while True:
            try:
                frame = receiver.receive(timeout_ms=100)
            except ValueError as exc:
                if time.monotonic() - last_warning >= 2.0:
                    print(f"[G1 teleop] Dropped invalid PICO frame: {exc}")
                    last_warning = time.monotonic()
                continue
            if frame is None:
                continue  # Never replay stale poses or controller buttons.
            if not manager.process(frame, time.monotonic()):
                break
    except KeyboardInterrupt:
        pass
    finally:
        receiver.close()
        publisher.close()
        context.term()


if __name__ == "__main__":
    main()
