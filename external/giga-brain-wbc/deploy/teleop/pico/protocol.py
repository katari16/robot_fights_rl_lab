"""Robot-independent PICO frame protocol (single-part ZMQ messages).

Body poses follow XRoboToolkit's 24-joint SMPL order in Unity coordinates:
each row is [x, y, z, qx, qy, qz, qw], positions in metres. No retargeting,
robot joint positions, mode commands, or robot assets belong in this protocol.
"""

from dataclasses import dataclass, field
import math
import time

import msgpack
import numpy as np
import zmq

TOPIC = b"pico_frame "
VERSION = 1
BUTTON_NAMES = ("A", "B", "X", "Y", "left_menu", "left_stick", "right_stick")
BODY_JOINT_NAMES = (
    "Pelvis", "Left_Hip", "Right_Hip", "Spine1", "Left_Knee", "Right_Knee",
    "Spine2", "Left_Ankle", "Right_Ankle", "Spine3", "Left_Foot", "Right_Foot",
    "Neck", "Left_Collar", "Right_Collar", "Head", "Left_Shoulder",
    "Right_Shoulder", "Left_Elbow", "Right_Elbow", "Left_Wrist", "Right_Wrist",
    "Left_Hand", "Right_Hand",
)


@dataclass(frozen=True)
class PicoFrame:
    stream_id: str
    timestamp_ns: int
    body_poses: np.ndarray
    axes: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0)  # left x/y, right x/y
    triggers: tuple[float, ...] = (0.0, 0.0)  # left, right
    grips: tuple[float, ...] = (0.0, 0.0)  # raw device input for other robot adapters
    buttons: frozenset[str] = frozenset()
    received_monotonic: float = field(default=0.0, compare=False)

    def __post_init__(self):
        if not isinstance(self.stream_id, str) or not 1 <= len(self.stream_id) <= 64:
            raise ValueError("Invalid PICO stream_id")
        if type(self.timestamp_ns) is not int or self.timestamp_ns < 0:
            raise ValueError("Invalid PICO device timestamp")
        poses = np.asarray(self.body_poses, dtype=np.float32)
        if poses.shape != (24, 7) or not np.isfinite(poses).all():
            raise ValueError("PICO body_poses must be finite [24, 7]")
        if np.any(np.linalg.norm(poses[:, 3:], axis=1) < 1e-6):
            raise ValueError("PICO body quaternions must be nonzero")
        object.__setattr__(self, "body_poses", poses)
        for name, size, lower in (("axes", 4, -1.0), ("triggers", 2, 0.0), ("grips", 2, 0.0)):
            values = tuple(float(x) for x in getattr(self, name))
            if len(values) != size or any(not math.isfinite(x) or x < lower or x > 1.0 for x in values):
                raise ValueError(f"Invalid PICO {name}")
            object.__setattr__(self, name, values)
        if not set(self.buttons).issubset(BUTTON_NAMES):
            raise ValueError("Unknown PICO button")
        object.__setattr__(self, "buttons", frozenset(self.buttons))

    def pressed(self, name: str) -> bool:
        return name in self.buttons


def pack_frame(frame: PicoFrame) -> bytes:
    return TOPIC + msgpack.packb({
        "v": VERSION,
        "stream_id": frame.stream_id,
        "timestamp_ns": frame.timestamp_ns,
        "body_poses": np.asarray(frame.body_poses, dtype="<f4").tobytes(),
        "axes": frame.axes,
        "triggers": frame.triggers,
        "grips": frame.grips,
        "buttons": sum(1 << i for i, name in enumerate(BUTTON_NAMES) if frame.pressed(name)),
    }, use_bin_type=True)


def unpack_frame(message: bytes, *, received_monotonic: float | None = None) -> PicoFrame:
    if not message.startswith(TOPIC) or len(message) > 65536:
        raise ValueError("Invalid PICO message")
    try:
        data = msgpack.unpackb(message[len(TOPIC):], raw=False)
        if data["v"] != VERSION:
            raise ValueError("Unsupported PICO protocol version")
        mask = data["buttons"]
        if type(mask) is not int or not 0 <= mask < (1 << len(BUTTON_NAMES)):
            raise ValueError("Invalid PICO button mask")
        poses = np.frombuffer(data["body_poses"], dtype="<f4").reshape(24, 7).copy()
        return PicoFrame(
            stream_id=data["stream_id"], timestamp_ns=data["timestamp_ns"],
            body_poses=poses, axes=data["axes"], triggers=data["triggers"], grips=data["grips"],
            buttons=frozenset(name for i, name in enumerate(BUTTON_NAMES) if mask & (1 << i)),
            received_monotonic=time.monotonic() if received_monotonic is None else received_monotonic,
        )
    except (KeyError, TypeError, ValueError, msgpack.UnpackException) as exc:
        raise ValueError(f"Invalid PICO frame: {exc}") from exc


class PicoSubscriber:
    """Latest-frame receiver reusable by any robot; its socket stays in one thread."""

    def __init__(self, endpoint: str, *, context: zmq.Context | None = None):
        self._owns_context = context is None
        self.context = context if context is not None else zmq.Context()
        self.socket = self.context.socket(zmq.SUB)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.CONFLATE, 1)
        self.socket.setsockopt(zmq.MAXMSGSIZE, 65536)
        self.socket.setsockopt(zmq.SUBSCRIBE, TOPIC)
        self.socket.connect(endpoint)
        self._last_key = None

    def receive(self, timeout_ms: int = 100) -> PicoFrame | None:
        if not self.socket.poll(timeout_ms):
            return None
        frame = unpack_frame(self.socket.recv())
        key = (frame.stream_id, frame.timestamp_ns)
        if self._last_key is not None and key[0] == self._last_key[0] and key[1] <= self._last_key[1]:
            return None
        self._last_key = key
        return frame

    def close(self):
        self.socket.close()
        if self._owns_context:
            self.context.term()
