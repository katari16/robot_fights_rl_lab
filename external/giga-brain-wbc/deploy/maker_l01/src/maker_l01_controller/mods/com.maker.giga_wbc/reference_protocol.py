"""Wire contract for the maker_l01 reference stream."""

import json
from typing import Any

import numpy as np

SMPL_REF_HOST = "127.0.0.1"
SMPL_REF_PORT = 5557
SMPL_REF_TOPIC = "smpl_ref"

HEADER_SIZE = 1280

_DTYPES = {
    "f32": np.dtype("<f4"),
    "f64": np.dtype("<f8"),
    "i32": np.dtype("<i4"),
    "i64": np.dtype("<i8"),
    "u8": np.dtype("u1"),
    "bool": np.dtype("?"),
}


def decode_message(
    message: bytes,
    topic: str,
) -> dict[str, np.ndarray] | None:
    """Decode ``topic + fixed JSON header + packed arrays`` from ChingMu."""
    prefix = topic.encode("utf-8")
    if not message.startswith(prefix):
        return None
    payload = message[len(prefix) :]
    if len(payload) < HEADER_SIZE:
        return None
    raw_header = payload[:HEADER_SIZE].split(b"\x00", 1)[0]
    if not raw_header:
        return None
    header: dict[str, Any] = json.loads(raw_header.decode("utf-8"))
    packed = memoryview(payload[HEADER_SIZE:])
    result: dict[str, np.ndarray] = {}
    offset = 0
    for field in header.get("fields", []):
        name = str(field["name"])
        dtype = _DTYPES.get(field["dtype"])
        if dtype is None:
            raise ValueError(f"unsupported dtype for {name}: {field['dtype']}")
        shape = tuple(int(item) for item in field.get("shape", []))
        count = int(np.prod(shape)) if shape else 1
        nbytes = dtype.itemsize * count
        if offset + nbytes > len(packed):
            raise ValueError(f"field {name} exceeds payload bounds")
        result[name] = np.frombuffer(
            packed[offset : offset + nbytes], dtype=dtype, count=count
        ).reshape(shape).copy()
        offset += nbytes
    return result


def dense_window(array: np.ndarray, width: int, name: str) -> np.ndarray:
    value = np.asarray(array, dtype=np.float32)
    if value.ndim == 1:
        value = value.reshape(1, width)
    elif value.ndim > 2:
        value = value.reshape(value.shape[0], -1)
    if value.ndim != 2 or value.shape[1] != width or value.shape[0] < 10:
        raise ValueError(f"{name} has shape {value.shape}; expected (N,{width}), N>=10")
    if not np.isfinite(value).all():
        raise ValueError(f"{name} contains non-finite values")
    return np.ascontiguousarray(value, dtype=np.float32)


__all__ = [
    "decode_message",
    "dense_window",
]
