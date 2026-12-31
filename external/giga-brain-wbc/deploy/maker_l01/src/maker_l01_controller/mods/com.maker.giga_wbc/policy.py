"""maker_l01 GIGA_WBC policy with separate encoder and causal decoder ONNX models."""

from __future__ import annotations

import json
import hashlib
import math
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Mapping

import numpy as np
import zmq

from maker_l01_controller.framework.inference import (
    InferenceFrame,
    InferenceRuntime,
    JointPolicy,
    ModelSpec,
    PolicyJointContract,
    PolicyOutput,
    default_runtime,
)
from maker_l01_controller.framework.joints import JointParameterSet
from maker_l01_controller.framework.mod_api import LoggerLike
from maker_l01_controller.policies.joints import POLICY_JOINTS as MAKER_L01_POLICY_JOINTS

from .gmr_adapter import (
    GmrMakerL01Retargeter,
    GmrWindowPending,
    PicoReferenceWindow,
    SmplReferenceWindow,
    validate_pico_window,
)
from .gmr_process import GmrProcessRetargeter
from .head_control import HeadReference
from .reference_protocol import SMPL_REF_HOST, SMPL_REF_PORT, SMPL_REF_TOPIC, decode_message, dense_window


NUM_JOINTS = 29
REFERENCE_FRAMES = 10
ENCODER_INPUT_DIM = 444
DECODER_INPUT_DIM = 160
TOKEN_DIM = 64
ACTION_CLIP = 20.0
INITIAL_MASK_TYPE = 2
ROPE_RESET_MARGIN = 1024
REFERENCE_DT_S = 0.02

ENCODER_INPUT_NAMES = ("obs_dict",)
ENCODER_OUTPUT_NAMES = ("encoded_tokens",)
DECODER_INPUT_NAMES = (
    "obs_dict",
    "past_key_values",
    "cache_valid",
    "abs_position",
)
DECODER_OUTPUT_NAMES = (
    "action",
    "pi_logits",
    "mu",
    "log_sigma",
    "present_key_values",
    "present_cache_valid",
    "present_abs_position",
)

NETWORK_JOINT_NAMES = (
    "l_hip_y_joint",
    "r_hip_y_joint",
    "waist_z_joint",
    "l_hip_x_joint",
    "r_hip_x_joint",
    "waist_x_joint",
    "l_hip_z_joint",
    "r_hip_z_joint",
    "waist_y_joint",
    "l_knee_y_joint",
    "r_knee_y_joint",
    "l_shoulder_y_joint",
    "r_shoulder_y_joint",
    "l_ankle_y_joint",
    "r_ankle_y_joint",
    "l_shoulder_x_joint",
    "r_shoulder_x_joint",
    "l_ankle_x_joint",
    "r_ankle_x_joint",
    "l_shoulder_z_joint",
    "r_shoulder_z_joint",
    "l_elbow_y_joint",
    "r_elbow_y_joint",
    "l_wrist_x_joint",
    "r_wrist_x_joint",
    "l_wrist_y_joint",
    "r_wrist_y_joint",
    "l_wrist_z_joint",
    "r_wrist_z_joint",
)
NETWORK_TO_NATIVE = np.asarray(
    [MAKER_L01_POLICY_JOINTS.index(name) for name in NETWORK_JOINT_NAMES],
    dtype=np.int64,
)

# Exact maker_l01 deployment contract from the training export.
POLICY_PARAMETERS = JointParameterSet.from_rows(
    MAKER_L01_POLICY_JOINTS,
    (
        ("waist_y_joint", 0.0, 108.448, 6.904, 0.230525229),
        ("waist_x_joint", 0.0, 162.672, 10.356, 0.153683486),
        ("waist_z_joint", 0.0, 176.421, 11.231, 0.141706486),
        ("l_hip_y_joint", -0.3, 176.421, 11.231, 0.141706486),
        ("l_hip_x_joint", 0.0, 176.421, 11.231, 0.141706486),
        ("l_hip_z_joint", 0.0, 54.224, 3.452, 0.230525229),
        ("l_knee_y_joint", 0.6, 176.421, 11.231, 0.212559729),
        ("l_ankle_y_joint", -0.3, 33.493, 2.132, 0.373212313),
        ("l_ankle_x_joint", 0.0, 21.771, 1.386, 0.229663314),
        ("r_hip_y_joint", -0.3, 176.421, 11.231, 0.141706486),
        ("r_hip_x_joint", 0.0, 176.421, 11.231, 0.141706486),
        ("r_hip_z_joint", 0.0, 54.224, 3.452, 0.230525229),
        ("r_knee_y_joint", 0.6, 176.421, 11.231, 0.212559729),
        ("r_ankle_y_joint", -0.3, 33.493, 2.132, 0.373212313),
        ("r_ankle_x_joint", 0.0, 21.771, 1.386, 0.229663314),
        ("l_shoulder_y_joint", 0.2, 54.224, 3.452, 0.230525229),
        ("l_shoulder_x_joint", 0.2, 54.224, 3.452, 0.230525229),
        ("l_shoulder_z_joint", 0.0, 16.747, 1.066, 0.37320117),
        ("l_elbow_y_joint", 0.6, 54.224, 3.452, 0.230525229),
        ("l_wrist_x_joint", 0.0, 16.747, 1.066, 0.37320117),
        ("l_wrist_y_joint", 0.0, 16.747, 1.066, 0.37320117),
        ("l_wrist_z_joint", 0.0, 16.747, 1.066, 0.37320117),
        ("r_shoulder_y_joint", 0.2, 54.224, 3.452, 0.230525229),
        ("r_shoulder_x_joint", -0.2, 54.224, 3.452, 0.230525229),
        ("r_shoulder_z_joint", 0.0, 16.747, 1.066, 0.37320117),
        ("r_elbow_y_joint", 0.6, 54.224, 3.452, 0.230525229),
        ("r_wrist_x_joint", 0.0, 16.747, 1.066, 0.37320117),
        ("r_wrist_y_joint", 0.0, 16.747, 1.066, 0.37320117),
        ("r_wrist_z_joint", 0.0, 16.747, 1.066, 0.37320117),
    ),
)


@dataclass(frozen=True)
class PolicyReference:
    """Ten 50 Hz reference frames in native maker_l01 joint order and WXYZ rotation."""

    joint_pos: np.ndarray
    root_quat: np.ndarray
    frame_indices: np.ndarray | None = None
    source_id: str = "fixed"
    root_pos: np.ndarray | None = None
    root_pos_base: np.ndarray | None = None
    root_quat_base: np.ndarray | None = None
    gravity_quat: np.ndarray | None = None

    @classmethod
    def standing(cls) -> "PolicyReference":
        joint_pos = np.repeat(POLICY_PARAMETERS.default_position[None, :], REFERENCE_FRAMES, axis=0)
        root_quat = np.zeros((REFERENCE_FRAMES, 4), dtype=np.float32)
        root_quat[:, 0] = 1.0
        return cls(joint_pos, root_quat)


def native_to_network(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values)
    if values.shape[-1] != NUM_JOINTS:
        raise ValueError(f"maker_l01 joint array has shape {values.shape}; expected (...,29)")
    return values[..., NETWORK_TO_NATIVE]


def network_to_native(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values)
    if values.shape[-1] != NUM_JOINTS:
        raise ValueError(f"network joint array has shape {values.shape}; expected (...,29)")
    result = np.empty_like(values)
    result[..., NETWORK_TO_NATIVE] = values
    return result


def _normalize_quat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    if norm <= 1.0e-12:
        return np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / norm


def _quat_mul(lhs: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = lhs
    w2, x2, y2, z2 = rhs
    return np.asarray(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dtype=np.float64,
    )


def _quat_conjugate(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.asarray((w, -x, -y, -z), dtype=np.float64)


def _quat_rotate(q: np.ndarray, vector: np.ndarray) -> np.ndarray:
    q = _normalize_quat(q)
    vector = np.asarray(vector, dtype=np.float64).reshape(3)
    xyz = q[1:]
    return vector + 2.0 * np.cross(
        xyz,
        np.cross(xyz, vector) + q[0] * vector,
    )


def _axis_quat(axis: str, angle: float) -> np.ndarray:
    half = 0.5 * float(angle)
    result = np.zeros(4, dtype=np.float64)
    result[0] = math.cos(half)
    result[{"x": 1, "y": 2, "z": 3}[axis]] = math.sin(half)
    return result


def _waist_z_quat(torso_quat: np.ndarray, q_native: np.ndarray) -> np.ndarray:
    result = _normalize_quat(torso_quat)
    for axis, angle in zip(("y", "x", "z"), q_native[:3]):
        result = _quat_mul(result, _axis_quat(axis, float(angle)))
    return _normalize_quat(result)


def _yaw(q: np.ndarray) -> float:
    w, x, y, z = _normalize_quat(q)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _rotation_6d(q: np.ndarray) -> np.ndarray:
    w, x, y, z = _normalize_quat(q)
    return np.asarray(
        (
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - z * w),
            2.0 * (x * y + z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (x * z - y * w),
            2.0 * (y * z + x * w),
        ),
        dtype=np.float32,
    )


def _gravity_direction(q: np.ndarray) -> np.ndarray:
    w, x, y, z = _normalize_quat(q)
    return np.asarray(
        (
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            2.0 * (z * z + w * w) - 1.0,
        ),
        dtype=np.float32,
    ) * -1.0


def _validate_reference(reference: PolicyReference) -> PolicyReference:
    joint_pos = np.ascontiguousarray(reference.joint_pos, dtype=np.float32)
    root_quat = np.ascontiguousarray(reference.root_quat, dtype=np.float32)
    if joint_pos.shape != (REFERENCE_FRAMES, NUM_JOINTS):
        raise ValueError(f"joint_pos has shape {joint_pos.shape}; expected (10,29)")
    if root_quat.shape != (REFERENCE_FRAMES, 4):
        raise ValueError(f"root_quat has shape {root_quat.shape}; expected (10,4)")
    if not np.isfinite(joint_pos).all() or not np.isfinite(root_quat).all():
        raise ValueError("GIGA_WBC policy reference contains non-finite values")
    norms = np.linalg.norm(root_quat, axis=1)
    if np.any(norms <= 1.0e-6):
        raise ValueError("GIGA_WBC policy reference contains an invalid quaternion")
    frame_indices = None
    if reference.frame_indices is not None:
        frame_indices = np.asarray(reference.frame_indices, dtype=np.int64).reshape(-1)
        if frame_indices.shape != (REFERENCE_FRAMES,):
            raise ValueError("GIGA_WBC policy frame_indices must have shape (10,)")
        if np.any(np.diff(frame_indices) <= 0):
            raise ValueError("GIGA_WBC policy frame_indices must be strictly increasing")
        frame_indices = frame_indices.copy()
    source_id = str(reference.source_id).strip()
    if not source_id:
        raise ValueError("GIGA_WBC policy reference source_id must not be empty")
    position_values = (
        reference.root_pos,
        reference.root_pos_base,
        reference.root_quat_base,
    )
    if any(value is not None for value in position_values) and not all(
        value is not None for value in position_values
    ):
        raise ValueError(
            "GIGA_WBC policy translation reference requires root_pos, "
            "root_pos_base and root_quat_base"
        )
    root_pos = root_pos_base = root_quat_base = None
    if reference.root_pos is not None:
        root_pos = np.ascontiguousarray(reference.root_pos, dtype=np.float32)
        root_pos_base = np.asarray(
            reference.root_pos_base, dtype=np.float32
        ).reshape(-1)
        root_quat_base = np.asarray(
            reference.root_quat_base, dtype=np.float32
        ).reshape(-1)
        if root_pos.shape != (REFERENCE_FRAMES, 3):
            raise ValueError("GIGA_WBC policy root_pos must have shape (10,3)")
        if root_pos_base.shape != (3,) or root_quat_base.shape != (4,):
            raise ValueError(
                "GIGA_WBC policy root position base must have shapes (3,) and (4,)"
            )
        if not all(
            np.isfinite(value).all()
            for value in (root_pos, root_pos_base, root_quat_base)
        ):
            raise ValueError("GIGA_WBC policy translation reference contains non-finite values")
        base_norm = float(np.linalg.norm(root_quat_base))
        if base_norm <= 1.0e-6:
            raise ValueError("GIGA_WBC policy root_quat_base is invalid")
        root_quat_base = np.ascontiguousarray(
            root_quat_base / base_norm, dtype=np.float32
        )
    gravity_quat = None
    if reference.gravity_quat is not None:
        gravity_quat = np.ascontiguousarray(
            reference.gravity_quat, dtype=np.float32
        )
        if gravity_quat.shape != (REFERENCE_FRAMES, 4):
            raise ValueError("GIGA_WBC policy gravity_quat must have shape (10,4)")
        gravity_norms = np.linalg.norm(gravity_quat, axis=1)
        if not np.isfinite(gravity_quat).all() or np.any(
            gravity_norms <= 1.0e-6
        ):
            raise ValueError("GIGA_WBC policy gravity_quat contains an invalid quaternion")
        gravity_quat = np.ascontiguousarray(
            gravity_quat / gravity_norms[:, None], dtype=np.float32
        )
    return PolicyReference(
        joint_pos,
        np.ascontiguousarray(root_quat / norms[:, None], dtype=np.float32),
        frame_indices,
        source_id,
        root_pos,
        root_pos_base,
        root_quat_base,
        gravity_quat,
    )


class GigaWbcMakerL01Policy(JointPolicy):
    """GIGA_WBC policy with causal 50 Hz live and replay references."""

    reference_rate_hz = 50.0
    requires_contiguous_reference = True
    reference_window_size = REFERENCE_FRAMES + 1
    reference_center_offset = 1
    uses_root_translation = True

    joint_contract = PolicyJointContract(
        observation=MAKER_L01_POLICY_JOINTS,
        action=MAKER_L01_POLICY_JOINTS,
    )

    def __init__(
        self,
        encoder_onnx_path: str,
        decoder_onnx_path: str,
        *,
        reference: PolicyReference | None = None,
        use_smpl_ref_zmq: bool = False,
        smpl_ref_zmq_host: str = SMPL_REF_HOST,
        smpl_ref_zmq_port: int = SMPL_REF_PORT,
        smpl_ref_zmq_topic: str = SMPL_REF_TOPIC,
        enable_gmr: bool = False,
        gmr_root: str | None = None,
        gmr_human_height: float | None = None,
        live_ref_timeout_s: float = 0.5,
        runtime: InferenceRuntime | None = None,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self._runtime = runtime or default_runtime()
        self._model_identity = []
        for path in (encoder_onnx_path, decoder_onnx_path):
            digest = hashlib.sha256()
            with open(path, "rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            self._model_identity.append(f"{Path(path).resolve()} sha256={digest.hexdigest()}")
        self._fixed_reference = _validate_reference(reference or PolicyReference.standing())
        self.reference = self._fixed_reference
        self.use_smpl_ref_zmq = bool(use_smpl_ref_zmq)
        self.smpl_ref_zmq_host = str(smpl_ref_zmq_host)
        self.smpl_ref_zmq_port = int(smpl_ref_zmq_port)
        self.smpl_ref_zmq_topic = str(smpl_ref_zmq_topic)
        self.enable_gmr = bool(enable_gmr or use_smpl_ref_zmq)
        self.gmr_root = gmr_root
        self.gmr_human_height = gmr_human_height
        self.live_ref_timeout_s = float(live_ref_timeout_s)
        if not math.isfinite(self.live_ref_timeout_s) or self.live_ref_timeout_s <= 0.0:
            raise ValueError("live_ref_timeout_s must be positive and finite")
        self.default_dof_pos = POLICY_PARAMETERS.default_position
        self.kps = POLICY_PARAMETERS.kp
        self.kds = POLICY_PARAMETERS.kd
        self.action_scale = POLICY_PARAMETERS.action_scale
        self.target_dof_pos = self._target_buffer.position
        self.last_action = np.zeros(NUM_JOINTS, dtype=np.float32)
        self.raw_action = np.zeros(NUM_JOINTS, dtype=np.float32)
        self.encoder_input = np.zeros((1, ENCODER_INPUT_DIM), dtype=np.float32)
        self.decoder_input = np.zeros((1, DECODER_INPUT_DIM), dtype=np.float32)
        self.past_key_values = np.zeros((6, 2, 1, 4, 32, 64), dtype=np.float32)
        self.cache_valid = np.zeros((1, 32), dtype=np.float32)
        self.abs_position = np.zeros((1,), dtype=np.float32)
        self.gmm_pi_logits = np.zeros((1, 4), dtype=np.float32)
        self.gmm_mu = np.zeros((1, 4, 64), dtype=np.float32)
        self.gmm_log_sigma = np.zeros((1, 4, 64), dtype=np.float32)
        self.has_previous_gmm = False
        self.last_status = "not_started"
        self.head_reference = HeadReference()
        self._heading_delta: np.ndarray | None = None
        self._logger: LoggerLike | None = None
        self._reference_epoch = 0
        self._active_reference_key: str | None = None
        self._active_frame_index: int | None = None
        self._external_reference_key: str | None = None
        self._last_reference_input_error: str | None = None
        self._init_reference_runtime()

        self._encoder = None
        self._decoder = None
        try:
            self._encoder = self._runtime.open_backend(
                ModelSpec.onnx(
                    encoder_onnx_path,
                    input_names=ENCODER_INPUT_NAMES,
                    output_names=ENCODER_OUTPUT_NAMES,
                ),
                backend=backend,
            )
            self._decoder = self._runtime.open_backend(
                ModelSpec.onnx(
                    decoder_onnx_path,
                    input_names=DECODER_INPUT_NAMES,
                    output_names=DECODER_OUTPUT_NAMES,
                ),
                backend=backend,
            )
            self._validate_model_contracts()
            self._encoder_inputs = {"obs_dict": self.encoder_input}
            self._decoder_inputs = {
                "obs_dict": self.decoder_input,
                "past_key_values": self.past_key_values,
                "cache_valid": self.cache_valid,
                "abs_position": self.abs_position,
            }
            runs = self._runtime.options.warmup_runs
            self._encoder.warmup(self._encoder_inputs, runs)
            self._decoder.warmup(self._decoder_inputs, runs)
            if self.enable_gmr:
                self._init_gmr_worker()
            self._init_zmq()
        except BaseException:
            self.close()
            raise
        self.reset()

    def _validate_model_contracts(self) -> None:
        encoder_shapes = {
            "obs_dict": (1, 444),
            "encoded_tokens": (1, 64),
        }
        decoder_shapes = {
            "obs_dict": (1, 160),
            "past_key_values": (6, 2, 1, 4, 32, 64),
            "cache_valid": (1, 32),
            "abs_position": (1,),
            "action": (1, 29),
            "pi_logits": (1, 4),
            "mu": (1, 4, 64),
            "log_sigma": (1, 4, 64),
            "present_key_values": (6, 2, 1, 4, 32, 64),
            "present_cache_valid": (1, 32),
            "present_abs_position": (1,),
        }
        for name, expected in encoder_shapes.items():
            actual = self._encoder.input_shape(name) if name in ENCODER_INPUT_NAMES else self._encoder.output_shape(name)
            if tuple(actual) != expected:
                raise ValueError(f"GIGA_WBC policy encoder {name} shape {actual}, expected {expected}")
        for name, expected in decoder_shapes.items():
            actual = self._decoder.input_shape(name) if name in DECODER_INPUT_NAMES else self._decoder.output_shape(name)
            if tuple(actual) != expected:
                raise ValueError(f"GIGA_WBC policy decoder {name} shape {actual}, expected {expected}")
        metadata = self._decoder.metadata
        if metadata.get("has_gmm_outputs") != "true":
            raise ValueError("GIGA_WBC policy decoder metadata does not enable GMM outputs")
        if metadata.get("gmm_num_components") != "4" or metadata.get("gmm_z_dim") != "64":
            raise ValueError("GIGA_WBC policy decoder GMM metadata must be K=4, z_dim=64")
        try:
            self.rope_max_seq_len = int(metadata["rope_max_seq_len"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("GIGA_WBC policy decoder has no valid rope_max_seq_len metadata") from exc
        if self.rope_max_seq_len <= ROPE_RESET_MARGIN:
            raise ValueError("GIGA_WBC policy decoder rope_max_seq_len is too small")

    def bind_logger(self, logger: LoggerLike) -> None:
        self._logger = logger
        converter = getattr(self, "_active_gmr_converter", None)
        if hasattr(converter, "runtime_info"):
            logger.info(f"GIGA_WBC policy GMR isolated worker: {converter.runtime_info}")
        for identity in self._model_identity:
            logger.info(f"GIGA_WBC policy model: {identity}")
        logger.info("GIGA_WBC policy contract: physical_root=torso_link, tracking_anchor=waist_z_link; "
                    "PICO raw-body GMR, 11x20ms, live mask1")

    def configure_runtime(
        self,
        *,
        yaw_bias_rad: float,
        live_ref_timeout_s: float,
        idle_frame_start: int,
        source_blend_duration_s: float,
    ) -> None:
        # GIGA_WBC policy captures the robot/reference heading directly. The old yaw bias
        # and idle-frame selector are accepted only to preserve the state API.
        values = (yaw_bias_rad, live_ref_timeout_s, source_blend_duration_s)
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("GIGA_WBC policy runtime parameters must be finite")
        if live_ref_timeout_s <= 0.0:
            raise ValueError("live_ref_timeout_s must be positive")
        if idle_frame_start < 0 or source_blend_duration_s < 0.0:
            raise ValueError("GIGA_WBC policy runtime parameters must be non-negative")
        self.live_ref_timeout_s = float(live_ref_timeout_s)

    def _init_reference_runtime(self) -> None:
        self._reference_messages: deque[bytes] = deque(maxlen=1)
        self._gmr_requests: deque[tuple[str, int, SmplReferenceWindow | PicoReferenceWindow]] = deque(maxlen=1)
        self._gmr_results: dict[str, tuple[int, PolicyReference, float]] = {}
        self._gmr_errors: dict[str, BaseException] = {}
        self._gmr_error_reported: set[str] = set()
        self._gmr_lock = Lock()
        self._gmr_wakeup = Event()
        self._gmr_stop = Event()
        self._gmr_ready = Event()
        self._gmr_init_error: BaseException | None = None
        self._gmr_thread: Thread | None = None
        self._zmq_stop = Event()
        self._zmq_ready = Event()
        self._zmq_error: BaseException | None = None
        self._zmq_thread: Thread | None = None

    def _init_gmr_worker(self) -> None:
        self._gmr_thread = Thread(target=self._run_gmr_worker, name="giga_wbc-policy-gmr-maker_l01", daemon=False)
        self._gmr_thread.start()
        self._gmr_ready.wait()
        if self._gmr_init_error is not None:
            raise RuntimeError(f"cannot initialize GIGA_WBC policy GMR adapter: {self._gmr_init_error}") from self._gmr_init_error

    def _run_gmr_worker(self) -> None:
        try:
            converter = self._new_gmr_converter("pico" if self.use_smpl_ref_zmq else "smpl")
        except BaseException as exc:
            self._gmr_init_error = exc
            self._gmr_ready.set()
            return
        self._gmr_ready.set()
        try:
            self._consume_gmr_requests(converter)
        finally:
            # The consumer owns replacements when switching input kinds.
            if hasattr(self._active_gmr_converter, "close"):
                self._active_gmr_converter.close()

    def _new_gmr_converter(self, input_kind):
        factory = GmrProcessRetargeter if input_kind == "pico" else GmrMakerL01Retargeter
        converter = factory(gmr_root=self.gmr_root, actual_human_height=self.gmr_human_height,
                            input_kind=input_kind)
        self._active_gmr_converter = converter
        if self._logger is not None and hasattr(converter, "runtime_info"):
            self._logger.info(f"GIGA_WBC policy GMR isolated worker: {converter.runtime_info}")
        return converter

    def _consume_gmr_requests(self, converter) -> None:
        last_diagnostic_mono = 0.0
        pending = None
        pending_since = None
        completed_count = 0
        diagnostic_start = time.monotonic()
        while not self._gmr_stop.is_set():
            if pending is None:
                self._gmr_wakeup.wait(timeout=0.05)
            self._gmr_wakeup.clear()
            if self._gmr_stop.is_set():
                break
            # Finish the selected snapshot before accepting another window.
            # Repeatedly chasing newest after two frames starves all output
            # whenever solving is slower than the 50 Hz source. Only a new
            # calibration/source is allowed to cancel an unfinished snapshot.
            if pending is not None and self._gmr_requests:
                newest = self._gmr_requests[-1]
                if newest[1] != pending[1] or newest[2].source_id != pending[2].source_id:
                    pending = None
                    pending_since = None
            if pending is None:
                try:
                    kind, epoch, request = self._gmr_requests.pop()
                except IndexError:
                    continue
                window_started = time.monotonic()
            else:
                kind, epoch, request = pending
            pending = None
            if epoch != self._reference_epoch:
                pending_since = None
                continue
            try:
                input_kind = "pico" if isinstance(request, PicoReferenceWindow) else "smpl"
                received_at = request.received_monotonic if input_kind == "pico" else None
                if received_at is not None and received_at > time.monotonic() + .1:
                    raise ValueError("PICO receive timestamp is ahead of the local monotonic clock")
                if received_at is not None and time.monotonic() - received_at > self.live_ref_timeout_s:
                    pending_since = None
                    if self._logger is not None and time.monotonic() - last_diagnostic_mono >= 5.0:
                        self._logger.warning("GIGA_WBC policy GMR dropped an expired PICO input before solving")
                        last_diagnostic_mono = time.monotonic()
                    continue
                if converter.input_kind != input_kind:
                    if hasattr(converter, "close"):
                        converter.close()
                    converter = self._new_gmr_converter(input_kind)
                # Two-frame slices bound cancellation/expiry checks. New input
                # waits in the single latest-only slot until this snapshot ends.
                converted = converter.convert(
                    request, reference_dt_s=REFERENCE_DT_S,
                    max_new_frames=2 if input_kind == "pico" else None,
                )
                if self._gmr_requests:
                    newest = self._gmr_requests[-1]
                    if newest[1] != epoch or newest[2].source_id != request.source_id:
                        pending_since = None
                        continue  # A completed old calibration must not leak through.
                pending_since = None
                now = time.monotonic()
                if epoch != self._reference_epoch or (
                    received_at is not None and now - received_at > self.live_ref_timeout_s
                ):
                    continue
                completed_count += 1
                if input_kind == "pico" and self._logger is not None and now - last_diagnostic_mono >= 5.0:
                    stats = converter.last_diagnostics
                    self._logger.info(
                        f"GIGA_WBC policy GMR raw: frames={stats.get('new_frames', 0)} "
                        f"solve_ms={stats.get('solve_ms', 0.0):.2f} "
                        f"solve_cpu_ms={stats.get('solve_cpu_ms', 0.0):.2f} "
                        f"foot_error_mm(L/R)={stats.get('left_foot_error_mm', 0.0):.1f}/"
                        f"{stats.get('right_foot_error_mm', 0.0):.1f} "
                        f"knee_ref_deg(L/R)={stats.get('left_knee_reference_deg', 0.0):.1f}/"
                        f"{stats.get('right_knee_reference_deg', 0.0):.1f} "
                        f"crouch={stats.get('crouch_amount', 0.0):.2f} "
                        f"input_age_ms={(now - received_at) * 1000 if received_at is not None else 0:.1f} "
                        f"window_ms={(now - window_started) * 1000:.2f} "
                        f"output_hz={completed_count / max(now - diagnostic_start, .001):.1f} "
                        f"total_frames={converter.total_retargeted_frames} "
                        f"source={request.source_id} frame={int(request.frame_indices[-1])}"
                    )
                    last_diagnostic_mono = now
                    completed_count = 0
                    diagnostic_start = now
                reference = _validate_reference(
                    PolicyReference(
                        converted.joint_pos,
                        converted.root_quat,
                        converted.frame_indices,
                        converted.source_id,
                        converted.root_pos,
                        converted.root_pos_base,
                        converted.root_quat_base,
                        converted.root_quat,
                    )
                )
                with self._gmr_lock:
                    if epoch == self._reference_epoch and (
                        received_at is None or now - received_at <= self.live_ref_timeout_s
                    ):
                        self._gmr_results[kind] = epoch, reference, received_at if received_at is not None else now
                        self._gmr_errors.pop(kind, None)
                        self._gmr_error_reported.discard(kind)
            except GmrWindowPending:
                pending = kind, epoch, request
                now = time.monotonic()
                if pending_since is None:
                    pending_since = now
                elif now - pending_since >= 1.0 and now - last_diagnostic_mono >= 5.0 and self._logger is not None:
                    self._logger.warning(
                        f"GIGA_WBC policy GMR backlog: no complete reference for {now - pending_since:.2f}s; "
                        f"slice_ms={converter.last_diagnostics.get('solve_ms', 0.0):.2f} "
                        f"pending_frames={converter.last_diagnostics.get('pending_frames', 0)}"
                    )
                    last_diagnostic_mono = now
            except BaseException as exc:
                with self._gmr_lock:
                    if epoch == self._reference_epoch:
                        self._gmr_errors[kind] = exc

    def _submit_gmr_window(self, kind: str, window: SmplReferenceWindow | PicoReferenceWindow) -> None:
        if not self.enable_gmr:
            raise RuntimeError("GIGA_WBC policy GMR reference input is not enabled")
        if isinstance(window, PicoReferenceWindow):
            snapshot = PicoReferenceWindow(
                body_poses=np.array(window.body_poses, dtype=np.float32, copy=True),
                sample_times_ns=np.array(window.sample_times_ns, dtype=np.int64, copy=True),
                frame_indices=np.array(window.frame_indices, dtype=np.int64, copy=True),
                reference_indices=np.array(window.reference_indices, dtype=np.int64, copy=True),
                source_id=str(window.source_id),
                received_monotonic=(window.received_monotonic
                                    if window.received_monotonic is not None else time.monotonic()),
            )
            self._gmr_requests.append((kind, self._reference_epoch, snapshot))
            self._gmr_wakeup.set()
            return
        snapshot = SmplReferenceWindow(
            term1_local=np.array(window.term1_local, dtype=np.float32, copy=True, order="C"),
            root_quat=np.array(window.root_quat, dtype=np.float32, copy=True, order="C"),
            smpl_pose=np.array(window.smpl_pose, dtype=np.float32, copy=True, order="C"),
            frame_indices=np.array(window.frame_indices, dtype=np.int64, copy=True),
            reference_indices=np.array(window.reference_indices, dtype=np.int64, copy=True),
            source_id=str(window.source_id),
            root_translation_w=(
                None
                if window.root_translation_w is None
                else np.array(
                    window.root_translation_w,
                    dtype=np.float32,
                    copy=True,
                    order="C",
                )
            ),
        )
        self._gmr_requests.append((kind, self._reference_epoch, snapshot))
        self._gmr_wakeup.set()

    def _gmr_result(self, kind: str) -> tuple[PolicyReference | None, float]:
        with self._gmr_lock:
            result = self._gmr_results.get(kind)
            error = self._gmr_errors.get(kind)
            should_report = error is not None and kind not in self._gmr_error_reported
            if should_report:
                self._gmr_error_reported.add(kind)
        if should_report and self._logger is not None:
            self._logger.error(f"GIGA_WBC policy GMR {kind} conversion failed: {error}")
        if result is None or result[0] != self._reference_epoch:
            return None, 0.0
        return result[1], result[2]

    def _init_zmq(self) -> None:
        if not self.use_smpl_ref_zmq:
            return
        self._zmq_thread = Thread(target=self._run_reference_receiver, name="giga_wbc-policy-smpl-reference", daemon=False)
        self._zmq_thread.start()
        self._zmq_ready.wait()
        if self._zmq_error is not None:
            raise RuntimeError(f"cannot initialize GIGA_WBC policy SMPL receiver: {self._zmq_error}") from self._zmq_error

    def _run_reference_receiver(self) -> None:
        context = None
        socket = None
        poller = None
        try:
            context = zmq.Context()
            socket = context.socket(zmq.SUB)
            socket.setsockopt(zmq.RCVHWM, 1)
            socket.setsockopt(zmq.LINGER, 0)
            socket.setsockopt_string(zmq.SUBSCRIBE, self.smpl_ref_zmq_topic)
            socket.connect(f"tcp://{self.smpl_ref_zmq_host}:{self.smpl_ref_zmq_port}")
            poller = zmq.Poller()
            poller.register(socket, zmq.POLLIN)
        except BaseException as exc:
            self._zmq_error = exc
        finally:
            self._zmq_ready.set()
        if self._zmq_error is not None:
            if socket is not None:
                socket.close(linger=0)
            if context is not None:
                context.term()
            return
        try:
            while not self._zmq_stop.is_set():
                events = dict(poller.poll(timeout=50))
                if socket not in events:
                    continue
                latest = None
                while True:
                    try:
                        latest = socket.recv(flags=zmq.NOBLOCK)
                    except zmq.Again:
                        break
                if latest is not None:
                    self._reference_messages.append(latest)
        except zmq.ZMQError as exc:
            if not self._zmq_stop.is_set():
                self._zmq_error = exc
        finally:
            try:
                poller.unregister(socket)
            except (KeyError, zmq.ZMQError):
                pass
            socket.close(linger=0)
            context.term()

    @staticmethod
    def _causal_indices(frame_indices: np.ndarray) -> np.ndarray:
        indices = np.asarray(frame_indices, dtype=np.int64).reshape(-1)
        if indices.size < REFERENCE_FRAMES:
            raise ValueError("GIGA_WBC policy reference needs at least 10 dense frames")
        selected = indices[-REFERENCE_FRAMES:]
        if np.any(np.diff(selected) != 1):
            raise ValueError("GIGA_WBC policy reference must end with 10 consecutive 50 Hz frames")
        return selected.copy()

    def _smpl_window_from_fields(
        self,
        fields: dict[str, np.ndarray],
    ) -> SmplReferenceWindow | PicoReferenceWindow:
        source_ready = fields.get("source_ready")
        if source_ready is None or not bool(np.asarray(source_ready).reshape(-1)[-1]):
            raise ValueError("SMPL reference source is not ready")
        raw_indices = fields.get("frame_indices", fields.get("frame_index"))
        if raw_indices is None:
            raise ValueError("SMPL reference has no frame_indices")
        if "body_poses" in fields:
            indices = np.asarray(raw_indices, dtype=np.int64).reshape(-1)
            generation = int(np.asarray(fields["source_generation"]).reshape(-1)[-1])
            received = np.asarray(
                fields.get("source_received_monotonic", [time.monotonic()])
            ).reshape(-1)[-1]
            window = PicoReferenceWindow(
                body_poses=fields["body_poses"],
                sample_times_ns=fields["sample_times_ns"],
                frame_indices=indices,
                reference_indices=self._causal_indices(indices),
                source_id=f"live:pico:{self._reference_epoch}:raw:{generation}",
                received_monotonic=float(received),
            )
            return validate_pico_window(window)
        if fields.get("root_translation_w") is None:
            raise ValueError("GIGA_WBC policy live reference has no root_translation_w")
        indices = np.asarray(raw_indices, dtype=np.int64).reshape(-1)
        selected = self._causal_indices(indices)
        return SmplReferenceWindow(
            term1_local=dense_window(fields["term1_local"], 72, "term1_local"),
            root_quat=dense_window(fields["root_quat"], 4, "root_quat"),
            smpl_pose=dense_window(fields["smpl_pose"], 63, "smpl_pose"),
            frame_indices=indices,
            reference_indices=selected,
            source_id=f"live:pico:{self._reference_epoch}",
            root_translation_w=dense_window(
                fields["root_translation_w"], 3, "root_translation_w"
            ),
        )

    def poll_reference(self) -> PolicyReference | None:
        if not self.use_smpl_ref_zmq:
            return None
        try:
            message = self._reference_messages.pop()
            self._reference_messages.clear()
        except IndexError:
            return self._gmr_result("live")[0]
        try:
            fields = decode_message(message, self.smpl_ref_zmq_topic)
            if fields:
                self._submit_gmr_window("live", self._smpl_window_from_fields(fields))
                self.head_reference.update(fields)
                self._last_reference_input_error = None
        except (
            IndexError,
            KeyError,
            TypeError,
            UnicodeDecodeError,
            ValueError,
            json.JSONDecodeError,
        ) as exc:
            error = f"{type(exc).__name__}: {exc}"
            if error != self._last_reference_input_error and self._logger is not None:
                self._logger.warning(
                    f"GIGA_WBC policy ignored an invalid live reference: {error}"
                )
            self._last_reference_input_error = error
        return self._gmr_result("live")[0]

    def has_fresh_live_reference(self, timeout_s: float | None = None) -> bool:
        self.poll_reference()
        timeout = self.live_ref_timeout_s if timeout_s is None else float(timeout_s)
        live, received_at = self._gmr_result("live")
        expected_source = f"live:pico:{self._reference_epoch}"
        return bool(live is not None
                    and (live.source_id == expected_source or live.source_id.startswith(expected_source + ":raw:"))
                    and time.monotonic() - received_at <= timeout)

    def set_external_reference(
        self,
        term1_local: np.ndarray,
        root_quat: np.ndarray,
        wrist: np.ndarray,
        *,
        smpl_pose: np.ndarray | None,
        root_translation_w: np.ndarray | None = None,
        frame_indices: np.ndarray | None,
        reference_indices: np.ndarray | None = None,
        source_id: str,
        anchor_quat: np.ndarray | None,
        frame_index: int,
    ) -> None:
        del wrist, anchor_quat, reference_indices
        if smpl_pose is None:
            raise ValueError("GIGA_WBC policy GMR replay requires smpl_pose [N,63]")
        term1 = np.asarray(term1_local, dtype=np.float32)
        count = term1.shape[0] if term1.ndim >= 2 else 0
        indices = np.asarray(frame_indices, dtype=np.int64).reshape(-1) if frame_indices is not None else int(frame_index) + np.arange(count, dtype=np.int64)
        selected = self._causal_indices(indices)
        source_name = str(source_id).strip() or "npz_replay"
        source_key = f"external:{source_name}:{self._reference_epoch}"
        self._external_reference_key = source_key
        self._submit_gmr_window(
            "external",
            SmplReferenceWindow(
                term1_local=term1,
                root_quat=root_quat,
                smpl_pose=smpl_pose,
                frame_indices=indices,
                reference_indices=selected,
                source_id=source_key,
                root_translation_w=root_translation_w,
            ),
        )

    def clear_external_reference(self) -> None:
        self._external_reference_key = None
        with self._gmr_lock:
            self._gmr_results.pop("external", None)
            self._gmr_errors.pop("external", None)
            self._gmr_error_reported.discard("external")

    def _choose_reference(self) -> tuple[PolicyReference, str]:
        self.poll_reference()
        if self._external_reference_key is not None:
            external, _ = self._gmr_result("external")
            if external is not None and external.source_id == self._external_reference_key:
                return external, self._external_reference_key
            return self._fixed_reference, "fixed"
        live, received_at = self._gmr_result("live")
        live_key = f"live:pico:{self._reference_epoch}"
        if (
            live is not None
            and (live.source_id == live_key or live.source_id.startswith(live_key + ":raw:"))
        ):
            fresh = time.monotonic() - received_at <= self.live_ref_timeout_s
            if fresh or self._active_reference_key == live.source_id:
                # Once live control has started, a short transport/GMR gap must
                # hold the last valid reference. Falling back to fixed here would
                # reset the causal decoder and create a visible command transient.
                return live, live.source_id
        return self._fixed_reference, "fixed"

    def _activate_reference(self, reference: PolicyReference, source_key: str) -> None:
        latest = int(reference.frame_indices[-1]) if reference.frame_indices is not None else None
        discontinuity = source_key != self._active_reference_key
        rollback = (
            not discontinuity
            and latest is not None
            and self._active_frame_index is not None
            and latest < self._active_frame_index
        )
        self.reference = reference
        if discontinuity or rollback:
            self.last_action.fill(0.0)
            self.raw_action.fill(0.0)
            self._reset_decoder_state()
            self.reset_yaw_alignment()
        if discontinuity and self._logger is not None:
            if source_key.startswith("live:pico:"):
                self._logger.info(
                    "GIGA_WBC policy switched to the live PICO reference (mask 1)"
                )
            elif source_key == "fixed":
                self._logger.info(
                    "GIGA_WBC policy is using the fixed standing reference (mask 2)"
                )
        self._active_reference_key = source_key
        self._active_frame_index = latest

    def _refresh_reference(self) -> None:
        self._activate_reference(*self._choose_reference())

    def set_fixed_reference(self, reference: PolicyReference) -> None:
        self._fixed_reference = _validate_reference(reference)
        self._activate_reference(self._fixed_reference, "fixed")

    def reset_yaw_alignment(self) -> None:
        self._heading_delta = None

    def _capture_heading(self, anchor_quat: np.ndarray) -> None:
        if self._heading_delta is None:
            delta = _yaw(anchor_quat) - _yaw(self.reference.root_quat[0])
            self._heading_delta = _axis_quat("z", delta)

    def _build_encoder_input(
        self,
        q_native: np.ndarray,
        torso_quat: np.ndarray,
    ) -> np.ndarray:
        anchor_quat = _waist_z_quat(torso_quat, q_native)
        self._capture_heading(anchor_quat)
        data = self.encoder_input[0]
        data.fill(0.0)
        has_reference_position = self.reference.root_pos is not None
        # Real hardware has no trustworthy world-space root position. This is
        # GIGA_WBC mask 1: keep the reference's internal root trajectory while the
        # robot-relative root-position block remains masked out.
        data[0] = 1 if has_reference_position else INITIAL_MASK_TYPE
        data[4:294] = native_to_network(self.reference.joint_pos).reshape(-1)
        anchor_inverse = _quat_conjugate(anchor_quat)
        if has_reference_position:
            base_inverse = _quat_conjugate(self.reference.root_quat_base)
            for index, root_pos in enumerate(self.reference.root_pos):
                data[354 + index * 3 : 357 + index * 3] = _quat_rotate(
                    base_inverse,
                    root_pos - self.reference.root_pos_base,
                )
        gravity_quat = self.reference.gravity_quat
        if gravity_quat is None:
            gravity_quat = self.reference.root_quat
        for index, root_quat in enumerate(self.reference.root_quat):
            aligned_reference = _quat_mul(self._heading_delta, _normalize_quat(root_quat))
            data[294 + index * 6 : 300 + index * 6] = _rotation_6d(_quat_mul(anchor_inverse, aligned_reference))
            data[414 + index * 3 : 417 + index * 3] = _gravity_direction(
                gravity_quat[index]
            )
        return self.encoder_input

    def _build_decoder_input(
        self,
        q_native: np.ndarray,
        dq_native: np.ndarray,
        torso_quat: np.ndarray,
        angular_velocity: np.ndarray,
        linear_acceleration: np.ndarray,
        token: np.ndarray,
    ) -> np.ndarray:
        data = self.decoder_input[0]
        data[0:3] = angular_velocity
        data[3:6] = linear_acceleration
        data[6:35] = native_to_network(q_native - self.default_dof_pos)
        data[35:64] = native_to_network(dq_native)
        data[64:93] = self.last_action
        data[93:96] = _gravity_direction(_waist_z_quat(torso_quat, q_native))
        data[96:160] = token
        return self.decoder_input

    def _reset_decoder_state(self) -> None:
        self.past_key_values.fill(0.0)
        self.cache_valid.fill(0.0)
        self.abs_position.fill(0.0)
        self.gmm_pi_logits.fill(0.0)
        self.gmm_mu.fill(0.0)
        self.gmm_log_sigma.fill(0.0)
        self.has_previous_gmm = False

    def _maybe_reset_rope(self) -> None:
        if self.abs_position[0] >= self.rope_max_seq_len - ROPE_RESET_MARGIN:
            self._reset_decoder_state()

    def reset(self, frame: InferenceFrame | None = None) -> None:
        self.head_reference.reset()
        self._reference_epoch += 1
        self._external_reference_key = None
        self._active_reference_key = None
        self._active_frame_index = None
        self.reference = self._fixed_reference
        self._last_reference_input_error = None
        self._reference_messages.clear()
        self._gmr_requests.clear()
        with self._gmr_lock:
            self._gmr_results.clear()
            self._gmr_errors.clear()
            self._gmr_error_reported.clear()
        self.last_action.fill(0.0)
        self.raw_action.fill(0.0)
        self._reset_decoder_state()
        self.reset_yaw_alignment()
        if frame is not None:
            joints = self.bind_joints(frame)
            self._capture_heading(_waist_z_quat(frame.quat_wxyz, joints.position))
        np.copyto(self.target_dof_pos, self.default_dof_pos)
        self.publish_output(self.target_dof_pos, self.kps, self.kds)
        self.last_status = "reset"

    def inference_step(
        self,
        q_native: np.ndarray,
        dq_native: np.ndarray,
        torso_quat: np.ndarray,
        angular_velocity: np.ndarray,
        linear_acceleration: np.ndarray,
    ) -> np.ndarray:
        q_native = np.asarray(q_native, dtype=np.float32).reshape(NUM_JOINTS)
        dq_native = np.asarray(dq_native, dtype=np.float32).reshape(NUM_JOINTS)
        torso_quat = np.asarray(torso_quat, dtype=np.float64).reshape(4)
        angular_velocity = np.asarray(angular_velocity, dtype=np.float32).reshape(3)
        linear_acceleration = np.asarray(linear_acceleration, dtype=np.float32).reshape(3)
        if not all(
            np.isfinite(value).all()
            for value in (
                q_native,
                dq_native,
                torso_quat,
                angular_velocity,
                linear_acceleration,
            )
        ):
            raise ValueError("GIGA_WBC policy robot observation contains non-finite values")

        self._maybe_reset_rope()
        self._build_encoder_input(q_native, torso_quat)
        try:
            token = np.asarray(
                self._encoder.run(self._encoder_inputs)["encoded_tokens"],
                dtype=np.float32,
            ).reshape(TOKEN_DIM)
            if not np.isfinite(token).all():
                raise ValueError("GIGA_WBC policy encoder produced non-finite tokens")
            self._build_decoder_input(
                q_native,
                dq_native,
                torso_quat,
                angular_velocity,
                linear_acceleration,
                token,
            )
            outputs = self._decoder.run(self._decoder_inputs)
            raw_action = np.asarray(outputs["action"], dtype=np.float32).reshape(-1)
            if raw_action.shape != (NUM_JOINTS,):
                raise ValueError(f"GIGA_WBC policy action has shape {raw_action.shape}; expected (29,)")
            checked_outputs = (
                raw_action,
                outputs["pi_logits"],
                outputs["mu"],
                outputs["log_sigma"],
                outputs["present_cache_valid"],
                outputs["present_abs_position"],
            )
            if not all(np.isfinite(value).all() for value in checked_outputs):
                raise ValueError("GIGA_WBC policy decoder produced non-finite outputs")
            np.copyto(self.raw_action, raw_action)
            np.copyto(self.last_action, np.clip(raw_action, -ACTION_CLIP, ACTION_CLIP))
            np.copyto(self.past_key_values, outputs["present_key_values"])
            np.copyto(self.cache_valid, outputs["present_cache_valid"])
            np.copyto(self.abs_position, outputs["present_abs_position"])
            np.copyto(self.gmm_pi_logits, outputs["pi_logits"])
            np.copyto(self.gmm_mu, outputs["mu"])
            np.copyto(self.gmm_log_sigma, outputs["log_sigma"])
            self.has_previous_gmm = True
        except BaseException:
            self._reset_decoder_state()
            raise

        native_action = network_to_native(self.last_action)
        np.copyto(self.target_dof_pos, self.default_dof_pos + native_action * self.action_scale)
        self.publish_output(self.target_dof_pos, self.kps, self.kds)
        source = (self._active_reference_key or "fixed").split(":", 1)[0]
        mask_type = int(self.encoder_input[0, 0])
        self.last_status = f"policy_{source}_reference_mask{mask_type}"
        return self.target_dof_pos

    def step(
        self,
        frame: InferenceFrame,
        dt: float,
        *,
        advance: bool = True,
    ) -> PolicyOutput:
        del dt
        if not advance:
            return self.output
        if frame.linear_acceleration is None:
            raise RuntimeError("GIGA_WBC policy requires IMU linear_acceleration specific force")
        self._refresh_reference()
        joints = self.bind_joints(frame)
        self.inference_step(
            joints.position,
            joints.velocity,
            frame.quat_wxyz,
            frame.angular_velocity,
            frame.linear_acceleration,
        )
        return self.output

    def decode_into(self, outputs: Mapping[str, np.ndarray]) -> None:
        """Satisfy JointPolicy; GIGA_WBC policy decodes the two-model pipeline inline."""

    def close(self) -> None:
        self._zmq_stop.set()
        if self._zmq_thread is not None:
            self._zmq_thread.join(timeout=1.0)
            if self._zmq_thread.is_alive():
                raise RuntimeError("GIGA_WBC policy SMPL reference receiver did not stop")
            self._zmq_thread = None
        self._gmr_stop.set()
        self._gmr_wakeup.set()
        if self._gmr_thread is not None:
            self._gmr_thread.join(timeout=2.0)
            if self._gmr_thread.is_alive():
                raise RuntimeError("GIGA_WBC policy GMR worker did not stop")
            self._gmr_thread = None
        if self._encoder is not None:
            self._encoder.close()
            self._encoder = None
        if self._decoder is not None:
            self._decoder.close()
            self._decoder = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


__all__ = [
    "NETWORK_JOINT_NAMES",
    "NETWORK_TO_NATIVE",
    "POLICY_PARAMETERS",
    "GigaWbcMakerL01Policy",
    "PolicyReference",
    "native_to_network",
    "network_to_native",
]
