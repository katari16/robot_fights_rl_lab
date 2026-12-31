"""External GMR adapter for converting SMPL windows to native maker_l01 references.

This module loads only the retargeting core from the shared
``deploy/teleop/gmr`` checkout (or ``GIGA_WBC_GMR_ROOT`` when explicitly set),
without the viewer modules.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import numpy as np
from scipy.spatial.transform import Rotation

from .pico_reachability import PicoReachability

PICO_BODY_NAMES = (
    "Pelvis",
    "Left_Hip",
    "Right_Hip",
    "Spine1",
    "Left_Knee",
    "Right_Knee",
    "Spine2",
    "Left_Ankle",
    "Right_Ankle",
    "Spine3",
    "Left_Foot",
    "Right_Foot",
    "Neck",
    "Left_Collar",
    "Right_Collar",
    "Head",
    "Left_Shoulder",
    "Right_Shoulder",
    "Left_Elbow",
    "Right_Elbow",
    "Left_Wrist",
    "Right_Wrist",
    "Left_Hand",
    "Right_Hand",
)
_Z_UP = Rotation.from_euler("x", 90, degrees=True)


def validated_body_pose(value):
    pose = np.array(value, dtype=np.float64, copy=True)
    if pose.shape != (24, 7) or not np.isfinite(pose).all():
        raise ValueError("PICO body pose must be finite (24,7) XYZ/XYZW")
    norms = np.linalg.norm(pose[:, 3:], axis=1)
    if np.any(norms < 1e-6):
        raise ValueError("PICO body pose contains a zero quaternion")
    pose[:, 3:] /= norms[:, None]
    return pose


def pico_to_gmr_frame(value):
    """Same basis and joint names as the G1 XRobot GMR sender."""
    pose = validated_body_pose(value)
    positions = _Z_UP.apply(pose[:, :3])
    quaternions = (_Z_UP * Rotation.from_quat(pose[:, 3:])).as_quat(scalar_first=True)
    return {name: (positions[i].copy(), quaternions[i].copy()) for i, name in enumerate(PICO_BODY_NAMES)}


NUM_JOINTS = 29
SMPL_POSE_DIM = 63
SMPL_JOINT_COUNT = 24
GMR_CACHE_FRAMES = 256

MAKER_L01_NATIVE_JOINT_NAMES = (
    "waist_y_joint",
    "waist_x_joint",
    "waist_z_joint",
    "l_hip_y_joint",
    "l_hip_x_joint",
    "l_hip_z_joint",
    "l_knee_y_joint",
    "l_ankle_y_joint",
    "l_ankle_x_joint",
    "r_hip_y_joint",
    "r_hip_x_joint",
    "r_hip_z_joint",
    "r_knee_y_joint",
    "r_ankle_y_joint",
    "r_ankle_x_joint",
    "l_shoulder_y_joint",
    "l_shoulder_x_joint",
    "l_shoulder_z_joint",
    "l_elbow_y_joint",
    "l_wrist_x_joint",
    "l_wrist_y_joint",
    "l_wrist_z_joint",
    "r_shoulder_y_joint",
    "r_shoulder_x_joint",
    "r_shoulder_z_joint",
    "r_elbow_y_joint",
    "r_wrist_x_joint",
    "r_wrist_y_joint",
    "r_wrist_z_joint",
)

# First 24 joints produced by GIGA_WBC's NumPy SMPL FK: SMPL-X joints 0..21
# followed by the two hand endpoints (39 and 54).
SMPL_FRAME_NAMES = (
    "pelvis",
    "left_hip",
    "right_hip",
    "spine1",
    "left_knee",
    "right_knee",
    "spine2",
    "left_ankle",
    "right_ankle",
    "spine3",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hand",
    "right_hand",
)
SMPL_PARENTS = np.asarray(
    [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21],
    dtype=np.int64,
)

# GIGA_WBC's root quaternion is ``root_z_up * SMPL_BASE_INVERSE``.  Undo the
# fixed basis transform before giving a frame to GMR's ``src_human=smpl``.
SMPL_BASE_INVERSE_WXYZ = np.asarray([0.5, -0.5, -0.5, -0.5], dtype=np.float64)


@dataclass(frozen=True)
class SmplReferenceWindow:
    term1_local: np.ndarray
    root_quat: np.ndarray
    smpl_pose: np.ndarray
    frame_indices: np.ndarray
    reference_indices: np.ndarray
    source_id: str
    root_translation_w: np.ndarray | None = None


@dataclass(frozen=True)
class PicoReferenceWindow:
    body_poses: np.ndarray
    sample_times_ns: np.ndarray
    frame_indices: np.ndarray
    reference_indices: np.ndarray
    source_id: str
    received_monotonic: float | None = None


class GmrWindowPending(Exception):
    """A bounded IK slice finished; resume the selected snapshot from cache."""


def validate_pico_window(window: PicoReferenceWindow) -> PicoReferenceWindow:
    poses = np.asarray(window.body_poses, dtype=np.float32)
    times = np.asarray(window.sample_times_ns, dtype=np.int64).reshape(-1)
    indices = np.asarray(window.frame_indices, dtype=np.int64).reshape(-1)
    selected = np.asarray(window.reference_indices, dtype=np.int64).reshape(-1)
    if poses.shape != (11, 24, 7) or times.shape != (11,) or indices.shape != (11,):
        raise ValueError("raw PICO reference requires 11 full-body frames and timestamps")
    if not np.isfinite(poses).all() or np.any(np.linalg.norm(poses[:, :, 3:], axis=2) < 1e-6):
        raise ValueError("raw PICO reference contains invalid positions/quaternions")
    if times[0] <= 0 or np.any(np.diff(times) != 20_000_000) or np.any(np.diff(indices) != 1):
        raise ValueError("raw PICO reference must use consecutive physical 50 Hz samples")
    if not np.array_equal(selected, indices[1:]) or not str(window.source_id).strip():
        raise ValueError("raw PICO reference requires base t-10 and tokenizer frames t-9..t")
    received = window.received_monotonic
    if received is not None and (not np.isfinite(received) or received <= 0):
        raise ValueError("invalid PICO receive timestamp")
    return PicoReferenceWindow(poses, times, indices, selected, str(window.source_id), received)


@dataclass(frozen=True)
class GmrMakerL01ReferenceWindow:
    joint_pos: np.ndarray
    joint_vel: np.ndarray
    root_quat: np.ndarray
    frame_indices: np.ndarray
    source_id: str
    root_pos: np.ndarray | None = None
    root_pos_base: np.ndarray | None = None
    root_quat_base: np.ndarray | None = None


def _find_gmr_root(explicit_root: str | os.PathLike[str] | None) -> Path:
    candidates: list[Path] = []
    if explicit_root:
        candidates.append(Path(explicit_root))
    environment_root = os.environ.get("GIGA_WBC_GMR_ROOT")
    if environment_root:
        candidates.append(Path(environment_root))
    for parent in Path(__file__).resolve().parents:
        candidates.append(parent / "deploy" / "teleop" / "gmr")
        candidates.append(parent / "teleop" / "gmr")
        candidates.append(parent / "gmr")
    candidates.append(Path.cwd() / "deploy" / "teleop" / "gmr")
    candidates.append(Path.cwd() / "gmr")

    checked: list[str] = []
    for candidate in candidates:
        root = candidate.expanduser().resolve()
        module = root / "general_motion_retargeting" / "motion_retarget.py"
        checked.append(str(root))
        if module.is_file():
            return root
    raise FileNotFoundError(f"cannot find external GMR checkout; set GIGA_WBC_GMR_ROOT. Checked: {checked}")


def _load_gmr_retarget_class(gmr_root: Path):
    package_dir = gmr_root / "general_motion_retargeting"
    package_name = f"_giga_wbc_external_gmr_{abs(hash(str(gmr_root))):x}"
    package = sys.modules.get(package_name)
    if package is None:
        package = ModuleType(package_name)
        package.__path__ = [str(package_dir)]  # type: ignore[attr-defined]
        package.__package__ = package_name
        sys.modules[package_name] = package

    module_name = f"{package_name}.motion_retarget"
    module = sys.modules.get(module_name)
    if module is None:
        module_path = package_dir / "motion_retarget.py"
        spec = importlib.util.spec_from_file_location(module_name, module_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load GMR module: {module_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(module_name, None)
            raise
    return module.GeneralMotionRetargeting


def _as_matrix(value: object, width: int, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float32)
    if result.ndim > 2:
        result = result.reshape(result.shape[0], -1)
    if result.ndim != 2 or result.shape[1] != width or result.shape[0] == 0:
        raise ValueError(f"{name} has shape {result.shape}; expected (N,{width})")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} contains non-finite values")
    return np.ascontiguousarray(result)


def validate_smpl_window(window: SmplReferenceWindow) -> SmplReferenceWindow:
    term1 = _as_matrix(window.term1_local, SMPL_JOINT_COUNT * 3, "term1_local")
    root = _as_matrix(window.root_quat, 4, "root_quat")
    pose = _as_matrix(window.smpl_pose, SMPL_POSE_DIM, "smpl_pose")
    indices = np.asarray(window.frame_indices, dtype=np.int64).reshape(-1)
    reference_indices = np.asarray(window.reference_indices, dtype=np.int64).reshape(-1)
    count = term1.shape[0]
    if root.shape[0] != count or pose.shape[0] != count or indices.shape[0] != count:
        raise ValueError(f"SMPL window frame count mismatch: term1={count} root={root.shape[0]} pose={pose.shape[0]} indices={indices.shape[0]}")
    translation = None
    if window.root_translation_w is not None:
        translation = _as_matrix(
            window.root_translation_w,
            3,
            "root_translation_w",
        )
        if translation.shape[0] != count:
            raise ValueError("root_translation_w frame count does not match the SMPL window")
    if count > 1 and np.any(np.diff(indices) < 0):
        raise ValueError("SMPL frame_indices must be non-decreasing")
    if reference_indices.shape != (10,):
        raise ValueError("SMPL reference_indices must contain the 10 tokenizer frame ids")
    available = set(indices.tolist())
    missing = [int(index) for index in reference_indices if int(index) not in available]
    if missing:
        raise ValueError(f"reference_indices are absent from dense window: {missing}")
    norms = np.linalg.norm(root, axis=1)
    if np.any(norms <= 1.0e-6):
        raise ValueError("root_quat contains an invalid quaternion")
    root = np.ascontiguousarray(root / norms[:, None], dtype=np.float32)
    source_id = str(window.source_id).strip()
    if not source_id:
        raise ValueError("SMPL source_id must not be empty")
    return SmplReferenceWindow(
        term1,
        root,
        pose,
        indices,
        reference_indices.copy(),
        source_id,
        translation,
    )


class GmrMakerL01Retargeter:
    """Stateful sequential GMR retargeter with overlap-aware frame caching."""

    def __init__(
        self,
        *,
        gmr_root: str | os.PathLike[str] | None = None,
        actual_human_height: float | None = None,
        cache_frames: int = GMR_CACHE_FRAMES,
        input_kind: str = "smpl",
        pico_mapping_path: str | os.PathLike[str] | None = None,
    ) -> None:
        if input_kind not in ("smpl", "pico"):
            raise ValueError("GMR input_kind must be smpl or pico")
        self.input_kind = input_kind
        self.gmr_root = _find_gmr_root(gmr_root)
        if pico_mapping_path is not None:
            self.pico_mapping_path = Path(pico_mapping_path).expanduser().resolve()
        else:
            # The PICO -> L01 mapping ships with the shared GMR package.
            self.pico_mapping_path = self.gmr_root / "general_motion_retargeting" / "ik_configs" / "xrobot_to_l01.json"
        self.actual_human_height = actual_human_height
        self.cache_frames = max(16, int(cache_frames))
        self._GeneralMotionRetargeting = _load_gmr_retarget_class(self.gmr_root)
        self._retargeter = None
        self._source_id: str | None = None
        self._last_retargeted_index: int | None = None
        self._cache: OrderedDict[int, tuple[np.ndarray, ...]] = OrderedDict()
        self.last_diagnostics: dict[str, float | int] = {}
        self.total_retargeted_frames = 0
        self._create_retargeter()

    def _create_retargeter(self) -> None:
        raw_pico = self.input_kind == "pico"
        self._pico_reachability = None
        overrides: dict[str, Path] = {}
        model_override = os.environ.get("GIGA_WBC_GMR_MODEL")
        if model_override:
            model_path = Path(model_override).expanduser().resolve()
            if not model_path.is_file():
                raise FileNotFoundError(f"GIGA_WBC_GMR_MODEL: {model_path}")
            overrides["robot_xml"] = model_path
        if raw_pico:
            # Some GMR versions accept ik_config_path but still read their registry.
            # This module is loaded in a private namespace: register a private L01
            # target so both versions read the requested file without affecting G1.
            overrides["ik_config_path"] = self.pico_mapping_path
        module = sys.modules[self._GeneralMotionRetargeting.__module__]
        source = "xrobot" if raw_pico else "smpl"
        mapping_path = self.pico_mapping_path if raw_pico else module.IK_CONFIG_DICT[source]["maker_l01"]
        target = "giga_wbc_l01_" + hashlib.sha256(str(mapping_path).encode() + str(overrides.get("robot_xml", "")).encode()).hexdigest()[:16]
        module.ROBOT_XML_DICT[target] = overrides.get("robot_xml", module.ROBOT_XML_DICT["maker_l01"])
        module.IK_CONFIG_DICT.setdefault(source, {})[target] = mapping_path
        self._retargeter = self._GeneralMotionRetargeting(
            src_human=source,
            tgt_robot=target,
            actual_human_height=self.actual_human_height,
            verbose=False,
            use_velocity_limit=raw_pico,
            **overrides,
        )
        # Preserve L01's original fallback for custom mappings without this key.
        mapping = json.loads(mapping_path.read_bytes())
        if "root_horizontal_scale" not in mapping:
            self._retargeter.root_horizontal_scale = (
                self.actual_human_height / mapping["human_height_assumption"] if self.actual_human_height is not None else 1.0
            )
        model = self._retargeter.model
        if raw_pico:
            mapping_bytes = self.pico_mapping_path.read_bytes()
            mapping = json.loads(mapping_bytes)
            self.mapping_sha256 = hashlib.sha256(mapping_bytes).hexdigest()
            self.mapping_profile = str(mapping.get("profile", "legacy"))
            if mapping.get("reachability"):
                self._pico_reachability = PicoReachability(self._retargeter, mapping["reachability"])
            if self._retargeter.solver_iterations != 2:
                raise ValueError("GIGA_WBC live GMR requires two iterations per IK stage")
            # The two IK stages together describe ONE 20 ms reference step.
            # Do not integrate each iteration as another full reference period.
            self._pico_ik_dt_s = 0.02 / 4
        self._joint_qpos_addresses = np.asarray(
            [int(model.joint(name).qposadr[0]) for name in MAKER_L01_NATIVE_JOINT_NAMES],
            dtype=np.int64,
        )
        self._anchor_body_id = int(model.body("waist_z_link").id)
        self._torso_body_id = int(model.body("torso_link").id)
        if len(set(self._joint_qpos_addresses.tolist())) != NUM_JOINTS:
            raise RuntimeError("GMR maker_l01 model does not expose 29 unique maker_l01 joints")

    def reset(self, source_id: str) -> None:
        self._source_id = str(source_id)
        self._last_retargeted_index = None
        self._cache.clear()
        self._create_retargeter()

    @staticmethod
    def _build_human_frame(
        term1_local: np.ndarray,
        root_quat_wxyz: np.ndarray,
        smpl_pose: np.ndarray,
        root_translation_w: np.ndarray | None,
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        local_positions = np.asarray(term1_local, dtype=np.float64).reshape(SMPL_JOINT_COUNT, 3)
        root_robot = Rotation.from_quat(root_quat_wxyz, scalar_first=True)
        base_inverse = Rotation.from_quat(SMPL_BASE_INVERSE_WXYZ, scalar_first=True)
        root_smpl_z_up = root_robot * base_inverse.inv()
        world_positions = root_robot.apply(local_positions)
        if root_translation_w is not None:
            world_positions += np.asarray(root_translation_w, dtype=np.float64)

        local_rotations = Rotation.from_rotvec(np.asarray(smpl_pose, dtype=np.float64).reshape(21, 3))
        global_rotations: list[Rotation] = [root_smpl_z_up]
        for index in range(1, 22):
            parent = int(SMPL_PARENTS[index])
            global_rotations.append(global_rotations[parent] * local_rotations[index - 1])
        global_rotations.extend((global_rotations[20], global_rotations[21]))

        return {
            name: (
                np.asarray(world_positions[index], dtype=np.float64),
                np.asarray(
                    global_rotations[index].as_quat(scalar_first=True),
                    dtype=np.float64,
                ),
            )
            for index, name in enumerate(SMPL_FRAME_NAMES)
        }

    def _retarget_frame(
        self,
        index: int,
        term1_local: np.ndarray,
        root_quat: np.ndarray,
        smpl_pose: np.ndarray,
        root_translation_w: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        human_frame = self._build_human_frame(
            term1_local,
            root_quat,
            smpl_pose,
            root_translation_w,
        )
        return self._retarget_human_frame(index, human_frame)

    def _solve_pico_frame(self, human_frame):
        import mink

        engine = self._retargeter
        engine.update_targets(human_frame)
        if self._pico_reachability is not None:
            self._pico_reachability.update(human_frame)
            self.last_diagnostics["crouch_amount"] = self._pico_reachability.crouch_amount
        # The first target has no preceding reference pose. Fit that initial
        # configuration with a bounded warmup before assigning its timestamp;
        # otherwise the first mask1 window encodes solver settling as walking.
        iterations = 8 if engine.retarget_count == 0 else 2
        for tasks in (engine.tasks1, engine.tasks2):
            for _ in range(iterations):
                # Recent Mink's sixth positional argument is safety_break, NOT
                # limits. Explicit keywords are essential for the velocity limit.
                velocity = mink.solve_ik(
                    configuration=engine.configuration,
                    tasks=tasks,
                    dt=self._pico_ik_dt_s,
                    solver=engine.solver,
                    damping=engine.damping,
                    limits=engine.ik_limits,
                )
                engine.configuration.integrate_inplace(velocity, self._pico_ik_dt_s)
        engine.retarget_count += 1
        return engine.configuration.data.qpos.copy()

    def _retarget_human_frame(self, index, human_frame):
        qpos = np.asarray(
            self._solve_pico_frame(human_frame) if self.input_kind == "pico" else self._retargeter.retarget(human_frame),
            dtype=np.float64,
        )
        import mujoco as mj

        mj.mj_forward(self._retargeter.model, self._retargeter.configuration.data)
        joint_pos = np.ascontiguousarray(qpos[self._joint_qpos_addresses], dtype=np.float32)
        anchor_quat = np.ascontiguousarray(
            self._retargeter.configuration.data.xquat[self._anchor_body_id],
            dtype=np.float32,
        )
        torso_pos = np.ascontiguousarray(
            self._retargeter.configuration.data.xpos[self._torso_body_id],
            dtype=np.float32,
        )
        torso_quat = np.ascontiguousarray(
            self._retargeter.configuration.data.xquat[self._torso_body_id],
            dtype=np.float32,
        )
        anchor_pos = np.ascontiguousarray(
            self._retargeter.configuration.data.xpos[self._anchor_body_id],
            dtype=np.float32,
        )
        if joint_pos.shape != (NUM_JOINTS,) or not np.isfinite(joint_pos).all():
            raise RuntimeError(f"GMR returned invalid maker_l01 joint positions at frame {index}")
        if anchor_quat.shape != (4,) or np.linalg.norm(anchor_quat) <= 1.0e-6:
            raise RuntimeError(f"GMR returned invalid waist_z quaternion at frame {index}")
        if torso_pos.shape != (3,) or not np.isfinite(torso_pos).all():
            raise RuntimeError(f"GMR returned invalid torso position at frame {index}")
        if torso_quat.shape != (4,) or np.linalg.norm(torso_quat) <= 1.0e-6:
            raise RuntimeError(f"GMR returned invalid torso quaternion at frame {index}")
        if anchor_pos.shape != (3,) or not np.isfinite(anchor_pos).all():
            raise RuntimeError(f"GMR returned invalid waist_z position at frame {index}")
        if self.input_kind == "pico":
            self.last_diagnostics["left_knee_reference_deg"] = float(np.rad2deg(joint_pos[6]))
            self.last_diagnostics["right_knee_reference_deg"] = float(np.rad2deg(joint_pos[12]))
            for human_name, robot_name, side in (
                ("Left_Foot", "l_ankle_x_link", "left"),
                ("Right_Foot", "r_ankle_x_link", "right"),
            ):
                task = self._retargeter.human_body_to_task2[human_name]
                target_pos = task.transform_target_to_world.translation()
                actual_pos = self._retargeter.configuration.data.xpos[self._retargeter.model.body(robot_name).id]
                self.last_diagnostics[f"{side}_foot_error_mm"] = float(np.linalg.norm(target_pos - actual_pos) * 1000.0)
        anchor_quat /= np.linalg.norm(anchor_quat)
        torso_quat /= np.linalg.norm(torso_quat)
        return joint_pos, anchor_quat, torso_pos, torso_quat, anchor_pos

    def convert(
        self,
        raw_window: SmplReferenceWindow | PicoReferenceWindow,
        *,
        reference_dt_s: float,
        max_new_frames: int | None = None,
    ) -> GmrMakerL01ReferenceWindow:
        raw_pico = isinstance(raw_window, PicoReferenceWindow)
        if raw_pico != (self.input_kind == "pico"):
            raise ValueError("GMR window type does not match the configured input_kind")
        window = validate_pico_window(raw_window) if raw_pico else validate_smpl_window(raw_window)
        if not np.isfinite(reference_dt_s) or reference_dt_s <= 0.0:
            raise ValueError("reference_dt_s must be positive and finite")
        if raw_pico and not np.isclose(reference_dt_s, 0.02):
            raise ValueError("raw PICO policy reference_dt_s must be 0.02")
        if max_new_frames is not None and (not raw_pico or max_new_frames < 1):
            raise ValueError("max_new_frames requires a positive raw PICO slice size")
        if self._source_id is None:
            self._source_id = window.source_id
        elif self._source_id != window.source_id:
            self.reset(window.source_id)
        elif self._last_retargeted_index is not None and int(window.frame_indices[-1]) < self._last_retargeted_index:
            # A complete seek can otherwise appear fully cached and silently
            # reuse results from the previous pass through the same frame ids.
            self.reset(window.source_id)

        uncached = []
        pending_indices: set[int] = set()
        for offset, raw_index in enumerate(window.frame_indices):
            index = int(raw_index)
            if index not in self._cache and index not in pending_indices:
                uncached.append((offset, index))
                pending_indices.add(index)
        if uncached and self._last_retargeted_index is not None and uncached[0][1] <= self._last_retargeted_index:
            # A seek/restart crossed behind the stateful GMR solver.  Recreate
            # it so results do not depend on the previously played trajectory.
            self.reset(window.source_id)
            uncached = []
            pending_indices.clear()
            for offset, raw_index in enumerate(window.frame_indices):
                index = int(raw_index)
                if index not in pending_indices:
                    uncached.append((offset, index))
                    pending_indices.add(index)

        solve_start = time.perf_counter()
        solve_cpu_start = time.thread_time()
        processed = uncached if max_new_frames is None else uncached[:max_new_frames]
        for offset, index in processed:
            if raw_pico:
                result = self._retarget_human_frame(index, pico_to_gmr_frame(window.body_poses[offset]))
            else:
                result = self._retarget_frame(
                    index,
                    window.term1_local[offset],
                    window.root_quat[offset],
                    window.smpl_pose[offset],
                    None if window.root_translation_w is None else window.root_translation_w[offset],
                )
            self._cache[index] = result
            self._last_retargeted_index = index
            while len(self._cache) > self.cache_frames:
                self._cache.popitem(last=False)
        if raw_pico:
            self.total_retargeted_frames += len(processed)
            self.last_diagnostics["new_frames"] = len(processed)
            self.last_diagnostics["solve_ms"] = (time.perf_counter() - solve_start) * 1000.0
            self.last_diagnostics["solve_cpu_ms"] = (time.thread_time() - solve_cpu_start) * 1000.0
            self.last_diagnostics["pending_frames"] = len(uncached) - len(processed)
        if len(processed) != len(uncached):
            raise GmrWindowPending()

        joint_pos = np.stack([self._cache[int(index)][0] for index in window.reference_indices], axis=0).astype(np.float32, copy=False)
        root_quat = np.stack([self._cache[int(index)][1] for index in window.reference_indices], axis=0).astype(np.float32, copy=False)
        joint_vel = np.gradient(joint_pos, float(reference_dt_s), axis=0, edge_order=1).astype(np.float32, copy=False)
        root_pos = root_pos_base = root_quat_base = None
        if raw_pico or window.root_translation_w is not None:
            base_index = int(window.reference_indices[0]) - 1
            if base_index not in self._cache:
                raise ValueError("translated GMR reference needs the preceding 50 Hz base frame")
            root_pos = np.stack(
                [self._cache[int(index)][4] for index in window.reference_indices],
                axis=0,
            ).astype(np.float32, copy=False)
            root_pos_base = self._cache[base_index][4].copy()
            root_quat_base = self._cache[base_index][1].copy()
        return GmrMakerL01ReferenceWindow(
            joint_pos=np.ascontiguousarray(joint_pos),
            joint_vel=np.ascontiguousarray(joint_vel),
            root_quat=np.ascontiguousarray(root_quat),
            frame_indices=window.reference_indices.copy(),
            source_id=window.source_id,
            root_pos=None if root_pos is None else np.ascontiguousarray(root_pos),
            root_pos_base=root_pos_base,
            root_quat_base=root_quat_base,
        )


__all__ = [
    "GmrMakerL01ReferenceWindow",
    "GmrMakerL01Retargeter",
    "SmplReferenceWindow",
    "PicoReferenceWindow",
    "GmrWindowPending",
    "validate_pico_window",
    "validate_smpl_window",
]
