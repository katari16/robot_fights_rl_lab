#!/usr/bin/env python3
"""Convert retargeted G1 motion PKLs to synchronous benchmark NPZs.

The source motion-lib format stores the floating pelvis translation, an XYZW
pelvis quaternion, and 29 G1 joint positions.  The synchronous benchmark also
needs global poses for every G1 body, so this converter reconstructs them with
MuJoCo forward kinematics using the same model passed to the benchmark.

One or more PKL files or directories may be supplied.  Directory inputs are
searched recursively.  Each motion sequence is written as ``<name>.npz``.
"""

from __future__ import annotations
import argparse
import pickle
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

REQUIRED_FIELDS = ("root_trans_offset", "root_rot", "dof")

from evaluation.data_io.motion import EXPECTED_DOF_NAMES as DOF_NAMES


def load_pkl(path: Path) -> Any:
    """Load a trusted joblib or regular pickle file."""
    joblib_error: Exception | None = None
    try:
        import joblib

        return joblib.load(path)
    except Exception as error:  # noqa: BLE001
        joblib_error = error

    try:
        with path.open("rb") as file:
            return pickle.load(file)
    except Exception as pickle_error:
        raise RuntimeError(f"could not load {path} with joblib ({joblib_error}) or pickle ({pickle_error})") from pickle_error


def is_sequence(value: Any) -> bool:
    return isinstance(value, Mapping) and all(field in value for field in REQUIRED_FIELDS)


def extract_sequences(data: Any, input_stem: str) -> dict[str, Mapping[str, Any]]:
    """Accept a sequence dict or an outer ``{name: sequence}`` mapping."""
    if is_sequence(data):
        return {input_stem: data}
    if not isinstance(data, Mapping):
        raise ValueError("top-level PKL value must be a motion sequence or sequence mapping")

    sequences = {str(name): value for name, value in data.items() if is_sequence(value)}
    if not sequences:
        raise ValueError("no motion sequences found; each sequence needs " + ", ".join(REQUIRED_FIELDS))
    return sequences


def finite_array(value: Any, field: str, width: int) -> np.ndarray:
    """Return a finite ``(T, width)`` float64 array."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != width:
        raise ValueError(f"{field}: expected shape (T, {width}), got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{field} contains NaN or infinite values")
    return array


def validate_sequence(
    name: str,
    sequence: Mapping[str, Any],
    normalize_xy: bool,
) -> dict[str, np.ndarray | float]:
    root_pos = finite_array(sequence["root_trans_offset"], f"{name}.root_trans_offset", 3)
    root_quat_xyzw = finite_array(sequence["root_rot"], f"{name}.root_rot", 4)
    dof = finite_array(sequence["dof"], f"{name}.dof", len(DOF_NAMES))
    if not (len(root_pos) == len(root_quat_xyzw) == len(dof)) or len(dof) < 2:
        raise ValueError(f"{name}: root and DOF arrays must have matching T >= 2")

    fps = float(sequence.get("fps", 0.0))
    if not np.isfinite(fps) or fps <= 0.0:
        raise ValueError(f"{name}: fps must be finite and positive")

    norms = np.linalg.norm(root_quat_xyzw, axis=1)
    if np.any(norms < 1e-8):
        frame = int(np.flatnonzero(norms < 1e-8)[0])
        raise ValueError(f"{name}: zero-length root quaternion at frame {frame}")
    root_quat_xyzw = root_quat_xyzw / norms[:, None]

    root_pos = root_pos.copy()
    source_xy_offset = root_pos[0, :2].copy()
    if normalize_xy:
        root_pos[:, :2] -= source_xy_offset

    return {
        "root_pos": root_pos,
        "root_quat_xyzw": root_quat_xyzw,
        "dof": dof,
        "fps": fps,
        "source_xy_offset": source_xy_offset,
    }


def validate_model(model: mujoco.MjModel) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Validate the G1 model and return joint/body indexing information."""
    if model.nq != 36 or model.nv != 35:
        raise ValueError(f"expected a floating-base 29-DOF model (nq=36, nv=35), got nq={model.nq}, nv={model.nv}")

    joint_ids = []
    for name in DOF_NAMES:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint_id < 0:
            raise ValueError(f"model is missing G1 joint {name!r}")
        joint_ids.append(joint_id)
    qpos_ids = model.jnt_qposadr[np.asarray(joint_ids, dtype=np.int64)]

    body_ids = np.arange(1, model.nbody, dtype=np.int64)
    body_names = [model.body(int(body_id)).name for body_id in body_ids]
    if not body_names or body_names[0] != "pelvis":
        raise ValueError("model body order must start with the floating pelvis")
    return qpos_ids, body_names, body_ids


def body_kinematics(
    model: mujoco.MjModel,
    qpos_ids: np.ndarray,
    body_ids: np.ndarray,
    motion: Mapping[str, np.ndarray | float],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute global body positions and WXYZ rotations for every frame."""
    root_pos = np.asarray(motion["root_pos"])
    root_quat_xyzw = np.asarray(motion["root_quat_xyzw"])
    dof = np.asarray(motion["dof"])
    body_pos = np.empty((len(dof), len(body_ids), 3), dtype=np.float64)
    body_quat = np.empty((len(dof), len(body_ids), 4), dtype=np.float64)
    data = mujoco.MjData(model)

    for frame in range(len(dof)):
        data.qpos[:] = model.qpos0
        data.qpos[:3] = root_pos[frame]
        data.qpos[3:7] = root_quat_xyzw[frame, [3, 0, 1, 2]]
        data.qpos[qpos_ids] = dof[frame]
        mujoco.mj_forward(model, data)
        body_pos[frame] = data.xpos[body_ids]
        body_quat[frame] = data.xquat[body_ids]
    return body_pos, body_quat


def linear_velocity(values: np.ndarray, fps: float) -> np.ndarray:
    return np.gradient(values, 1.0 / fps, axis=0, edge_order=1)


def angular_velocity(quaternion_wxyz: np.ndarray, fps: float) -> np.ndarray:
    """Estimate world-frame angular velocity from WXYZ orientations."""
    shape = quaternion_wxyz.shape
    rotations = Rotation.from_quat(quaternion_wxyz[..., [1, 2, 3, 0]].reshape(-1, 4)).as_quat().reshape(shape)
    current = Rotation.from_quat(rotations[1:].reshape(-1, 4))
    previous = Rotation.from_quat(rotations[:-1].reshape(-1, 4))
    intervals = (current * previous.inv()).as_rotvec().reshape(shape[0] - 1, shape[1], 3) * fps
    velocity = np.empty(shape[:-1] + (3,), dtype=np.float64)
    velocity[0] = intervals[0]
    velocity[-1] = intervals[-1]
    velocity[1:-1] = 0.5 * (intervals[:-1] + intervals[1:])
    return velocity


def write_sequence(
    output: Path,
    source: Path,
    name: str,
    sequence: Mapping[str, Any],
    model: mujoco.MjModel,
    qpos_ids: np.ndarray,
    body_names: list[str],
    body_ids: np.ndarray,
    normalize_xy: bool,
) -> tuple[int, float]:
    motion = validate_sequence(name, sequence, normalize_xy)
    body_pos, body_quat = body_kinematics(model, qpos_ids, body_ids, motion)
    dof = np.asarray(motion["dof"])
    fps = float(motion["fps"])

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("wb") as file:
        np.savez_compressed(
            file,
            fps=np.asarray([fps], dtype=np.float32),
            dof_names=np.asarray(DOF_NAMES),
            body_names=np.asarray(body_names),
            dof_positions=dof.astype(np.float32),
            dof_velocities=linear_velocity(dof, fps).astype(np.float32),
            body_positions=body_pos.astype(np.float32),
            body_rotations=body_quat.astype(np.float32),
            body_linear_velocities=linear_velocity(body_pos, fps).astype(np.float32),
            body_angular_velocities=angular_velocity(body_quat, fps).astype(np.float32),
            source_pkl=np.asarray(str(source)),
            source_xy_offset=np.asarray(motion["source_xy_offset"], dtype=np.float32),
            xy_normalized=np.asarray(normalize_xy),
            quaternion_format=np.asarray("wxyz"),
        )
    temporary.replace(output)
    return len(dof), fps


def discover_inputs(inputs: list[Path]) -> list[Path]:
    files: list[Path] = []
    for value in inputs:
        path = value.expanduser().resolve()
        if path.is_file():
            if path.suffix.lower() != ".pkl":
                raise ValueError(f"input file must have a .pkl extension: {path}")
            files.append(path)
        elif path.is_dir():
            files.extend(sorted(path.rglob("*.pkl")))
        else:
            raise FileNotFoundError(path)
    unique_files = list(dict.fromkeys(files))
    if not unique_files:
        raise ValueError("no PKL files found")
    return unique_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="Input PKL file(s) or directories")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--keep-world-xy",
        action="store_true",
        help="Keep the source's arbitrary initial world XY instead of starting at XY=0",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        inputs = discover_inputs(args.inputs)
        output_dir = args.output_dir.expanduser().resolve()
        model_path = args.model.expanduser().resolve()
        if not model_path.is_file():
            raise FileNotFoundError(model_path)
        model = mujoco.MjModel.from_xml_path(str(model_path))
        qpos_ids, body_names, body_ids = validate_model(model)

        planned: list[tuple[Path, str, Mapping[str, Any], Path]] = []
        destinations: set[Path] = set()
        for source in inputs:
            sequences = extract_sequences(load_pkl(source), source.stem)
            for name, sequence in sequences.items():
                if not name or Path(name).name != name:
                    raise ValueError(f"invalid motion sequence name: {name!r}")
                output = output_dir / f"{name}.npz"
                if output in destinations:
                    raise ValueError(f"multiple inputs would write {output}")
                if output.exists() and not args.overwrite:
                    raise FileExistsError(f"{output} exists; pass --overwrite to replace it")
                destinations.add(output)
                planned.append((source, name, sequence, output))

        for index, (source, name, sequence, output) in enumerate(planned, 1):
            frames, fps = write_sequence(
                output,
                source,
                name,
                sequence,
                model,
                qpos_ids,
                body_names,
                body_ids,
                normalize_xy=not args.keep_world_xy,
            )
            duration = (frames - 1) / fps
            print(f"[{index}/{len(planned)}] {name}: {frames} frames @ {fps:g} Hz ({duration:.3f} s) -> {output}")
        return 0
    except (FileNotFoundError, FileExistsError, RuntimeError, ValueError) as error:
        print(f"ERROR: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
