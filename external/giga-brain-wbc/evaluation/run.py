"""Run WBC ONNX inference in a deterministic synchronous MuJoCo loop."""

from __future__ import annotations
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import mujoco
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from evaluation.simulation.environment import (
    environment_batch_metadata,
    environment_config_for_profile,
    save_environment_report,
)
from evaluation.simulation.fallen_initialization import G1_BENCHMARK_RESET_JOINT_POSITIONS
from evaluation.metrics.tracking import BENCHMARK_NAMES, evaluate
from evaluation.data_io.motion import EXPECTED_DOF_NAMES, MUJOCO_TO_WBC_POLICY, load_and_resample
from evaluation.simulation.motion_terrain import model_with_motion_terrain
from evaluation.metrics.summary import format_summary_lines, summarize_metrics
from evaluation.simulation.synchronous_mujoco import SynchronousMujocoSim
from evaluation.simulation.video import render_video

DEFAULT_DATA_ROOT = REPOSITORY_ROOT / "evaluation/data"
DEFAULT_MODEL = REPOSITORY_ROOT / "giga_brain_wbc/assets/g1/mjcf/benchmark_scene.xml"

CONTROL_DT = 0.02
HARDWARE_TO_POLICY = np.asarray([MUJOCO_TO_WBC_POLICY.index(index) for index in range(29)], dtype=np.int64)

DEFAULT_ANGLES = G1_BENCHMARK_RESET_JOINT_POSITIONS.copy()

# Policy observation terms in export (concatenation) order and their widths.
POLICY_OBSERVATION_DIMENSIONS = {
    "base_angular_velocity": 3,
    "body_linear_acceleration": 3,
    "body_joint_positions": 29,
    "body_joint_velocities": 29,
    "last_actions": 29,
    "gravity_dir": 3,
    "token_state": 64,
}
POLICY_OBSERVATION_ORDER = tuple(POLICY_OBSERVATION_DIMENSIONS)
DEFAULT_OBSERVATIONS_CONFIG = REPOSITORY_ROOT / "deploy/unitree_g1/config/observations.yaml"


ENCODER_ONNX_SUFFIX = "_encoder.onnx"
DECODER_ONNX_SUFFIX = "_decoder.onnx"


def _policy_pair_for_prefix(prefix: Path) -> tuple[Path, Path]:
    """Return the ONNX pair for an exported prefix or one of its files."""
    name = prefix.name
    for suffix in (ENCODER_ONNX_SUFFIX, DECODER_ONNX_SUFFIX):
        if name.endswith(suffix):
            prefix = prefix.with_name(name[: -len(suffix)])
            break
    return Path(f"{prefix}{ENCODER_ONNX_SUFFIX}"), Path(f"{prefix}{DECODER_ONNX_SUFFIX}")


def _policy_pairs_in_directory(directory: Path) -> list[tuple[Path, Path]]:
    pairs = []
    for encoder in sorted(directory.glob(f"*{ENCODER_ONNX_SUFFIX}")):
        decoder = encoder.with_name(encoder.name[: -len(ENCODER_ONNX_SUFFIX)] + DECODER_ONNX_SUFFIX)
        if decoder.is_file():
            pairs.append((encoder, decoder))
    return pairs


def _resolve_policy_directory(directory: Path) -> tuple[Path, Path]:
    # Prefer the canonical export layout, then accept a legacy flat directory.
    candidates = (directory / "exported", directory)
    for candidate in candidates:
        if not candidate.is_dir():
            continue
        released = candidate / "policy_encoder.onnx", candidate / "policy_decoder.onnx"
        if all(path.is_file() for path in released):
            return released
        pairs = _policy_pairs_in_directory(candidate)
        if len(pairs) == 1:
            return pairs[0]
        if len(pairs) > 1:
            prefixes = ", ".join(encoder.name[: -len(ENCODER_ONNX_SUFFIX)] for encoder, _ in pairs)
            raise ValueError(
                f"Multiple exported policies found in {candidate}: {prefixes}. "
                "Pass one export prefix explicitly, for example "
                f"{candidate / pairs[0][0].name[: -len(ENCODER_ONNX_SUFFIX)]}."
            )
    raise FileNotFoundError(
        f"No policy ONNX pair found in {directory / 'exported'} or {directory}; expected "
        f"policy_encoder.onnx/policy_decoder.onnx or <prefix>_encoder.onnx/<prefix>_decoder.onnx."
    )


def resolve_policy_files(checkpoint: Path) -> tuple[Path, Path]:
    """Resolve a policy directory, export prefix, or either ONNX file.

    Accepted forms:

    * a released stage or run directory containing an ``exported/``
      subdirectory;
    * a directory containing ``policy_encoder.onnx`` and
      ``policy_decoder.onnx`` directly;
    * an ``exported/`` directory or a single export prefix such as
      ``.../exported/model_step_XXXXXX``;
    * either ``*_encoder.onnx`` or ``*_decoder.onnx`` file from that pair.

    Evaluation only consumes ONNX files; ``checkpoint.pt`` and
    ``model_config.yaml`` are not required.
    """
    checkpoint = checkpoint.expanduser()
    if checkpoint.is_dir():
        return _resolve_policy_directory(checkpoint)
    if checkpoint.suffix in {".pt", ".pth"}:
        raise ValueError(
            f"Evaluation loads ONNX policies, not PyTorch checkpoints: {checkpoint}. "
            "Export the checkpoint first and pass the export prefix or directory."
        )
    if checkpoint.suffix == ".onnx" and not checkpoint.name.endswith(
        (ENCODER_ONNX_SUFFIX, DECODER_ONNX_SUFFIX)
    ):
        raise ValueError(
            f"Cannot infer the encoder/decoder pair from {checkpoint}. "
            "Pass a policy directory or an export prefix such as .../exported/model_step_XXXXXX."
        )
    return _policy_pair_for_prefix(checkpoint)

ARMATURE_5020 = 0.003609725
ARMATURE_7520_14 = 0.010177520
ARMATURE_7520_22 = 0.025101925
ARMATURE_4010 = 0.00425
NATURAL_FREQUENCY = 10.0 * 2.0 * np.pi
DAMPING_RATIO = 2.0


def _stiffness(armature: float) -> float:
    return armature * NATURAL_FREQUENCY**2


def _damping(armature: float) -> float:
    return 2.0 * DAMPING_RATIO * armature * NATURAL_FREQUENCY


STIFFNESS_5020 = _stiffness(ARMATURE_5020)
STIFFNESS_7520_14 = _stiffness(ARMATURE_7520_14)
STIFFNESS_7520_22 = _stiffness(ARMATURE_7520_22)
STIFFNESS_4010 = _stiffness(ARMATURE_4010)
DAMPING_5020 = _damping(ARMATURE_5020)
DAMPING_7520_14 = _damping(ARMATURE_7520_14)
DAMPING_7520_22 = _damping(ARMATURE_7520_22)
DAMPING_4010 = _damping(ARMATURE_4010)

KPS = np.asarray(
    [
        STIFFNESS_7520_22,
        STIFFNESS_7520_22,
        STIFFNESS_7520_14,
        STIFFNESS_7520_22,
        2 * STIFFNESS_5020,
        2 * STIFFNESS_5020,
        STIFFNESS_7520_22,
        STIFFNESS_7520_22,
        STIFFNESS_7520_14,
        STIFFNESS_7520_22,
        2 * STIFFNESS_5020,
        2 * STIFFNESS_5020,
        STIFFNESS_7520_14,
        2 * STIFFNESS_5020,
        2 * STIFFNESS_5020,
        STIFFNESS_5020,
        STIFFNESS_5020,
        STIFFNESS_5020,
        STIFFNESS_5020,
        STIFFNESS_5020,
        STIFFNESS_4010,
        STIFFNESS_4010,
        STIFFNESS_5020,
        STIFFNESS_5020,
        STIFFNESS_5020,
        STIFFNESS_5020,
        STIFFNESS_5020,
        STIFFNESS_4010,
        STIFFNESS_4010,
    ],
    dtype=np.float64,
)
KDS = np.asarray(
    [
        DAMPING_7520_22,
        DAMPING_7520_22,
        DAMPING_7520_14,
        DAMPING_7520_22,
        2 * DAMPING_5020,
        2 * DAMPING_5020,
        DAMPING_7520_22,
        DAMPING_7520_22,
        DAMPING_7520_14,
        DAMPING_7520_22,
        2 * DAMPING_5020,
        2 * DAMPING_5020,
        DAMPING_7520_14,
        2 * DAMPING_5020,
        2 * DAMPING_5020,
        DAMPING_5020,
        DAMPING_5020,
        DAMPING_5020,
        DAMPING_5020,
        DAMPING_5020,
        DAMPING_4010,
        DAMPING_4010,
        DAMPING_5020,
        DAMPING_5020,
        DAMPING_5020,
        DAMPING_5020,
        DAMPING_5020,
        DAMPING_4010,
        DAMPING_4010,
    ],
    dtype=np.float64,
)
ACTION_SCALE = 0.25 * np.asarray(
    [
        139 / STIFFNESS_7520_22,
        139 / STIFFNESS_7520_22,
        88 / STIFFNESS_7520_14,
        139 / STIFFNESS_7520_22,
        25 / STIFFNESS_5020,
        25 / STIFFNESS_5020,
        139 / STIFFNESS_7520_22,
        139 / STIFFNESS_7520_22,
        88 / STIFFNESS_7520_14,
        139 / STIFFNESS_7520_22,
        25 / STIFFNESS_5020,
        25 / STIFFNESS_5020,
        88 / STIFFNESS_7520_14,
        25 / STIFFNESS_5020,
        25 / STIFFNESS_5020,
        25 / STIFFNESS_5020,
        25 / STIFFNESS_5020,
        25 / STIFFNESS_5020,
        25 / STIFFNESS_5020,
        25 / STIFFNESS_5020,
        5 / STIFFNESS_4010,
        5 / STIFFNESS_4010,
        25 / STIFFNESS_5020,
        25 / STIFFNESS_5020,
        25 / STIFFNESS_5020,
        25 / STIFFNESS_5020,
        25 / STIFFNESS_5020,
        5 / STIFFNESS_4010,
        5 / STIFFNESS_4010,
    ],
    dtype=np.float64,
)
TORQUE_LIMITS = np.asarray(
    [
        139,
        139,
        88,
        139,
        50,
        50,
        139,
        139,
        88,
        139,
        50,
        50,
        88,
        50,
        50,
        25,
        25,
        25,
        25,
        25,
        5,
        5,
        25,
        25,
        25,
        25,
        25,
        5,
        5,
    ],
    dtype=np.float64,
)


def _rotation(quaternion_wxyz: np.ndarray) -> Rotation:
    quaternion = np.asarray(quaternion_wxyz, dtype=np.float64)
    quaternion /= np.linalg.norm(quaternion)
    return Rotation.from_quat(quaternion[[1, 2, 3, 0]])


def _future_indices(frame: int, frame_count: int) -> np.ndarray:
    return np.minimum(frame + np.arange(10), frame_count - 1)


def _encoder_input(
    frame: int,
    motion: dict,
    robot_qpos: np.ndarray,
) -> np.ndarray:
    future = _future_indices(frame, len(motion["joint_pos"]))
    joint_pos = motion["joint_pos"][future][:, MUJOCO_TO_WBC_POLICY]
    robot_rotation = _rotation(robot_qpos[3:7])

    root_rotation_robot = []
    reference_gravity = []
    for index in future:
        reference_rotation = _rotation(motion["body_quat"][index])
        relative_matrix = (robot_rotation.inv() * reference_rotation).as_matrix()
        root_rotation_robot.append(relative_matrix[:, :2].reshape(-1))
        reference_gravity.append(reference_rotation.inv().apply([0.0, 0.0, -1.0]))

    base_frame = max(frame - 1, 0)
    base_position = motion["body_pos"][base_frame]
    base_rotation = _rotation(motion["body_quat"][base_frame])
    root_pos_reference = base_rotation.inv().apply(motion["body_pos"][future] - base_position)

    aligned_reference_position = motion["body_pos"][future].copy()
    aligned_reference_position[:, :2] -= motion["body_pos"][0, :2]
    root_pos_robot = robot_rotation.inv().apply(aligned_reference_position - robot_qpos[:3])

    encoder_input = np.concatenate(
        [
            np.asarray([1, 0, 0, 0]),
            joint_pos.reshape(-1),
            np.asarray(root_rotation_robot).reshape(-1),
            root_pos_reference.reshape(-1),
            root_pos_robot.reshape(-1),
            np.asarray(reference_gravity).reshape(-1),
        ]
    ).astype(np.float32)
    if encoder_input.shape != (444,):
        raise RuntimeError(f"Unexpected encoder input shape: {encoder_input.shape}")
    return encoder_input[None]


def _specific_force(data: mujoco.MjData, gravity: np.ndarray) -> np.ndarray:
    world_specific_force = data.qacc[:3] - gravity
    return _rotation(data.qpos[3:7]).inv().apply(world_specific_force)


def observations_dimension(observations: tuple[str, ...]) -> int:
    return sum(POLICY_OBSERVATION_DIMENSIONS[name] for name in observations)


def load_policy_observations(path: Path) -> tuple[str, ...]:
    """Read the enabled policy terms from an observations YAML."""
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise ValueError(f"Cannot read observation config {path}: {error}") from error
    entries = config.get("observations") if isinstance(config, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{path} does not contain an 'observations' list")
    enabled = []
    for entry in entries:
        if not isinstance(entry, dict) or "name" not in entry:
            raise ValueError(f"Invalid observation entry in {path}: {entry!r}")
        if not entry.get("enabled", True):
            continue
        name = str(entry["name"])
        if name not in POLICY_OBSERVATION_DIMENSIONS:
            raise ValueError(
                f"Unsupported policy observation '{name}' in {path}; supported terms: "
                + ", ".join(POLICY_OBSERVATION_ORDER)
            )
        enabled.append(name)
    export_order = [name for name in POLICY_OBSERVATION_ORDER if name in enabled]
    if export_order != enabled:
        raise ValueError(
            f"{path} reorders policy observations; expected export order: " + ", ".join(export_order)
        )
    return tuple(enabled)


def resolve_policy_observations(
    decoder_dimension: int,
    observation_config: Path,
) -> tuple[str, ...]:
    """Load the policy terms and validate them against the decoder width."""
    observations = load_policy_observations(observation_config)
    configured = observations_dimension(observations)
    if configured != decoder_dimension:
        raise ValueError(
            "Observation config does not match the decoder: configured dimension "
            f"{configured}, decoder expects {decoder_dimension} ({observation_config})"
        )
    return observations


def decoder_observation_dimension(decoder_path: Path) -> int:
    """Read the fixed obs_dict width from a decoder ONNX file."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(decoder_path), sess_options=options, providers=["CPUExecutionProvider"])
    inputs = {item.name: item for item in session.get_inputs()}
    if "obs_dict" not in inputs:
        raise ValueError(f"{decoder_path} has no 'obs_dict' input")
    shape = inputs["obs_dict"].shape
    if len(shape) != 2 or not isinstance(shape[1], int):
        raise ValueError(f"Cannot determine the observation dimension from {decoder_path}: {shape}")
    return int(shape[1])


def _policy_input(
    data: mujoco.MjData,
    qpos_ids: np.ndarray,
    dof_ids: np.ndarray,
    last_action: np.ndarray,
    token: np.ndarray,
    gravity_vector: np.ndarray,
    observations: tuple[str, ...],
) -> np.ndarray:
    joint_pos = (data.qpos[qpos_ids] - DEFAULT_ANGLES)[MUJOCO_TO_WBC_POLICY]
    joint_vel = data.qvel[dof_ids][MUJOCO_TO_WBC_POLICY]
    gravity = _rotation(data.qpos[3:7]).inv().apply([0.0, 0.0, -1.0])
    terms = {
        "base_angular_velocity": data.qvel[3:6],
        "body_linear_acceleration": _specific_force(data, gravity_vector),
        "body_joint_positions": joint_pos,
        "body_joint_velocities": joint_vel,
        "last_actions": last_action,
        "gravity_dir": gravity,
        "token_state": token.reshape(-1),
    }
    policy_input = np.concatenate([terms[name] for name in observations]).astype(np.float32)
    expected = observations_dimension(observations)
    if policy_input.shape != (expected,):
        raise RuntimeError(f"Unexpected policy input shape: {policy_input.shape} (expected {expected})")
    return policy_input[None]


def _providers(use_gpu: bool) -> list[str]:
    import onnxruntime as ort

    available = ort.get_available_providers()
    if use_gpu and "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def run_sync(
    source: Path,
    checkpoint: Path,
    model_path: Path,
    output_dir: Path,
    quaternion_format: str,
    record_video: bool,
    video_fps: int,
    video_width: int,
    video_height: int,
    terrain_root: Path | None = None,
    use_gpu: bool = False,
    environment_profile: str = "tracking",
    environment_seed: int = 0,
    disturbance: bool = True,
    fallen_init_ratio: float = 0.0,
    benchmark: str = "standard",
    policy_observations: tuple[str, ...] | None = None,
) -> dict:
    import onnxruntime as ort

    encoder_path, decoder_path = resolve_policy_files(checkpoint)
    for path in (source, model_path, encoder_path, decoder_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    if policy_observations is None:
        policy_observations = resolve_policy_observations(
            decoder_observation_dimension(decoder_path), DEFAULT_OBSERVATIONS_CONFIG
        )

    motion = load_and_resample(source, 50.0, quaternion_format)
    init_model, terrain_sidecar, terrain_geoms = model_with_motion_terrain(model_path, terrain_root, source)
    joint_ids = np.asarray([init_model.joint(name).id for name in EXPECTED_DOF_NAMES])
    qpos_ids = init_model.jnt_qposadr[joint_ids]
    dof_ids = init_model.jnt_dofadr[joint_ids]
    init_qpos = init_model.qpos0.copy()
    init_qpos[:3] = motion["body_pos"][0]
    if not terrain_geoms:
        init_qpos[:2] = 0.0
    init_qpos[3:7] = motion["body_quat"][0]
    init_qpos[qpos_ids] = motion["joint_pos"][0]
    simulator = SynchronousMujocoSim(
        model_path,
        init_qpos,
        KPS,
        KDS,
        TORQUE_LIMITS,
        ctrl_dt=CONTROL_DT,
        model=init_model,
        environment_config=environment_config_for_profile(
            environment_profile,
            environment_seed,
            terrain_motion=bool(terrain_geoms),
            disturbance_enabled=disturbance,
            fallen_init_ratio=fallen_init_ratio,
        ),
        reset_joint_positions=G1_BENCHMARK_RESET_JOINT_POSITIONS,
    )
    fallen_initialization = simulator.fallen_initialization
    model = simulator.mj_model
    state = simulator.reset(simulator.init_state())
    data = state.mj_data

    providers = _providers(use_gpu)
    # These small batch-one models run faster without competing spinning pools.
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    encoder = ort.InferenceSession(str(encoder_path), sess_options=options, providers=providers)
    decoder = ort.InferenceSession(str(decoder_path), sess_options=options, providers=providers)
    decoder_output_indices = {output.name: index for index, output in enumerate(decoder.get_outputs())}
    required_output_names = {
        "action",
        "present_key_values",
        "present_cache_valid",
        "present_abs_position",
    }
    missing_output_names = sorted(required_output_names - decoder_output_indices.keys())
    if missing_output_names:
        raise RuntimeError("Decoder is missing required outputs: " + ", ".join(missing_output_names))
    past_key_values = np.zeros((6, 2, 1, 4, 32, 64), dtype=np.float32)
    cache_valid = np.zeros((1, 32), dtype=np.float32)
    abs_position = np.zeros(1, dtype=np.float32)
    last_action = np.zeros(29, dtype=np.float64)
    qpos_log = []
    qvel_log = []
    action_log = []
    reference_qpos_log = [] if record_video else None
    for frame in range(len(motion["joint_pos"])):
        qpos_log.append(data.qpos.copy())
        qvel_log.append(data.qvel.copy())
        if reference_qpos_log is not None:
            reference_qpos = init_model.qpos0.copy()
            # Keep the reference in its own global frame; the video must not
            # re-root it onto the robot or shift its trajectory to the origin.
            reference_qpos[:3] = motion["body_pos"][frame]
            reference_qpos[3:7] = motion["body_quat"][frame]
            reference_qpos[qpos_ids] = motion["joint_pos"][frame]
            reference_qpos_log.append(reference_qpos)
        encoder_input = _encoder_input(frame, motion, data.qpos)
        token = encoder.run(None, {"obs_dict": encoder_input})[0][0].astype(np.float32)
        policy_token = token[None]
        policy_input = _policy_input(
            data, qpos_ids, dof_ids, last_action, policy_token, model.opt.gravity, policy_observations
        )
        outputs = decoder.run(
            None,
            {
                "obs_dict": policy_input,
                "past_key_values": past_key_values,
                "cache_valid": cache_valid,
                "abs_position": abs_position,
            },
        )
        action = outputs[decoder_output_indices["action"]][0].astype(np.float64)
        action_log.append(action.copy())
        past_key_values = outputs[decoder_output_indices["present_key_values"]]
        cache_valid = outputs[decoder_output_indices["present_cache_valid"]]
        abs_position = outputs[decoder_output_indices["present_abs_position"]]

        target = DEFAULT_ANGLES + action[HARDWARE_TO_POLICY] * ACTION_SCALE
        state = simulator.step(state, target)
        data = state.mj_data
        last_action = action

    output_dir.mkdir(parents=True, exist_ok=True)
    sim_log = output_dir / "sim_state.npz"
    sim_log_data = dict(
        qpos=np.asarray(qpos_log),
        qvel=np.asarray(qvel_log),
        action=np.asarray(action_log),
        sim_time=np.arange(len(qpos_log)) * CONTROL_DT,
        monotonic_time=np.arange(len(qpos_log)) * CONTROL_DT,
        fallen_init_applied=fallen_initialization.applied,
        fallen_init_pose=fallen_initialization.pose or "",
    )
    if reference_qpos_log is not None:
        sim_log_data["reference_qpos"] = np.asarray(reference_qpos_log)
    np.savez_compressed(sim_log, **sim_log_data)
    result = evaluate(
        sim_log,
        source,
        model_path,
        target_fps=50.0,
        quaternion_format=quaternion_format,
        align_failure_to_first_frame=not fallen_initialization.applied,
        benchmark=benchmark,
    )
    result.update(
        {
            "benchmark": benchmark,
            "simulation_mode": "synchronous",
            "sim_dt": simulator.sim_dt,
            "control_dt": CONTROL_DT,
            "substeps_per_action": simulator.num_sim_substeps,
            "environment": save_environment_report(output_dir, simulator.environment_report()),
            "encoder_mask": 1,
            "policy_observations": list(policy_observations),
            "policy_observation_dim": observations_dimension(policy_observations),
            "terrain_sidecar": str(terrain_sidecar) if terrain_sidecar else None,
            "terrain_num_geometries": len(terrain_geoms),
            "fallen_initialization": fallen_initialization.as_dict(),
        }
    )
    if record_video:
        video_path = output_dir / "video.mp4"
        render_video(
            sim_log,
            model_path,
            video_path,
            video_fps,
            video_width,
            video_height,
            model=simulator.mj_model,
        )
        result["video"] = str(video_path)
    (output_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=BENCHMARK_NAMES)
    parser.add_argument("--source", type=Path, help="Override the preset motion directory or select one NPZ")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help=(
            "Policy directory, export prefix, run directory with exported/, or either "
            "encoder/decoder ONNX file"
        ),
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--terrain-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--quaternion-format", choices=("wxyz", "xyzw"), default="wxyz")
    parser.add_argument("--record-video", action="store_true")
    parser.add_argument("--video-fps", type=int, default=50)
    parser.add_argument("--video-width", type=int, default=640)
    parser.add_argument("--video-height", type=int, default=480)
    parser.add_argument("--use-gpu", action="store_true", help="Use ONNX Runtime CUDA (default: CPU)")
    parser.add_argument(
        "--obs-config",
        type=Path,
        default=DEFAULT_OBSERVATIONS_CONFIG,
        help=(
            "Observations YAML selecting the policy observation terms "
            "(default: deploy/unitree_g1/config/observations.yaml)"
        ),
    )
    parser.add_argument("--limit", type=int, help="Evaluate only the first N sorted motions")
    parser.add_argument("--environment-seed", type=int, default=0, help="Base random seed (default: 0)")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.environment_seed < 0:
        parser.error("--environment-seed must be nonnegative")
    if args.benchmark != "terrain" and args.terrain_root is not None:
        parser.error("--terrain-root is only valid for the terrain benchmark")
    data_root = args.data_root.expanduser().resolve()
    default_source = data_root / ("terrain/robot" if args.benchmark == "terrain" else "standard")
    source = (args.source or default_source).expanduser().resolve()
    checkpoint = args.checkpoint.expanduser().resolve()
    terrain_root = args.terrain_root
    if args.benchmark == "terrain" and terrain_root is None:
        terrain_root = data_root / "terrain/terrain"
    if terrain_root is not None:
        terrain_root = terrain_root.expanduser().resolve()
        if not terrain_root.is_dir():
            parser.error(f"Missing terrain directory: {terrain_root}")
    files = [source] if source.is_file() else sorted(source.rglob("*.npz"))
    if args.limit is not None:
        files = files[: args.limit]
    if not files:
        parser.error(f"No NPZ clips found under {source}")
    try:
        encoder_path, decoder_path = resolve_policy_files(checkpoint)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    for required in (args.model, encoder_path, decoder_path):
        if not required.expanduser().is_file():
            parser.error(f"Missing file: {required}")
    obs_config = args.obs_config.expanduser().resolve()
    try:
        policy_observations = resolve_policy_observations(
            decoder_observation_dimension(decoder_path), obs_config
        )
    except ValueError as error:
        parser.error(str(error))
    print(
        "Policy observations: "
        + ", ".join(policy_observations)
        + f" ({observations_dimension(policy_observations)})"
        + f" [config: {obs_config}]",
        flush=True,
    )
    output_root = args.output_root or REPOSITORY_ROOT / "evaluation/results" / args.benchmark
    run_root = output_root.expanduser().resolve() / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    results = []
    fallen_init_ratio = 1.0 if args.benchmark == "fall" else 0.0
    for index, file_path in enumerate(files, 1):
        output_dir = run_root / f"{index:04d}_{file_path.stem}"
        print(f"[{index}/{len(files)}] {file_path.name}", flush=True)
        result = run_sync(
            file_path,
            checkpoint,
            args.model.expanduser().resolve(),
            output_dir,
            args.quaternion_format,
            args.record_video,
            args.video_fps,
            args.video_width,
            args.video_height,
            terrain_root=terrain_root,
            use_gpu=args.use_gpu,
            environment_profile="tracking",
            environment_seed=args.environment_seed + index - 1,
            disturbance=True,
            fallen_init_ratio=fallen_init_ratio,
            benchmark=args.benchmark,
            policy_observations=policy_observations,
        )
        results.append(result)
        print(f"  Success: {result['success']} | MPKPE: {result['mpkpe_mm']:.3f} mm", flush=True)
    summary = summarize_metrics(results)
    report = {
        "benchmark": args.benchmark,
        "summary": summary,
        "motions": results,
        "checkpoint": str(checkpoint),
        "model": str(args.model.expanduser().resolve()),
        "encoder_mask": 1,
        "policy_observations": list(policy_observations),
        "policy_observation_dim": observations_dimension(policy_observations),
        "policy_observations_config": str(obs_config),
        "terrain_root": str(terrain_root) if terrain_root else None,
        "environment": environment_batch_metadata(
            "tracking",
            args.environment_seed,
            disturbance_enabled=True,
            fallen_init_ratio=fallen_init_ratio,
            terrain_motion=bool(terrain_root),
        ),
    }
    (run_root / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = format_summary_lines(summary)
    (run_root / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"Results: {run_root}")


if __name__ == "__main__":
    main()
