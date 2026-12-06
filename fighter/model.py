"""GigaBrain's benchmark G1 dynamics in the rectangular RSL arena."""

from dataclasses import replace
from functools import lru_cache
from pathlib import Path
import hashlib
import json

import mujoco
import numpy as np
from evaluation.run import DEFAULT_MODEL, KPS, KDS, TORQUE_LIMITS
from evaluation.simulation.environment import (
    BenchmarkEnvironment,
    environment_config_for_profile,
)
from simulation.arena import make_spec


ROBOT_MODELS = ("benchmark", "boxing", "boxing_cad", "boxing_agile")


@lru_cache(maxsize=4)
def build_spec(robot_model="benchmark"):
    if robot_model not in ROBOT_MODELS:
        raise ValueError("Unknown robot model")
    spec = make_spec(include_robots=False)
    floor = spec.geom("mat")
    floor.name = "floor"
    floor.contype = floor.conaffinity = 0
    for geom in spec.geoms:
        if geom.name != "floor" and (geom.contype or geom.conaffinity):
            geom.contype, geom.conaffinity = 8, 6
    for i in range(2):
        robot = mujoco.MjSpec.from_file(str(DEFAULT_MODEL))
        robot.assets = {
            str(p.resolve()): p.read_bytes()
            for p in (DEFAULT_MODEL.parent.parent / "meshes").glob("*")
            if p.is_file()
        }
        for light in list(robot.lights):
            robot.delete(light)
        robot.material("silver").rgba = (
            [0.52, 0.68, 0.65, 1] if i == 0 else [0.64, 0.57, 0.72, 1]
        )
        for key in list(robot.keys):
            robot.delete(key)
        floor_pairs = []
        for pair in list(robot.pairs):
            if pair.geomname2 == "floor" or pair.geomname1 == "floor":
                floor_pairs.append(
                    (
                        pair.geomname1 if pair.geomname2 == "floor" else pair.geomname2,
                        pair.condim,
                        np.array(pair.friction),
                        np.array(pair.solref),
                    )
                )
                robot.delete(pair)
        robot.delete(robot.geom("floor"))
        if robot_model.startswith("boxing"):
            from fighter.gloves import fit

            fit(robot, i)
        for geom in robot.geoms:
            if "collision" in geom.name:
                # Keep upstream explicit self/floor contacts; add opponent and ring contacts.
                geom.contype, geom.conaffinity = 2 << i, (4 >> i) | 8
        if robot_model in ("boxing_cad", "boxing_agile"):
            from fighter.cad import fit as fit_cad

            fit_cad(robot, i)
            # Keep the checkpoint's foot-ground support contacts. All other
            # floor impacts use the corrected CAD shells, not the old capsules.
            floor_pairs = [
                p for p in floor_pairs if "foot" in p[0] or "hand_collision" in p[0]
            ]
            floor_pairs.extend(
                (
                    g.name,
                    3,
                    np.array([1.0, 1.0, 0.005, 0.0001, 0.0001]),
                    np.array([0.02, 1]),
                )
                for g in robot.geoms
                if g.name.endswith("_collision_cad") and "foot_collision" not in g.name
            )
            for geom in robot.geoms:
                if "hand_collision" in geom.name:
                    geom.condim = 3
                    geom.friction = [0.6, 0.005, 0.0001]
        spec.attach(robot, prefix=f"g1_{i}/", frame=spec.worldbody.add_frame())
        for name, condim, friction, solref in floor_pairs:
            spec.add_pair(
                name=f"g1_{i}/{name}_floor",
                geomname1=f"g1_{i}/{name}",
                geomname2="floor",
                condim=condim,
                friction=friction,
                solref=solref,
            )
    # Apply precisely the released tracking profile, with randomization disabled
    # for the initial skill qualification. Environment names are only needed for
    # randomization; the fixed profile supports both robots.
    model = spec.compile()
    config = replace(
        environment_config_for_profile("tracking", disturbance_enabled=False),
        randomize_robot_material=False,
        randomize_body_mass=False,
        randomize_torso_com=False,
        randomize_joint_default_offset=False,
    )
    environment = BenchmarkEnvironment(model, config)
    environment.configure_position_actuators(
        np.tile(KPS, 2), np.tile(KDS, 2), np.tile(TORQUE_LIMITS, 2)
    )
    # Copy runtime parameters back to the serializable spec.
    spec.option.timestep = model.opt.timestep
    spec.option.integrator = model.opt.integrator
    spec.option.iterations, spec.option.ls_iterations = (
        model.opt.iterations,
        model.opt.ls_iterations,
    )
    for i, actuator in enumerate(spec.actuators):
        actuator.gaintype = mujoco.mjtGain(int(model.actuator_gaintype[i]))
        actuator.biastype = mujoco.mjtBias(int(model.actuator_biastype[i]))
        actuator.gainprm, actuator.biasprm = (
            model.actuator_gainprm[i],
            model.actuator_biasprm[i],
        )
        actuator.forcelimited = True
        actuator.forcerange = model.actuator_forcerange[i]
    for pair in spec.pairs:
        pair.solref[0] = max(pair.solref[0], 0.02)
    for joint in spec.joints:
        joint.solref_limit[0] = max(joint.solref_limit[0], 0.01)
    floor.friction = [1.0, 0.005, 0.0001]
    if robot_model == "boxing_agile":
        from fighter.actuators import configure

        configure(spec)
    return spec


@lru_cache(maxsize=1)
def _nominal():
    source = mujoco.MjModel.from_xml_path(str(DEFAULT_MODEL))
    return source.key("knees_bent").qpos.copy()


def nominal():
    return _nominal().copy()


def speed_limits():
    from evaluation.run import EXPECTED_DOF_NAMES

    limits = json.loads((Path(__file__).parent / "mode15_limits.json").read_text())[
        "joints"
    ]
    return np.array([limits[n]["velocity"] for n in EXPECTED_DOF_NAMES])


def library(directory=None):
    verified = directory is None
    directory = Path(directory or Path(__file__).parent / "skills")
    pose = nominal()
    clips = {
        "hold": {
            "joint_pos": np.tile(pose[7:], (20, 1)),
            "body_pos": np.tile(pose[:3], (20, 1)),
            "body_quat": np.tile(pose[3:7], (20, 1)),
        }
    }
    if verified:
        report = directory / "qualification.json"
        admitted = (
            json.loads(report.read_text()).get("admitted", {})
            if report.exists()
            else {}
        )
        paths = [directory / f"{name}.npz" for name in admitted]
        for path in paths:
            if (
                hashlib.sha256(path.read_bytes()).hexdigest()
                != admitted[path.stem]["sha256"]
            ):
                raise ValueError(f"Skill changed since qualification: {path}")
    else:
        paths = sorted(directory.glob("*.npz"))
    for path in paths:
        with np.load(path, allow_pickle=False) as raw:
            qpos = raw["qpos"]
            if (
                qpos.ndim != 2
                or qpos.shape[1] != 36
                or len(qpos) < 2
                or not np.isfinite(qpos).all()
                or float(raw["fps"][0]) != 50
            ):
                raise ValueError(f"Invalid reference {path}")
            clips[path.stem] = {
                "joint_pos": qpos[:, 7:],
                "body_pos": qpos[:, :3],
                "body_quat": qpos[:, 3:7],
            }
    return clips
