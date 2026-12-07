"""PuffeRL skill learning with mjlab workers and a frozen opponent population.

PufferLib 3 retains the Python API needed by the GigaBrain controller. No
surrogate dynamics are used: every worker advances the shared-contact arena.
"""

import argparse
import ast
import configparser
import contextlib
import copy
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import signal
import time

import gymnasium as gym
import numpy as np
import torch
from sb3_contrib import MaskablePPO

from fighter.checkpoint import verify
from fighter.env import FixedSkillOpponent, ORDER, SkillDecisionEnv
from fighter.model import library
from fighter.world import World

ROOT = Path(__file__).resolve().parents[1]
PUFFER_REVISION = "3b5c6046bb8b46685d62d151720025507e3418c2"
# PufferLib clips rewards to [-1, 1]. Scaling preserves the complete match
# objective rather than clipping away a terminal win or a multi-point event.
REWARD_SCALE = 1 / 32

# Upstream creates a resources symlink on import. Keep it in ignored output.
IMPORT_CACHE = ROOT / "fighter/output/puffer-import"
IMPORT_CACHE.mkdir(parents=True, exist_ok=True)
with contextlib.chdir(IMPORT_CACHE):
    import pufferlib
    import pufferlib.vector
    from pufferlib.pufferl import PuffeRL


def probabilities(scores):
    """Emphasize opponents we lose to, while retaining every older opponent."""
    scores = np.asarray(scores, dtype=float)
    weights = (1 - scores) ** 2 + 0.05
    return weights / weights.sum()


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def league_paths(path):
    """Resolve exported populations relative to their manifest, not the cwd."""
    path = Path(path).resolve()
    return [
        str((path.parent / checkpoint).resolve())
        for checkpoint in json.loads(path.read_text())["checkpoints"]
    ]


class FighterPufferEnv(pufferlib.PufferEnv):
    def __init__(
        self,
        league,
        output,
        buf=None,
        seed=0,
        backend="mjlab",
        robot_model="boxing_agile",
    ):
        self.names = tuple(n for n in ORDER if n in library())
        self.num_agents = 1
        self.single_observation_space = gym.spaces.Box(
            -10, 10, shape=(103 + 2 * len(self.names),), dtype=np.float32
        )
        self.single_action_space = gym.spaces.Discrete(len(self.names))
        super().__init__(buf)
        self.league = Path(league)
        self.output = Path(output)
        self.backend = backend
        self.robot_model = robot_model
        self.env = None  # The parent driver's space inspection must not create CUDA.
        self.opponents = {}
        self.scores = {}
        self.current_opponent = None
        self.episode_return = 0.0
        self.default_seed = seed

    def _refresh(self):
        paths = league_paths(self.league)
        for path in paths:
            if path not in self.opponents:
                verify(path, self.names)
                self.opponents[path] = MaskablePPO.load(path, device="cpu")
                self.scores[path] = 0.5

    def _reset_match(self, seed=None):
        self._refresh()
        obs, _ = self.env.reset(seed=seed)
        self.current_opponent = None
        if self.env.opponent_kind == "snapshot":
            keys = list(self.opponents)
            chosen = str(
                self.env.np_random.choice(
                    keys, p=probabilities([self.scores[k] for k in keys])
                )
            )
            self.env.opponent_policy = self.opponents[chosen]
            self.current_opponent = chosen
        self.episode_return = 0.0
        return obs

    def _observation(self, obs):
        self.observations[0] = np.r_[obs, self.env.action_masks()]

    def reset(self, seed=None):
        if self.env is None:
            torch.set_num_threads(1)
            self.env = SkillDecisionEnv(
                world=World(robot_model=self.robot_model, backend=self.backend),
                opponent_weights=(0.0, 0.25, 0.75),
            )
            for name in ("left_punch", "right_punch", "right_kick"):
                key = "fixed:" + name
                self.opponents[key] = FixedSkillOpponent(self.names, name)
                self.scores[key] = 0.5
            # A sentinel enables the snapshot branch in the existing reset.
            self.env.pool = [self.opponents["fixed:right_kick"]]
        self._observation(
            self._reset_match(self.default_seed if seed is None else seed)
        )
        self.rewards[:] = 0
        self.terminals[:] = False
        self.truncations[:] = False
        return self.observations, []

    def step(self, actions):
        action = int(np.asarray(actions).reshape(-1)[0])
        if not self.env.action_masks()[action]:
            raise ValueError("PuffeRL requested a masked action")
        obs, reward, terminated, truncated, info = self.env.step(action)
        if truncated:
            raise RuntimeError("The finite match must terminate, not truncate")
        if abs(reward * REWARD_SCALE) > 1:
            raise RuntimeError("Reward scale would trigger PufferLib clipping")
        self.episode_return += reward
        self.rewards[0] = reward * REWARD_SCALE
        self.terminals[0] = terminated
        self.truncations[0] = False
        stats = {"control_ticks": info["elapsed_control_ticks"]}
        if terminated:
            opponent = self.current_opponent or "random"
            if self.current_opponent is not None:
                result = (info["outcome"] + 1) / 2
                self.scores[opponent] += 0.05 * (result - self.scores[opponent])
            row = {
                **info,
                "return": self.episode_return,
                "opponent": opponent,
                "time": time.time(),
            }
            # Each worker owns a separate log; these are training outcomes.
            with (self.output / f"matches-{os.getpid()}.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            stats.update(
                {
                    "match_return": self.episode_return,
                    "match_score": (info["outcome"] + 1) / 2,
                    "own_falls": int(info["falls"][info["side"]]),
                }
            )
            obs = self._reset_match()
        self._observation(obs)
        return (
            self.observations,
            self.rewards,
            self.terminals,
            self.truncations,
            [stats],
        )

    def close(self):
        if self.env is not None:
            self.env.close()


class SkillPolicy(torch.nn.Module):
    """The same actor architecture as our SB3 baseline, with explicit masks."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.width = model.observation_space.shape[0]

    def forward(self, observations, state=None):
        features = observations[..., : self.width]
        mask = observations[..., self.width :] > 0.5
        actor, critic = self.model.mlp_extractor(features)
        logits = self.model.action_net(actor).masked_fill(~mask, -1e9)
        return logits, self.model.value_net(critic)

    forward_eval = forward


class JsonLogger:
    def __init__(self, output):
        self.output = output
        self.run_id = "fighter"

    def log(self, logs, step):
        with (self.output / "updates.jsonl").open("a") as f:
            f.write(json.dumps(logs, default=float) + "\n")
        print(
            f"update={logs['epoch']} decisions={step} "
            f"sps={logs['SPS']:.2f} "
            f"training_return={logs.get('environment/match_return', float('nan')):.3f}",
            flush=True,
        )


class QuietPuffeRL(PuffeRL):
    def print_dashboard(self, *args, **kwargs):
        pass


class FighterVector(pufferlib.vector.Multiprocessing):
    """Use upstream's CLOSE handshake so CUDA workers exit normally."""

    def close(self):
        self.driver_env.close()
        pending = set(range(len(self.processes)))
        requested = set()
        deadline = time.monotonic() + 30
        while pending and time.monotonic() < deadline:
            for i in list(pending):
                process = self.processes[i]
                if not process.is_alive():
                    pending.remove(i)
                    continue
                if i in requested:
                    if self.recv_pipes[i].poll():
                        if self.recv_pipes[i].recv() is None:
                            pending.remove(i)
                    continue
                sem = self.buf["semaphores"][i]
                if sem >= pufferlib.vector.MAIN:
                    if sem == pufferlib.vector.INFO:
                        self.recv_pipes[i].recv()
                    self.buf["semaphores"][i] = pufferlib.vector.CLOSE
                    requested.add(i)
            time.sleep(0.01)
        for i in pending:
            print(f"Worker {i} did not acknowledge close; terminating it", flush=True)
            self.processes[i].terminate()
        for process in self.processes:
            process.join(timeout=5)


def export(policy, template, path, samples):
    """Export inference weights without pretending SB3's optimizer was trained."""
    model = MaskablePPO.load(template, device="cpu")
    model.policy.load_state_dict(
        {key: value.detach().cpu() for key, value in policy.model.state_dict().items()}
    )
    model.num_timesteps = samples
    model.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    starting = parser.add_mutually_exclusive_group(required=True)
    starting.add_argument("--initial", type=Path)
    starting.add_argument(
        "--resume-run",
        type=Path,
        help="Restore native weights and Adam state; start fresh matches",
    )
    parser.add_argument("--anchors", nargs="*", type=Path, default=[])
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--updates", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--horizon", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--entropy", type=float, default=0.03)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument(
        "--robot",
        choices=("boxing", "boxing_cad", "boxing_agile"),
        default="boxing_agile",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output directory")
    if min(args.envs, args.updates, args.horizon) < 1:
        parser.error("Counts must be positive")
    if args.batch_size % (args.envs * args.horizon):
        parser.error("Batch size must be divisible by envs times horizon")
    multiprocessing.set_start_method("spawn", force=True)
    # Restore interrupt semantics after upstream's immediate os._exit handler.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    output = args.output.resolve()
    output.mkdir(parents=True)
    initial = (
        args.resume_run / "initial.zip" if args.resume_run else args.initial
    ).resolve()
    names = tuple(n for n in ORDER if n in library())
    parent = verify(initial, names)
    native_state = None
    native_model = None
    if args.resume_run:
        if (
            parent.get("puffer_revision") != PUFFER_REVISION
            or parent["robot_model"] != args.robot
        ):
            parser.error(
                "Native continuation requires the same PufferLib revision and robot profile"
            )
        directory = args.resume_run.resolve() / "native/g1_fighter_fighter"
        native_state = torch.load(
            directory / "trainer_state.pt", map_location="cuda", weights_only=True
        )
        native_model = directory / native_state["model_name"]
    qualification = ROOT / f"fighter/skills/{args.robot}-mjlab-qualification.json"
    admitted = json.loads(qualification.read_text())["admitted"]
    for name, digest in parent["skills_sha256"].items():
        if admitted.get(name, {}).get("sha256") != digest:
            raise ValueError(f"Skill has not passed mjlab qualification: {name}")
    config_file = configparser.ConfigParser()
    config_file.read(Path(pufferlib.__file__).parent / "config/default.ini")
    config = {}
    for key, value in config_file["train"].items():
        try:
            config[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            config[key] = value
    config.update(
        {
            "env": "g1_fighter",
            "seed": args.seed,
            "device": "cuda",
            "optimizer": "adam",
            "learning_rate": args.learning_rate,
            "adam_beta1": 0.9,
            "adam_beta2": 0.999,
            "adam_eps": 1e-5,
            "gamma": 1.0,
            "gae_lambda": 0.95,
            "ent_coef": args.entropy,
            "vf_coef": 0.5,
            "max_grad_norm": 0.5,
            "update_epochs": args.epochs,
            "batch_size": args.batch_size,
            "bptt_horizon": args.horizon,
            "minibatch_size": min(256, args.batch_size),
            "max_minibatch_size": min(256, args.batch_size),
            "total_timesteps": args.updates * args.batch_size,
            "use_rnn": False,
            "compile": False,
            "amp": False,
            "anneal_lr": False,
            "data_dir": str(output / "native"),
            "checkpoint_interval": 1,
        }
    )
    source = MaskablePPO.load(initial, device="cpu")
    policy = SkillPolicy(copy.deepcopy(source.policy)).to("cuda")
    if native_state is not None:
        policy.load_state_dict(
            torch.load(native_model, map_location="cuda", weights_only=True)
        )
    elif parent.get("trainer") != "PufferLib.PuffeRL":
        with torch.no_grad():
            policy.model.value_net.weight.mul_(REWARD_SCALE)
            policy.model.value_net.bias.mul_(REWARD_SCALE)
    manifest = {
        "trainer": "PufferLib.PuffeRL",
        "puffer_revision": PUFFER_REVISION,
        "checkpoint_kind": "inference_export",
        "initial": str(initial),
        "resume_run": str(args.resume_run.resolve()) if args.resume_run else None,
        "native_parent_sha256": hashlib.sha256(native_model.read_bytes()).hexdigest()
        if native_model
        else None,
        "parent_samples": {
            "count": native_state["global_step"]
            if native_state
            else source.num_timesteps,
            "unit": parent.get("sample_unit", "5hz_ticks"),
        },
        "sample_unit": "skill_decisions",
        "actions": list(names),
        "skills_sha256": parent["skills_sha256"],
        "robot_model": args.robot,
        "physics_backend": "mjlab",
        "physics_device": "cuda:0",
        "physics_readback": os.environ.get("FIGHTER_MJLAB_READBACK", "packed"),
        "qualification_sha256": hashlib.sha256(qualification.read_bytes()).hexdigest(),
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (ROOT / "fighter").glob("*.py")
        },
        "config": config,
        "num_envs": args.envs,
        "reward_scale": REWARD_SCALE,
        "opponent_mixture": {"random": 0.25, "pfsp_population": 0.75},
        "pfsp": {
            "weight": "(1 - score_ema)**2 + 0.05",
            "ema_rate": 0.05,
            "initial_score": 0.5,
            "scope": "per worker",
        },
        "training_started": time.time(),
        "snapshots": [],
    }
    write_json(output / "run.json", manifest)
    export(policy, initial, output / "initial.zip", 0)
    anchors = [str(p.resolve()) for p in [initial, *args.anchors]]
    if args.resume_run:
        anchors.extend(league_paths(args.resume_run / "league.json"))
        anchors = list(dict.fromkeys(anchors))
    league = output / "league.json"
    league.write_text(json.dumps({"checkpoints": anchors}))
    vec = pufferlib.vector.make(
        FighterPufferEnv,
        env_kwargs={
            "league": str(league),
            "output": str(output),
            "robot_model": args.robot,
        },
        backend=FighterVector,
        num_envs=args.envs,
        num_workers=args.envs,
        batch_size=args.envs,
        seed=args.seed,
    )
    learner = None
    try:
        learner = QuietPuffeRL(config, vec, policy, logger=JsonLogger(output))
        if native_state is not None:
            learner.optimizer.load_state_dict(native_state["optimizer_state_dict"])
            for group in learner.optimizer.param_groups:
                group["lr"] = args.learning_rate
        for update in range(args.updates):
            learner.evaluate()
            learner.train()
            path = output / f"round_{update:02d}.zip"
            export(policy, initial, path, learner.global_step)
            manifest["snapshots"].append(path.name)
            manifest["timesteps"] = learner.global_step
            manifest["elapsed_seconds"] = time.time() - manifest["training_started"]
            write_json(output / "run.json", manifest)
            anchors.append(str(path))
            temporary = league.with_suffix(".tmp")
            temporary.write_text(json.dumps({"checkpoints": anchors}))
            temporary.replace(league)
    finally:
        if learner is None:
            vec.close()
        else:
            native_checkpoint = learner.close()
        for process in vec.processes:
            process.join(timeout=10)
        if learner is not None:
            learner.utilization.join(timeout=5)
    manifest["training_completed"] = time.time()
    manifest["native_checkpoint"] = native_checkpoint
    write_json(output / "run.json", manifest)
    print(
        f"Completed {learner.global_step} skill decisions; saved {native_checkpoint}",
        flush=True,
    )


if __name__ == "__main__":
    main()
