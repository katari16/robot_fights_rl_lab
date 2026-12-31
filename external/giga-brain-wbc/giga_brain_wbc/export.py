"""Export a trained policy to the G1 encoder and cached Transformer ONNX pair."""

import argparse
import re
import shutil
from pathlib import Path

import torch
from omegaconf import OmegaConf

from giga_brain_wbc.learning.utils.common import custom_instantiate
from giga_brain_wbc.utils.config_utils import register_rl_resolvers
from giga_brain_wbc.utils.inference_helpers import (
    export_universal_token_decoder_as_onnx,
    export_universal_token_encoders_as_onnx,
)

MODEL_STEP_PATTERN = re.compile(r"model_step_(\d+)$")


def checkpoint_global_step(checkpoint: dict, checkpoint_path: Path) -> int | None:
    """Return the training iteration stored in a checkpoint or its filename."""
    state = checkpoint.get("state")
    if state is not None:
        step = state.get("global_step") if isinstance(state, dict) else getattr(state, "global_step", None)
        if step is not None:
            return int(step)
    match = MODEL_STEP_PATTERN.fullmatch(checkpoint_path.stem)
    return int(match.group(1)) if match else None


def load_model_config(path: Path):
    """Read current configs and checkpoints saved before the package reorganization."""
    text = path.read_text()
    for old, new in (
        ("giga_brain_wbc.trl.", "giga_brain_wbc.learning."),
        ("giga_brain_wbc.envs.wrapper.manager_env_wrapper", "giga_brain_wbc.envs.wrapper"),
        ("giga_brain_wbc.envs.manager_env.modular_tracking_env_cfg", "giga_brain_wbc.envs.tracking"),
        ("giga_brain_wbc.envs.manager_env.", "giga_brain_wbc.envs."),
        ("giga_brain_wbc.utils.motion_lib.", "giga_brain_wbc.motion."),
        ("giga_brain_wbc/data/assets/robot_description", "giga_brain_wbc/assets/g1"),
        ("giga_brain_wbc/assets/g1/urdf/g1/main.urdf", "giga_brain_wbc/assets/g1/g1.urdf"),
    ):
        text = text.replace(old, new)
    return OmegaConf.create(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--config", type=Path, help="Defaults to model_config.yaml beside the checkpoint")
    parser.add_argument(
        "--output",
        type=Path,
        help=(
            "Output file prefix, without _encoder.onnx/_decoder.onnx "
            "(default: <run>/exported/model_step_<iteration>)"
        ),
    )
    args = parser.parse_args()
    register_rl_resolvers()
    config_path = args.config or args.checkpoint.parent / "model_config.yaml"
    config = load_model_config(config_path)
    policy = custom_instantiate(
        config.algo_config.actor,
        env_config=config.env_config,
        algo_config=config.algo_config,
        module_dim_dict=config.algo_config.get("module_dim", {}),
        backbone_kwargs={},
        _resolve=False,
    ).cpu()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    policy.load_state_dict(checkpoint["policy_state_dict"], strict=True)
    policy.eval()

    step = checkpoint_global_step(checkpoint, args.checkpoint)
    if step is None:
        print(
            f"Warning: no training iteration in {args.checkpoint}; "
            f"exporting as {args.checkpoint.stem}."
        )
        default_output = args.checkpoint.parent / "exported" / args.checkpoint.stem
    else:
        iteration_checkpoint = args.checkpoint.parent / f"model_step_{step:06d}.pt"
        if not iteration_checkpoint.exists() and iteration_checkpoint.resolve() != args.checkpoint.resolve():
            shutil.copy2(args.checkpoint, iteration_checkpoint)
            print(f"Saved iteration checkpoint: {iteration_checkpoint}")
        default_output = args.checkpoint.parent / "exported" / f"model_step_{step:06d}"

    output = args.output or default_output
    for suffix, exporter in (
        ("encoder", export_universal_token_encoders_as_onnx),
        ("decoder", export_universal_token_decoder_as_onnx),
    ):
        kwargs = {"decoder_name": "g1_dyn"} if suffix == "decoder" else {}
        exporter(
            policy.actor_module,
            path=str(output.parent),
            exported_model_name=f"{output.name}_{suffix}.onnx",
            batch_size=1,
            **kwargs,
        )
    print(f"Exported {output}_encoder.onnx and {output}_decoder.onnx")


if __name__ == "__main__":
    main()
