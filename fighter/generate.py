"""Generate G1 skill candidates with pinned Kimodo weights and text encoder."""

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("TEXT_ENCODER_MODE", "local")
os.environ.setdefault("OMP_NUM_THREADS", "4")

ROOT = Path(__file__).resolve().parent
MODELS = {
    "nvidia/Kimodo-G1-RP-v1": "3020ad8c419c244e0429d360163730c63c4ed011",
    "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp": "31474e395ada192e8ed1586db6be79fb3b70c9c0",
    "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised": "baa8ebf04a1c2500e61288e7dad65e8ae42601a7",
}
PROMPTS = {
    "left_punch": "A person stands in a boxing stance and throws one straight punch with the left hand, then returns both hands to guard while keeping their balance",
    "right_punch": "A person stands in a boxing stance and throws one straight punch with the right hand, then returns both hands to guard while keeping their balance",
    "right_kick": "A person balances on the left leg, lifts the right knee and performs one controlled front kick with the right leg, then puts the right foot back on the ground and stands balanced",
    "left_kick": "A person balances on the right leg, lifts the left knee and performs one controlled front kick with the left leg, then puts the left foot back on the ground and stands balanced",
    "guard": "A person stands still with feet apart and knees slightly bent, holding both fists in front of their chest in a defensive boxing guard",
    "step_forward": "A person in a boxing guard takes one small step forward and stops with both feet on the ground",
    "step_back": "A person in a boxing guard takes one small step backward and stops with both feet on the ground",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skills", nargs="+", choices=list(PROMPTS), default=list(PROMPTS)
    )
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--duration", type=float, default=2.4)
    parser.add_argument("--constraint-guidance", type=float, default=4.0)
    parser.add_argument(
        "--conditioning", choices=["keyframes", "text"], default="keyframes"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "skills/generated")
    args = parser.parse_args()
    if args.samples < 1 or args.duration <= 0:
        parser.error("Samples and duration must be positive")
    import torch
    from huggingface_hub import snapshot_download
    from kimodo import load_model
    from kimodo.model import LLM2VecEncoder
    from kimodo.exports.mujoco import MujocoQposConverter
    from kimodo.tools import seed_everything
    import numpy as np

    torch.set_num_threads(4)
    paths = {}
    selected_models = (
        dict(list(MODELS.items())[:1]) if args.conditioning == "keyframes" else MODELS
    )
    for repo, revision in selected_models.items():
        path = ROOT / "models" / repo.split("/")[-1]
        snapshot_download(repo_id=repo, revision=revision, local_dir=path)
        paths[repo] = str(path)
    os.environ["CHECKPOINT_DIR"] = str(ROOT / "models")
    if args.conditioning == "text":
        encoder = LLM2VecEncoder(
            base_model_name_or_path=paths[list(MODELS)[1]],
            peft_model_name_or_path=paths[list(MODELS)[2]],
            dtype="bfloat16",
            llm_dim=4096,
            device="cuda",
        )
    else:

        class EmptyText:
            # Kimodo's _generate zeroes both features and attention masks for
            # empty prompts. Avoid loading an unused language model in this case.
            def __call__(self, texts):
                if any(t.strip() for t in texts):
                    raise ValueError("Keyframe conditioning only accepts empty text")
                return torch.zeros(len(texts), 1, 4096), [0] * len(texts)

        encoder = EmptyText()
    model = load_model("Kimodo-G1-RP-v1", device="cuda", text_encoder=encoder)
    converter = MujocoQposConverter(model.skeleton)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "models": selected_models,
        "conditioning": args.conditioning,
        "keyframe_code_sha256": hashlib.sha256(
            (ROOT / "keyframes.py").read_bytes()
        ).hexdigest(),
        "seed": args.seed,
        "fps": model.fps,
        "samples": args.samples,
        "duration": args.duration,
        "skills": {},
    }
    for i, skill in enumerate(args.skills):
        frames = round(args.duration * (4 / 3 if "kick" in skill else 1) * model.fps)
        seed_everything(args.seed + list(PROMPTS).index(skill))
        print(f"Generating {skill}", flush=True)
        constraints = []
        if args.conditioning == "keyframes":
            from fighter.keyframes import make_constraints

            constraints, keyposes, indices = make_constraints(
                skill, converter, model.skeleton, frames, model.fps
            )
            np.savez_compressed(
                args.output / f"{skill}_keyframes.npz",
                qpos=keyposes,
                indices=indices,
                fps=[model.fps],
            )
        with torch.inference_mode():
            output = model(
                [PROMPTS[skill] if args.conditioning == "text" else ""],
                [frames],
                constraint_lst=constraints,
                num_denoising_steps=100,
                num_samples=args.samples,
                multi_prompt=True,
                post_processing=False,
                return_numpy=True,
                cfg_weight=[2.0, args.constraint_guidance],
            )
            qpos = converter.dict_to_qpos(output, "cuda")
        if isinstance(qpos, torch.Tensor):
            qpos = qpos.cpu().numpy()
        records = []
        for sample, poses in enumerate(qpos):
            path = args.output / f"{skill}_{sample:02d}.npz"
            if args.conditioning == "keyframes":
                from fighter.keyframes import project_keyframes

                np.savez_compressed(
                    path.with_stem(path.stem + "_raw"), qpos=poses, fps=[model.fps]
                )
                poses = project_keyframes(poses, keyposes, indices)
            np.savez_compressed(path, qpos=poses, fps=[model.fps])
            records.append(
                {
                    "file": path.name,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
        manifest["skills"][skill] = {
            "description": PROMPTS[skill],
            "duration": frames / model.fps,
            "constraint_guidance": args.constraint_guidance,
            "sparse_pose_projection": args.conditioning == "keyframes",
            "text_prompt_used": args.conditioning == "text",
            "seed": args.seed + list(PROMPTS).index(skill),
            "candidates": records,
        }
        (args.output / "generation.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
