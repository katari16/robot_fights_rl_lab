"""Train a masked skill selector against fixed and historical opponents."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault("OMP_NUM_THREADS","2")
os.environ.setdefault("MPLCONFIGDIR","/tmp/robot-fights-mpl")

import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.monitor import Monitor
from fighter.env import SkillFightEnv


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--rounds",type=int,default=3)
    parser.add_argument("--steps-per-round",type=int,default=4096)
    parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    if args.rounds<1 or args.steps_per_round<1:parser.error("Training counts must be positive")
    if args.output.exists():parser.error("Use a new output directory")
    raw=SkillFightEnv()
    if not {"left_punch","right_punch","right_kick"}.issubset(raw.names):
        parser.error("Qualify the punch and kick skills before training the fighter")
    torch.set_num_threads(2)
    args.output.mkdir(parents=True)
    env=Monitor(raw,str(args.output/"episodes.csv"))
    policy=MaskablePPO("MlpPolicy",env,n_steps=256,batch_size=64,n_epochs=5,gamma=.995,gae_lambda=.95,learning_rate=3e-4,ent_coef=.015,policy_kwargs={"net_arch":[128,128]},device="cpu",seed=args.seed,verbose=1)
    policy.save(args.output/"initial.zip")
    manifest={"seed":args.seed,"actions":raw.names,"rounds":args.rounds,"steps_per_round":args.steps_per_round,"decision_dt":.2,"initial_separation_m":raw.separation,"episode_seconds":raw.episode_steps*.2,"controller":"frozen GigaBrain-WBC-0.5","opponent_mixture":{"hold":.2,"random":.3,"historical":.5},"snapshots":[],"training_started":time.time(),"skills_sha256":{n:hashlib.sha256((Path(__file__).parent/"skills"/f"{n}.npz").read_bytes()).hexdigest() for n in raw.names if n!="hold"}}
    (args.output/"run.json").write_text(json.dumps(manifest,indent=2)+"\n")
    start=time.monotonic()
    for iteration in range(args.rounds):
        policy.learn(args.steps_per_round,reset_num_timesteps=False)
        path=args.output/f"round_{iteration:02d}.zip"
        policy.save(path)
        # Frozen snapshots enter the pool only after a training round. Current
        # opponent objects remain unchanged until the next episode reset.
        snapshot=MaskablePPO.load(path,device="cpu")
        raw.pool.append(snapshot)
        manifest["snapshots"].append(path.name)
        manifest["timesteps"]=policy.num_timesteps
        manifest["elapsed_seconds"]=time.monotonic()-start
        (args.output/"run.json").write_text(json.dumps(manifest,indent=2)+"\n")
    env.close()


if __name__=="__main__":main()
