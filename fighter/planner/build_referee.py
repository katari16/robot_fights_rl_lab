"""Fetch only the pinned public G1 rules, then build a CUDA module for this GPU."""

import hashlib
import subprocess
from pathlib import Path
from urllib.request import urlopen

from . import STORE

REVISION = "05558657729a3776f693a795cbac0806efd12912"
SOURCES = {
    "g1_combat_tick.h": "045c2e456f95c60113a4922502ec12c0dae9f51faca046d39e0c71d557ce8690",
    "g1_combat_types.h": "8f8311cd792f6950df51009f859b5d83174f34faaa6963dd21e2ce9b06a1808d",
    "g1_cuda_qualifiers.h": "d6576fd9d12c7d1f8b96fed8a5842a804e8139de8755407d4a85d0bb307a9a35",
    "g1_fall_state.h": "68db7b255485ba933b67a32407368eaae0ebeb6f30aeb98d621c3f0dd4c32327",
    "g1_fight_state.h": "b2d02c3daa0ab40eeae00b8d77a4ce696029ed49b0fa459cbe460f9f1ceb0b1b",
    "g1_hit_detector.h": "f2b8163f04b3ad9102376b46f4230b4148ac5182263eabacfa80c1bc5c9eb758",
    "g1_combat_tick.c": "f686dee995dd1f9c20da96f482a00047c194c288200ece64bef9b2cbe4fe03f6",
    "g1_fall_state.c": "40a483fe409aec67fb2e3a5254aaaa28e3821bc13b83dd4ecb3e8f532215144b",
    "g1_fight_state.c": "0fc7bea059c352ff79efbe37714b2821033e5a5757c51481e29f34bd019f4907",
    "g1_hit_detector.c": "2db5d054bdc07539c0323efa0f700f6fcd6aa63564a94fd258feb7d059d34846",
    "native5/normalized_reward.h": "14cc963f8b07230da3c0390d0c0ff9e6d671bba3d762ee157056211d95745981",
}
ROOT = STORE / "referee_src"
MODULE = STORE / "referee.cubin"


def build():
    import torch

    for name, digest in SOURCES.items():
        dest = ROOT / name
        if not dest.exists() or hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
            url = f"https://raw.githubusercontent.com/xinpw8/PufferLib/{REVISION}/ocean/rek_g1/{name}"
            with urlopen(url, timeout=45) as src:
                data = src.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise RuntimeError(f"Unexpected digest for {name}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
    major, minor = torch.cuda.get_device_capability()
    tmp = MODULE.with_suffix(".tmp.cubin")
    subprocess.run(
        [
            STORE / "cuda/nvidia/cu13/bin/nvcc",
            "-std=c++20",
            "-O3",
            f"-arch=sm_{major}{minor}",
            "-cubin",
            f"-I{ROOT}",
            Path(__file__).with_name("referee.cu"),
            "-o",
            tmp,
        ],
        check=True,
    )
    tmp.replace(MODULE)
    print("G1 rules", REVISION, MODULE)


if __name__ == "__main__":
    build()
