"""Build the headless G1 trainer against the exact upstream PufferLib 5 sources."""

import hashlib
import subprocess
import sysconfig
from pathlib import Path
from urllib.request import urlopen

from . import STORE

REVISION = "64e45702080a4fd60873ba0fbd0de6f08a16520b"
SOURCES = {
    "src/algo.cu": "306854c49bd483be26ff603671a065dc2eddbe3d6a8ca5573f85fa0e717d5468",
    "src/ini.h": "cd4c83ba12ba40a7bef03ad810246cc0a5880f81e8566f6ac5a089b5c598859f",
    "src/ocean.cu": "511ea7c7c516f3fa658eb6e55f3b4b7204b467d0ce1c816b152ed90f10c5f7ff",
    "src/protein.cu": "7127fe4fa3e9b0ab76ae0b8a4703357318366b1292f835f02b23bd98a6c90538",
    "src/pufferenv.h": "3324a670791e2b3e46cbe7d10d9233d52fbc258e0d7e37d5b0c470e580de880c",
    "src/pufferl.cu": "b7af7afc9f40dbca19218a2aab4ef510431d61ec0ca8998d876941ccb6291c5b",
    "config/default.ini": "7f493977f49f2537a59c18c2a283f062e5d6063d9e130c2d15f6be075cda1084",
    "LICENSE": "24dae53fbe9da4b15693499b043783c7572b894ac9a5dbc6889856a409c24dee",
}
UPSTREAM = STORE / "upstream"
LIB = STORE / "puffer5.so"


def build():
    import torch

    for name, digest in SOURCES.items():
        dest = UPSTREAM / name
        if not dest.exists() or hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with urlopen(
                f"https://raw.githubusercontent.com/PufferAI/PufferLib/{REVISION}/{name}",
                timeout=45,
            ) as src:
                data = src.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise RuntimeError(f"Unexpected digest for {name}")
            dest.write_bytes(data)
    local = Path(__file__).parent.resolve()
    cuda = STORE / "cuda/nvidia/cu13"
    site = Path(sysconfig.get_paths()["purelib"]) / "nvidia"
    libs = [
        cuda / "lib",
        site / "cu13/lib",
        site / "nccl/lib",
        Path("/usr/local/nvidia/lib64"),
    ]
    inc = [
        local,
        UPSTREAM / "src",
        cuda / "include",
        site / "cu13/include",
        site / "cu13/include/cccl",
        site / "nccl/include",
    ]
    major, minor = torch.cuda.get_device_capability()
    tmp = LIB.with_suffix(".tmp.so")
    subprocess.run(
        [
            cuda / "bin/nvcc",
            "-std=c++17",
            f"-arch=sm_{major}{minor}",
            "-O2",
            "--shared",
            "-Xcompiler=-fPIC,-fopenmp,-Wno-narrowing",
            "-Xlinker=-Bsymbolic",
            "--cudart=none",
            *(f"-I{i}" for i in inc),
            local / "bridge.cu",
            *(f"-L{i}" for i in libs),
            "-Xlinker=-rpath," + ":".join(map(str, libs)),
            "-l:libcudart.so.13",
            "-l:libcublas.so.13",
            "-l:libcurand.so.10",
            "-l:libnccl.so.2",
            "-l:libcusolver.so.12",
            "-lnvidia-ml",
            "-o",
            tmp,
        ],
        check=True,
    )
    tmp.replace(LIB)
    print("PufferLib 5", REVISION, LIB)


if __name__ == "__main__":
    build()
