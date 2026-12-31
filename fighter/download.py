"""Fetch the pinned GigaBrain G1 ONNX pair and verify each weight file."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
REVISION = "2aba857fc8bb0415aee2433d292c5b7cd8055cdd"
REPO = "open-gigaai/GigaBrain-WBC-0.5"
FILES = {
    "policy_encoder.onnx": "68a31c2dfe720649e0113ec45f6e6f77166ea6bee1cf5f2f5bb1846ade42e378",
    "policy_decoder.onnx": "1ce6a68754a748c00d8f2104b9552f4af384a749d33af5363211f98e8e9185c0",
}


def download():
    directory = ROOT / "models/gigabrain"
    directory.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        path = directory / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            print(f"Verified {name}", flush=True)
            continue
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/checkpoints/unitree_g1_model/exported/{name}"
        temporary = path.with_suffix(".partial")
        with urlopen(url, timeout=120) as response, temporary.open("wb") as out:
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != digest:
            temporary.unlink()
            raise ValueError(f"Checksum mismatch: {name}")
        temporary.replace(path)
        print(f"Downloaded and verified {name}", flush=True)
    for name in ("LICENSE", "README.md"):
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"
        (directory / name).write_bytes(urlopen(url, timeout=60).read())
    (directory / "provenance.json").write_text(
        json.dumps(
            {
                "repository": REPO,
                "revision": REVISION,
                "sha256": FILES,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    download()
