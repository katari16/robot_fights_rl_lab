"""Fetch pinned upstream code and verify the authors' public asset downloads."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
REVISION = "52f54137770ff632391dd091e973ceb098ba3f98"
SOURCE = ROOT / "external/RoboStriker-Preview"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if not SOURCE.exists() and not args.verify_only:
        subprocess.run(["git", "clone", "https://github.com/yinkangning0124/RoboStriker-Preview.git", str(SOURCE)], check=True)
        subprocess.run(["git", "-C", str(SOURCE), "checkout", "--detach", REVISION], check=True)
    revision = subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise RuntimeError(f"Expected upstream {REVISION}; found {revision}. Preserve local work before changing revisions.")
    if subprocess.run(["git", "-C", str(SOURCE), "diff", "--quiet", "HEAD", "--"]).returncode:
        raise RuntimeError("Tracked upstream source has local edits. Preserve them before claiming a pinned reproduction.")
    entries = json.loads(Path(__file__).with_name("assets.json").read_text())
    base = SOURCE / "source/whole_body_tracking/whole_body_tracking"
    for entry in entries:
        target = base / entry["path"]
        if not target.is_file():
            if args.verify_only:
                raise FileNotFoundError(target)
            import gdown
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(target.suffix + ".download")
            gdown.download(id=entry["id"], output=str(temporary), quiet=False)
            if hashlib.sha256(temporary.read_bytes()).hexdigest() != entry["sha256"]:
                raise ValueError(f"Source changed: {target}. Download retained for inspection.")
            temporary.replace(target)
        if target.stat().st_size != entry["size"] or hashlib.sha256(target.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Asset hash mismatch: {target}")
    checkpoint = SOURCE / "logs/rsl_marl/g1_flat_rsl_rl_ppo_stage3/combat/model_3000.pt"
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != "9f8bb366cdb3fd9d2752d7f7aed67a7391d9ca58aadf361f0f569b35ed54f8bc":
        raise ValueError("Released checkpoint hash mismatch")
    print(f"Verified upstream {REVISION}, {len(entries)} assets and released checkpoint.")


if __name__ == "__main__":
    main()
