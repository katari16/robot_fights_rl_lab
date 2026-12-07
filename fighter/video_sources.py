"""Fetch bounded public motion references into an ignored analysis cache."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import urllib.request

import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "fighter/video/sources.json"


def fetch(name, output, range_s=None):
    entry = json.loads(CATALOG.read_text())[name]
    if entry["kind"] == "livestream":
        selected = range_s or entry.get("range_s")
        if not selected or not 0 <= selected[0] < selected[1] <= selected[0] + 120:
            raise ValueError(
                "Select a continuous livestream range of at most 120 seconds"
            )
        entry["range_s"] = list(selected)
        if range_s:
            entry["filename"] = f"{name}-{selected[0]:g}-{selected[1]:g}.mp4"
    output.mkdir(parents=True, exist_ok=True)
    path = output / entry["filename"]
    if path.exists():
        raise FileExistsError(f"Already cached: {path}")
    if entry["kind"] == "livestream":
        cmd = [
            sys.executable,
            "-m",
            "yt_dlp",
            "--no-playlist",
            "--quiet",
            "--no-warnings",
            "-f",
            entry["format"],
            "--ffmpeg-location",
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-o",
            str(path),
        ]
        if "range_s" in entry:
            a, b = entry["range_s"]
            cmd += ["--download-sections", f"*{a}-{b}"]
        subprocess.run(cmd + [entry["url"]], check=True)
    else:
        with urllib.request.urlopen(entry["url"], timeout=30) as response:
            with path.open("xb") as target:
                total = 0
                while block := response.read(1024 * 1024):
                    total += len(block)
                    if total > 200 * 1024 * 1024:
                        raise ValueError("Direct reference exceeds 200 MiB")
                    target.write(block)
    record = {**entry, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    path.with_suffix(path.suffix + ".json").write_text(
        json.dumps(record, indent=2) + "\n"
    )
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=json.loads(CATALOG.read_text()))
    p.add_argument("--output", type=Path, default=ROOT / "fighter/output/video-sources")
    p.add_argument(
        "--range", nargs=2, type=float, metavar=("START", "END"), dest="range_s"
    )
    args = p.parse_args()
    fetch(args.name, args.output, args.range_s)
