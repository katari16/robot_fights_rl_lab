#!/usr/bin/env python3
"""Fetch and validate the standard (AMASS) benchmark motions.

The ``standard`` benchmark is built from two AMASS subsets that cannot be
redistributed. ``ember-lab-berkeley/AMASS_Retargeted_for_G1`` publishes the same
G1 retargeting in the IsaacLab AMP layout, which already contains every field
this benchmark needs; this script downloads only those two subsets, validates
each clip and places it under ``evaluation/data/standard``.

Usage::

    python -m giga_brain_wbc.scripts.prepare_standard_benchmark

    # Validate or import an existing download instead of fetching it
    python -m giga_brain_wbc.scripts.prepare_standard_benchmark \
        --source /path/to/AMASS_Retargeted_for_G1
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from evaluation.data_io.motion import EXPECTED_DOF_NAMES  # noqa: E402

SOURCE_REPO = "ember-lab-berkeley/AMASS_Retargeted_for_G1"
SUBSETS = ("SSM_synced", "Transitions_mocap")
OUTPUT_ROOT = REPOSITORY_ROOT / "evaluation/data/standard"
REQUIRED_FIELDS = (
    "fps",
    "dof_names",
    "body_names",
    "dof_positions",
    "dof_velocities",
    "body_positions",
    "body_rotations",
)
BENCHMARK_BODIES = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
)


def validate_clip(path: Path) -> str | None:
    """Return an error message when a clip cannot be used by the benchmark."""
    with np.load(path, allow_pickle=True) as data:
        missing = [field for field in REQUIRED_FIELDS if field not in data.files]
        if missing:
            return f"missing fields {missing}"

        dof_names = [str(name) for name in data["dof_names"]]
        if dof_names != EXPECTED_DOF_NAMES:
            return "joint names or order differ from the G1 benchmark"

        body_names = [str(name) for name in data["body_names"]]
        missing_bodies = [name for name in BENCHMARK_BODIES if name not in body_names]
        if missing_bodies:
            return f"missing bodies {missing_bodies}"

        fps = float(np.asarray(data["fps"]).reshape(-1)[0])
        if not np.isfinite(fps) or fps <= 0:
            return f"invalid fps {fps}"
        if len(data["dof_positions"]) < 2:
            return "fewer than two frames"

        quaternions = np.asarray(data["body_rotations"])[:, body_names.index("pelvis")]
        norms = np.linalg.norm(quaternions, axis=-1)
        if not np.allclose(norms, 1.0, atol=1e-3):
            return "body_rotations are not unit quaternions"

    return None


def iter_subset_clips(source: Path) -> list[tuple[str, Path, Path]]:
    """Collect ``(subset, clip_path, relative_path_within_subset)`` entries."""
    clips = []
    for subset in SUBSETS:
        for suffix in ("*.npz", "*.npy"):
            for path in sorted(source.rglob(suffix)):
                parts = path.parts
                if subset not in parts:
                    continue
                index = parts.index(subset)
                clips.append((subset, path, Path(*parts[index + 1 :])))
    return clips


def download_source(destination: Path) -> Path:
    """Download only the two benchmark subsets from the public dataset."""
    import time

    from huggingface_hub import snapshot_download

    patterns = []
    for subset in SUBSETS:
        patterns += [f"*/{subset}/*", f"*/*/{subset}/*", f"**/{subset}/**"]

    print(f"Downloading {SOURCE_REPO} ({', '.join(SUBSETS)})")
    attempts = 4
    for attempt in range(1, attempts + 1):
        try:
            return Path(
                snapshot_download(
                    repo_id=SOURCE_REPO,
                    repo_type="dataset",
                    allow_patterns=patterns,
                    local_dir=destination,
                )
            )
        except Exception as error:  # noqa: BLE001 - retried below, then re-raised
            if attempt == attempts:
                raise RuntimeError(f"Could not download {SOURCE_REPO}: {error}") from error
            delay = min(30, 2**attempt)
            print(f"Download interrupted ({type(error).__name__}: {error}); resuming in {delay}s")
            time.sleep(delay)
    raise AssertionError("unreachable")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help="Use an existing download instead of fetching from Hugging Face",
    )
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT, help=f"Destination (default: {OUTPUT_ROOT})")
    parser.add_argument("--force", action="store_true", help="Overwrite existing clips")
    args = parser.parse_args()

    temporary = None
    if args.source is None:
        temporary = tempfile.TemporaryDirectory()
        source = download_source(Path(temporary.name))
    else:
        source = args.source.expanduser().resolve()
        if not source.is_dir():
            parser.error(f"not a directory: {source}")

    try:
        clips = iter_subset_clips(source)
        if not clips:
            print(f"No clips found under {source}; expected {' or '.join(SUBSETS)}", file=sys.stderr)
            return 1

        written = skipped = failed = 0
        for subset, clip_path, relative in clips:
            destination = args.output / subset / relative
            if destination.exists() and not args.force:
                skipped += 1
                continue
            error = validate_clip(clip_path)
            if error:
                failed += 1
                print(f"  [invalid] {subset}/{relative}: {error}", file=sys.stderr)
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(clip_path, destination)
            written += 1

        print(
            f"standard benchmark: {written} written, {skipped} already present, "
            f"{failed} invalid, {len(clips)} found -> {args.output}"
        )
        return 1 if failed else 0
    finally:
        if temporary is not None:
            temporary.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
