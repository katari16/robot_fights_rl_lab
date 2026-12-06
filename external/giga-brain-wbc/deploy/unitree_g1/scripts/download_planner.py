#!/usr/bin/env python3
"""Compatibility wrapper for the unified release downloader.

Prefer::

    python giga_brain_wbc/scripts/download_release.py --planner

This wrapper keeps the older deployment command working while sharing the
same Hugging Face implementation and destination.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from giga_brain_wbc.scripts.download_release import (  # noqa: E402
    DEFAULT_REVISION,
    PLANNER_REPO,
    download_planner,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPOSITORY_ROOT / "deploy/unitree_g1/models/planner.onnx",
    )
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--token", help="HF token; defaults to HF_TOKEN or HUGGINGFACE_HUB_TOKEN")
    parser.add_argument("--force", action="store_true", help="Replace an existing planner file")
    parser.add_argument("--dry-run", action="store_true", help="Print source and destination without downloading")
    args = parser.parse_args()

    destination = args.output.expanduser().resolve()
    print(f"Source      : {PLANNER_REPO}/planner_sonic.onnx@{args.revision}")
    print(f"Destination : {destination}")
    if args.dry_run:
        return 0
    try:
        download_planner(args.revision, args.token, destination, args.force)
    except Exception as error:  # noqa: BLE001 - render a concise CLI error
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
