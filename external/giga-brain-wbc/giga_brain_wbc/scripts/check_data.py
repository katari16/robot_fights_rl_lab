"""Validate private dataset paths without importing the simulator."""
import argparse
import os
from pathlib import Path

import yaml

DEFAULT_MANIFEST = Path(__file__).resolve().parents[1] / "config/dataset/dataset.yaml"

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "manifest", type=Path, nargs="?",
    default=os.environ.get("WBC_DATASETS", DEFAULT_MANIFEST),
    help="Dataset manifest (default: WBC_DATASETS or config/dataset/dataset.yaml)",
)
args = parser.parse_args()
if not args.manifest.is_file():
    parser.error(f"Dataset manifest does not exist: {args.manifest}")
datasets = yaml.safe_load(args.manifest.read_text())
if not isinstance(datasets, list) or not datasets:
    parser.error("Expected a nonempty YAML list")
PATH_FIELDS = (
    "motion_file",
    "motion_exclude_file",
    "motion_terrain_exclude_file",
    "terrain_types_root",
    "motion_terrain_root",
)


def count_motions(path: Path) -> int:
    """Count motion clips below a directory, or one for a single file."""
    if path.is_file():
        return 1
    return sum(1 for item in path.rglob("*.pkl") if item.name != "metadata.pkl")


errors = []
for dataset in datasets:
    name = dataset.get("name")
    if float(dataset.get("weight", 1)) <= 0:
        errors.append(f"{name}: weight must be positive")
    for field in PATH_FIELDS:
        value = dataset.get(field)
        if field == "motion_file" and not value:
            errors.append(f"{name}: motion_file is required")
        elif value and not Path(value).exists():
            errors.append(f"{name}: missing {field}: {value}")
    motion_file = dataset.get("motion_file")
    if motion_file and Path(motion_file).exists():
        motions = count_motions(Path(motion_file))
        if motions == 0:
            errors.append(f"{name}: motion_file contains no clips: {motion_file}")
        else:
            print(f"{name}: {motions} motion clips under {motion_file}")
if errors:
    parser.error("\n".join(errors))
print(f"Validated paths for {len(datasets)} datasets")
