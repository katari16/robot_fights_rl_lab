#!/usr/bin/env python3
"""Download GigaBrain-WBC releases and the official SONIC planner.

The project Hugging Face repository follows the release layout described in
the workflow documents. Its default ID is
``open-gigaai/GigaBrain-WBC-0.5-TerrainData`` and can
be overridden with ``--project-repo`` or ``GIGA_BRAIN_WBC_HF_REPO``. The
planner always comes from NVIDIA's public ``nvidia/GEAR-SONIC`` repository.

The data trees ship as tar archives rather than as loose files: they hold
~29k files averaging a few kilobytes, so a per-file transfer would spend
nearly all of its time on round trips. Each archive is checksum-verified and
extracted to the repository-relative paths the training and evaluation code
expects.

Examples::

    python giga_brain_wbc/scripts/download_release.py --training-data
    python giga_brain_wbc/scripts/download_release.py \
        --checkpoint unitree_g1_model
    python giga_brain_wbc/scripts/download_release.py --planner
    python giga_brain_wbc/scripts/download_release.py --all \
        --project-repo your-org/your-release
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile
import time
from pathlib import Path, PurePosixPath

DEFAULT_PROJECT_REPO = "open-gigaai/GigaBrain-WBC-0.5-TerrainData"
DEFAULT_CHECKPOINT_REPO = "open-gigaai/GigaBrain-WBC-0.5"
PROJECT_REPO_ENV = "GIGA_BRAIN_WBC_HF_REPO"
DATA_REPO_ENV = "GIGA_BRAIN_WBC_DATA_REPO"
CHECKPOINT_REPO_ENV = "GIGA_BRAIN_WBC_CHECKPOINT_REPO"
PLANNER_REPO = "nvidia/GEAR-SONIC"
PLANNER_FILE = "planner_sonic.onnx"
PLANNER_DESTINATION = "deploy/unitree_g1/models/planner.onnx"
PROJECT_REVISION_ENV = "GIGA_BRAIN_WBC_HF_REVISION"
DOWNLOAD_RETRIES_ENV = "GIGA_BRAIN_WBC_DOWNLOAD_RETRIES"
DEFAULT_DOWNLOAD_RETRIES = 5
DEFAULT_REVISION = "main"
# The public release ships two ready-to-run models: the unified G1 policy and
# the Maker L01 teleoperation policy.  Older stage names are still accepted so
# existing instructions keep working.
CHECKPOINT_STAGES = ("unitree_g1_model", "maker_l01_model")
CHECKPOINT_STAGE_ALIASES = {
    "tracking": "unitree_g1_model",
    "recovery": "unitree_g1_model",
    "recovery_terrain": "unitree_g1_model",
    "terrain_recovery": "unitree_g1_model",
    "l01": "maker_l01_model",
}
# Hub folders that predate the public stage names stay reachable as fallbacks.
CHECKPOINT_REMOTE_STAGE_ALIASES = {"unitree_g1_model": ("terrain_recovery", "recovery_terrain")}

# The release contract: one archive per download switch.  Each archive unpacks
# to repository-relative paths, so the on-disk layout is identical to the tree
# the training and evaluation code reads.
DATA_BUNDLES = {
    "training-data": {
        "archive": "bundles/data.tar",
        "destinations": ("data/data_terrain", "data/data_exclude"),
    },
    "benchmark-data": {
        "archive": "bundles/evaluation_data.tar",
        "destinations": ("evaluation/data/terrain",),
    },
}
# A released stage is immediately usable for evaluation/deployment: no Isaac
# Lab export step is required.  The raw checkpoint and config remain available
# for users who want to continue training.  Locally, the ONNX pair lives under
# ``exported/`` exactly like a training export, so released and user policies
# share one input form: models/release/<stage>/exported/policy or
# <run>/exported/model_step_XXXXXX.
CHECKPOINT_FILES = (
    "checkpoint.pt",
    "model_config.yaml",
    "exported/policy_encoder.onnx",
    "exported/policy_decoder.onnx",
)
# The Maker L01 policy ships as flat ONNX files: the AMP locomotion policy plus
# the teleoperation encoder/decoder pair.
MAKER_L01_CHECKPOINT_FILES = (
    "amp_terrain.onnx",
    "policy_encoder.onnx",
    "policy_decoder.onnx",
)
CHECKPOINT_FILES_BY_STAGE = {"maker_l01_model": MAKER_L01_CHECKPOINT_FILES}


def checkpoint_files(stage: str) -> tuple[str, ...]:
    """Return the required files for one released stage."""
    return CHECKPOINT_FILES_BY_STAGE.get(stage, CHECKPOINT_FILES)


# Older Hub releases keep the two ONNX files at the stage root; map them into
# the unified local export layout while downloading.  If the Hub release
# already uses ``exported/``, that path is tried first.
CHECKPOINT_REMOTE_FILES = {
    "checkpoint.pt": "checkpoint.pt",
    "model_config.yaml": "model_config.yaml",
    "exported/policy_encoder.onnx": "policy_encoder.onnx",
    "exported/policy_decoder.onnx": "policy_decoder.onnx",
}

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
# Extraction bookkeeping lives outside the data trees so ``git status`` and the
# published layout stay untouched; ``.cache/`` is already ignored.
ARCHIVE_CACHE = REPOSITORY_ROOT / ".cache" / "giga_brain_wbc"


def checkpoint_destination_complete(stage: str) -> bool:
    destination_root = REPOSITORY_ROOT / "models" / "release" / stage
    return all((destination_root / filename).is_file() for filename in checkpoint_files(stage))


def _hf_client():
    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError as error:
        raise RuntimeError(
            "huggingface_hub is required for downloads; install it with "
            "`python -m pip install -e '.[download]'`."
        ) from error
    return HfApi, hf_hub_download


def _token(explicit: str | None) -> str | None:
    return explicit or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _count_files(root: Path) -> int:
    if not root.is_dir():
        return 0
    return sum(1 for path in root.rglob("*") if path.is_file())


def _marker_path(archive: str) -> Path:
    return ARCHIVE_CACHE / f"{PurePosixPath(archive).stem}.extracted.json"


def _bundle_is_extracted(bundle: dict) -> bool:
    """Report whether a bundle is already on disk, by comparing file counts.

    A marker alone would not notice a half-deleted tree, so the recorded counts
    are re-checked. The check is cheap relative to a 459 MB re-download.
    """
    marker = _marker_path(bundle["archive"])
    try:
        recorded = json.loads(marker.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    counts = recorded.get("files")
    if not isinstance(counts, dict) or set(counts) != set(bundle["destinations"]):
        return False
    return all(_count_files(REPOSITORY_ROOT / name) == counts[name] for name in bundle["destinations"])


def _find_archive(api, repo_id: str, archive: str, revision: str, token: str | None):
    """Locate an archive in the data repository and return its Hub checksum."""
    last_error: Exception | None = None
    for repo_type in ("dataset", "model"):
        try:
            info = api.repo_info(
                repo_id=repo_id, repo_type=repo_type, revision=revision, token=token, files_metadata=True
            )
        except Exception as error:  # noqa: BLE001 - try the other repository type
            last_error = error
            continue
        for sibling in info.siblings:
            if sibling.rfilename == archive:
                return repo_type, sibling.lfs.sha256 if sibling.lfs is not None else None
        last_error = RuntimeError(f"{repo_id}@{revision} does not contain {archive!r}")
    raise RuntimeError(f"Could not inspect {repo_id!r}: {last_error}") from last_error


def _download_archive(
    repo_id: str, repo_type: str, archive: str, revision: str, token: str | None, attempts: int
) -> Path:
    """Fetch one archive, retrying when the connection drops mid-transfer."""
    _, hf_hub_download = _hf_client()
    attempts = max(1, attempts)
    for attempt in range(1, attempts + 1):
        try:
            return Path(
                hf_hub_download(
                    repo_id=repo_id,
                    repo_type=repo_type,
                    filename=archive,
                    revision=revision,
                    token=token,
                )
            )
        except Exception as error:  # noqa: BLE001 - retried below, then re-raised
            if attempt == attempts:
                raise RuntimeError(
                    f"Could not download {repo_id}/{archive} after {attempts} attempt(s): {error}"
                ) from error
            delay = min(30, 2**attempt)
            print(f"  transfer interrupted ({type(error).__name__}: {error}); retrying in {delay}s")
            time.sleep(delay)
    raise AssertionError("unreachable")


def _extract_archive(archive: Path, root: Path) -> int:
    """Extract a release archive under ``root``, rejecting unsafe members."""
    root = root.resolve()
    with tarfile.open(archive) as tar:
        members = []
        for member in tar.getmembers():
            if not (member.isfile() or member.isdir()):
                raise RuntimeError(f"Refusing non-regular archive member: {member.name!r}")
            relative = PurePosixPath(member.name)
            if relative.is_absolute() or ".." in relative.parts:
                raise RuntimeError(f"Refusing unsafe archive member: {member.name!r}")
            if not (root / Path(*relative.parts)).resolve().is_relative_to(root):
                raise RuntimeError(f"Refusing archive member outside the repository: {member.name!r}")
            members.append(member)
        try:
            tar.extractall(root, members=members, filter="data")
        except TypeError:  # Python without the extraction filter
            tar.extractall(root, members=members)
    return sum(1 for member in members if member.isfile())


def _copy_cached_file(cached: str | Path, destination: Path, force: bool) -> bool:
    """Copy a Hub cache entry atomically; return whether it was copied."""
    destination = destination.expanduser().resolve()
    if destination.exists() and not force:
        print(f"  (exists) {destination}")
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{destination.name}.", suffix=".part", dir=destination.parent, delete=False
        ) as output:
            temporary = Path(output.name)
            with Path(cached).open("rb") as source:
                shutil.copyfileobj(source, output)
        os.replace(temporary, destination)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"  -> {destination}")
    return True


def _component_repo(value: str | None, environment: str, fallback: str | None, component: str) -> str:
    repo_id = value or os.environ.get(environment) or fallback
    if not repo_id:
        raise RuntimeError(
            f"A project Hugging Face repository is required for {component}. "
            f"Pass the matching option or set {environment}."
        )
    return repo_id


def download_data_bundle(
    repo_id: str, revision: str, key: str, token: str | None, force: bool, retries: int
) -> int:
    """Download one release archive and extract it over the repository root."""
    bundle = DATA_BUNDLES[key]
    archive = bundle["archive"]
    if not force and _bundle_is_extracted(bundle):
        for name in bundle["destinations"]:
            print(f"  (exists) {REPOSITORY_ROOT / name}")
        return 0
    HfApi, _ = _hf_client()
    repo_type, remote_sha = _find_archive(HfApi(), repo_id, archive, revision, token)
    print(f"  Downloading {repo_id}/{archive}")
    cached = _download_archive(repo_id, repo_type, archive, revision, token, retries)
    local_sha = _sha256_file(cached)
    if remote_sha is not None and local_sha != remote_sha:
        raise RuntimeError(f"Checksum mismatch for {archive}: expected {remote_sha}, got {local_sha}")
    print(f"  Extracting {archive}")
    members = _extract_archive(cached, REPOSITORY_ROOT)
    counts = {name: _count_files(REPOSITORY_ROOT / name) for name in bundle["destinations"]}
    marker = _marker_path(archive)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(
        json.dumps({"archive": archive, "sha256": local_sha, "members": members, "files": counts}, indent=2) + "\n"
    )
    for name in bundle["destinations"]:
        print(f"  -> {REPOSITORY_ROOT / name} ({counts[name]} files)")
    return sum(counts.values())


def download_checkpoint(repo_id: str, revision: str, stage: str, token: str | None, force: bool) -> int:
    """Download one complete, ready-to-run released stage."""
    destination_root = REPOSITORY_ROOT / "models" / "release" / stage
    required_files = checkpoint_files(stage)
    if not force and checkpoint_destination_complete(stage):
        for filename in required_files:
            print(f"  (exists) {destination_root / filename}")
        return 0
    _, hf_hub_download = _hf_client()
    remote_stages = [stage, *CHECKPOINT_REMOTE_STAGE_ALIASES.get(stage, ())]
    last_error: Exception | None = None
    # Select one complete remote stage before copying anything. This prevents
    # a partially migrated Hub repository from mixing files from two stages.
    for remote_stage in remote_stages:
        for repo_type in ("model", "dataset"):
            cached_files: dict[str, str] = {}
            try:
                for filename in required_files:
                    destination = destination_root / filename
                    if destination.is_file() and not force:
                        print(f"  (exists) {destination}")
                        continue
                    remote_names = tuple(
                        dict.fromkeys(
                            (
                                f"checkpoints/{remote_stage}/{filename}",
                                f"checkpoints/{remote_stage}/{CHECKPOINT_REMOTE_FILES.get(filename, filename)}",
                            )
                        )
                    )
                    download_error: Exception | None = None
                    for remote_name in remote_names:
                        print(f"  Downloading checkpoint {remote_name}")
                        try:
                            cached_files[filename] = hf_hub_download(
                                repo_id=repo_id,
                                repo_type=repo_type,
                                filename=remote_name,
                                revision=revision,
                                token=token,
                            )
                            break
                        except Exception as error:  # noqa: BLE001 - try the alternate layout
                            download_error = error
                    else:
                        raise download_error or RuntimeError(
                            f"Could not download checkpoints/{remote_stage}/{filename}"
                        )
            except Exception as error:  # noqa: BLE001 - retry aliases and repo types
                last_error = error
                continue
            copied = 0
            for filename in required_files:
                if filename in cached_files:
                    copied += _copy_cached_file(cached_files[filename], destination_root / filename, force)
            return copied
    raise RuntimeError(
        f"Could not download the complete checkpoints/{stage}/ release from {repo_id}: {last_error}"
    ) from last_error


def download_planner(revision: str, token: str | None, destination: Path, force: bool) -> int:
    """Download NVIDIA's planner ONNX artifact."""
    destination = destination.expanduser().resolve()
    if destination.is_file() and not force:
        print(f"  (exists) {destination}")
        return 0
    _, hf_hub_download = _hf_client()
    print(f"  Downloading {PLANNER_REPO}/{PLANNER_FILE}")
    cached = hf_hub_download(
        repo_id=PLANNER_REPO,
        filename=PLANNER_FILE,
        revision=revision,
        token=token,
    )
    return int(_copy_cached_file(cached, destination, force))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--project-repo",
        help=f"Common project HF repo (default: ${PROJECT_REPO_ENV} or {DEFAULT_PROJECT_REPO})",
    )
    parser.add_argument("--data-repo", help=f"HF repo for data (default: ${DATA_REPO_ENV} or --project-repo)")
    parser.add_argument(
        "--checkpoint-repo",
        help=f"HF repo for checkpoints (default: ${CHECKPOINT_REPO_ENV} or --project-repo)",
    )
    parser.add_argument("--revision", default=os.environ.get(PROJECT_REVISION_ENV, DEFAULT_REVISION))
    parser.add_argument("--token", help="HF token; defaults to HF_TOKEN or HUGGINGFACE_HUB_TOKEN")
    parser.add_argument("--training-data", action="store_true", help="Download and extract the data/ training tree")
    parser.add_argument(
        "--benchmark-data", action="store_true", help="Download and extract the evaluation/data/ tree"
    )
    parser.add_argument(
        "--checkpoint",
        action="append",
        choices=CHECKPOINT_STAGES + tuple(CHECKPOINT_STAGE_ALIASES),
        metavar="STAGE",
        help="Download a released model; repeatable (older stage names are aliases)",
    )
    parser.add_argument("--planner", action="store_true", help="Download NVIDIA's official SONIC planner")
    parser.add_argument("--all", action="store_true", help="Download both data trees, all checkpoints, and the planner")
    parser.add_argument("--force", action="store_true", help="Replace existing files")
    parser.add_argument("--dry-run", action="store_true", help="Print the release plan without contacting Hugging Face")
    parser.add_argument("--planner-output", type=Path, default=REPOSITORY_ROOT / PLANNER_DESTINATION)
    return parser.parse_args()


def main() -> int:
    # Progress must be visible when output is redirected to a log file, which is
    # the common way to run a multi-thousand-file transfer.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    args = parse_args()
    stages = list(dict.fromkeys(CHECKPOINT_STAGE_ALIASES.get(stage, stage) for stage in (args.checkpoint or [])))
    if args.all:
        args.training_data = args.benchmark_data = args.planner = True
        stages = list(CHECKPOINT_STAGES)
    if not (args.training_data or args.benchmark_data or stages or args.planner):
        print("Select --training-data, --benchmark-data, --checkpoint STAGE, --planner, or --all.", file=sys.stderr)
        return 2

    data_requested = args.training_data or args.benchmark_data
    checkpoint_requested = bool(stages)
    checkpoint_needs_remote = checkpoint_requested and (
        args.force or any(not checkpoint_destination_complete(stage) for stage in stages)
    )
    try:
        common_repo = args.project_repo or os.environ.get(PROJECT_REPO_ENV) or DEFAULT_PROJECT_REPO
        data_repo = _component_repo(args.data_repo, DATA_REPO_ENV, common_repo, "data") if data_requested else None
        checkpoint_repo = (
            _component_repo(args.checkpoint_repo, CHECKPOINT_REPO_ENV, DEFAULT_CHECKPOINT_REPO, "checkpoints")
            if checkpoint_needs_remote
            else None
        )
    except RuntimeError as error:
        print(f"Download failed: {error}", file=sys.stderr)
        return 1
    token = _token(args.token)

    if data_requested:
        print(f"Data repository: {data_repo}")
    if checkpoint_needs_remote:
        print(f"Checkpoint repository: {checkpoint_repo}")
    print(f"Project revision: {args.revision}")
    if args.training_data:
        print(f"  training-data -> {', '.join(DATA_BUNDLES['training-data']['destinations']) } (from {DATA_BUNDLES['training-data']['archive']})")
    if args.benchmark_data:
        print(f"  benchmark-data -> {', '.join(DATA_BUNDLES['benchmark-data']['destinations'])} (from {DATA_BUNDLES['benchmark-data']['archive']})")
    for stage in stages:
        print(f"  checkpoint:{stage} -> models/release/{stage}/")
    if args.planner:
        print(f"  planner -> {args.planner_output.expanduser().resolve()}")
    if args.dry_run:
        return 0

    try:
        copied = 0
        retries = max(1, int(os.environ.get(DOWNLOAD_RETRIES_ENV, DEFAULT_DOWNLOAD_RETRIES)))
        if args.training_data:
            copied += download_data_bundle(data_repo, args.revision, "training-data", token, args.force, retries)
        if args.benchmark_data:
            copied += download_data_bundle(data_repo, args.revision, "benchmark-data", token, args.force, retries)
        for stage in stages:
            copied += download_checkpoint(checkpoint_repo, args.revision, stage, token, args.force)
        if args.planner:
            copied += download_planner("main", token, args.planner_output, args.force)
    except Exception as error:  # noqa: BLE001 - render a concise CLI error
        print(f"Download failed: {error}", file=sys.stderr)
        return 1

    print(f"Downloaded or verified {copied} file(s).")
    if args.training_data:
        print("Next step: python giga_brain_wbc/scripts/check_data.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
