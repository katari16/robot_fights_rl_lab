#!/usr/bin/env bash
set -euo pipefail

# Link the released Maker L01 policies into each Mod's assets folder.
#
# A Mod may only load files from its own ``assets/`` directory, so the release
# files under ``models/release/maker_l01_model`` are referenced through relative
# symlinks instead of being copied. ``colcon build --symlink-install`` keeps
# these links intact rather than expanding the binaries.

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
release_dir="$repo_root/models/release/maker_l01_model"
mods_dir="$repo_root/deploy/maker_l01/src/maker_l01_controller/mods"

links=(
  "com.maker.giga_wbc:policy_encoder.onnx"
  "com.maker.giga_wbc:policy_decoder.onnx"
  "com.maker.basic_actions:amp_terrain.onnx"
)

missing=0
for entry in "${links[@]}"; do
  mod="${entry%%:*}"
  file="${entry##*:}"
  target="$release_dir/$file"
  if [[ ! -f "$target" ]]; then
    echo "Missing release file: $target" >&2
    missing=1
    continue
  fi
  assets_dir="$mods_dir/$mod/assets"
  mkdir -p "$assets_dir"
  relative="$(realpath --relative-to="$assets_dir" "$target")"
  ln -sfn "$relative" "$assets_dir/$file"
  echo "linked $mod/assets/$file -> $relative"
done

if ((missing)); then
  echo "Download the L01 release first:" >&2
  echo "  python giga_brain_wbc/scripts/download_release.py --checkpoint maker_l01_model" >&2
  exit 1
fi
