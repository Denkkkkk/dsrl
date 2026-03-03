#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

TARGET="${TARGET:-${ROOT_DIR}/datasets/handover_cube_wj}"

if [ ! -d "$TARGET/.git" ]; then
  mkdir -p "$(dirname "$TARGET")"
  GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/datasets/zhou410/handover_cube_wj "$TARGET"
fi

cd "$TARGET"
git lfs pull --include "*.hdf5"
