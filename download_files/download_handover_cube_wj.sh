#!/usr/bin/env bash
set -euo pipefail

TARGET="/home/lidongquan/lidongquan-data/dsrl/datasets/handover_cube_wj"

if [ ! -d "$TARGET/.git" ]; then
  mkdir -p "$(dirname "$TARGET")"
  GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/datasets/zhou410/handover_cube_wj "$TARGET"
fi

cd "$TARGET"
git lfs pull --include "*.hdf5"