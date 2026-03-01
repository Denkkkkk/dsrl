#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/lidongquan/.conda/envs/dsrl/bin/python}"

INPUT_DIR="${INPUT_DIR:-${ROOT_DIR}/datasets/close_the_lowest_drawer}"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/datasets/close_the_lowest_drawer_dppo}"
MAX_EPISODES="${MAX_EPISODES:-10}"
MAX_UPDATES="${MAX_UPDATES:-3500}"
N_EPOCHS="${N_EPOCHS:-3500}"
DEVICE="${DEVICE:-cuda}"
TRAIN_NUM_WORKERS="${TRAIN_NUM_WORKERS:-0}"
RUN_NAME="${RUN_NAME:-close_lowest_drawer_pre_diffusion_mlp_ta4_td20_ep3500}"
DEFAULT_LOGDIR="${ROOT_DIR}/logs/aloha-pretrain/\${name}/\${now:%Y-%m-%d}_\${now:%H-%M-%S}_\${seed}"
LOGDIR="${LOGDIR:-${DEFAULT_LOGDIR}}"

TRAIN_NPZ_NAME="train_${MAX_EPISODES}ep.npz"
NORM_NPZ_NAME="normalization_${MAX_EPISODES}ep.npz"

echo "[1/3] Convert HDF5 episodes -> NPZ (${MAX_EPISODES} valid episodes, skip bad files)"
"${PYTHON_BIN}" "${ROOT_DIR}/convert_close_drawer_to_dppo_npz.py" \
  --input-dir "${INPUT_DIR}" \
  --output-dir "${OUT_DIR}" \
  --max-episodes "${MAX_EPISODES}" \
  --output-name "${TRAIN_NPZ_NAME}" \
  --normalization-name "${NORM_NPZ_NAME}" \
  --normalize

echo "[2/3] Validate converted NPZ content"
"${PYTHON_BIN}" - <<PY
import numpy as np
from pathlib import Path

out = Path("${OUT_DIR}")
train = np.load(out / "${TRAIN_NPZ_NAME}", allow_pickle=False)
norm = np.load(out / "${NORM_NPZ_NAME}", allow_pickle=True)

assert {"states", "actions", "rewards", "terminals", "traj_lengths"}.issubset(train.files), train.files
assert {"obs_min", "obs_max", "action_min", "action_max", "used_files"}.issubset(norm.files), norm.files
assert len(train["traj_lengths"]) == ${MAX_EPISODES}, train["traj_lengths"].shape
assert train["states"].shape[1] == 28, train["states"].shape
assert train["actions"].shape[1] == 14, train["actions"].shape

used = [Path(x).name for x in norm["used_files"].tolist()]
print("used_files:", used)
print("states shape:", train["states"].shape, "actions shape:", train["actions"].shape)
print("CHECK: PASS")
PY

echo "[3/3] Train diffusion policy from scratch (exact ${MAX_UPDATES} updates)"
cd "${ROOT_DIR}/dppo"
"${PYTHON_BIN}" script/run.py \
  --config-name=pre_diffusion_mlp \
  --config-dir=cfg/aloha/pretrain/close_middle_drawer \
  train_dataset_path="${OUT_DIR}/${TRAIN_NPZ_NAME}" \
  train.max_updates="${MAX_UPDATES}" \
  train.n_epochs="${N_EPOCHS}" \
  train.lr_scheduler.first_cycle_steps="${MAX_UPDATES}" \
  +train.num_workers="${TRAIN_NUM_WORKERS}" \
  train_dataset.max_n_episodes="${MAX_EPISODES}" \
  device="${DEVICE}" \
  name="${RUN_NAME}" \
  logdir="${LOGDIR}"
