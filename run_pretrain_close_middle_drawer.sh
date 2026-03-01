#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/lidongquan/.conda/envs/dsrl/bin/python}"

INPUT_DIR="${INPUT_DIR:-${ROOT_DIR}/datasets/close_the_middle_drawer}"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/datasets/close_the_middle_drawer_dppo}"
MAX_EPISODES="${MAX_EPISODES:-10}"
EPOCHS="${EPOCHS:-3500}"
MAX_UPDATES="${MAX_UPDATES:-3500}"

TRAIN_NPZ_NAME="train_${MAX_EPISODES}ep.npz"
NORM_NPZ_NAME="normalization_${MAX_EPISODES}ep.npz"

echo "[1/2] Convert HDF5 episodes -> NPZ (${MAX_EPISODES} episodes)"
"${PYTHON_BIN}" "${ROOT_DIR}/convert_close_drawer_to_dppo_npz.py" \
  --input-dir "${INPUT_DIR}" \
  --output-dir "${OUT_DIR}" \
  --max-episodes "${MAX_EPISODES}" \
  --output-name "${TRAIN_NPZ_NAME}" \
  --normalization-name "${NORM_NPZ_NAME}" \
  --normalize

echo "[2/2] Train diffusion policy from scratch"
cd "${ROOT_DIR}/dppo"
"${PYTHON_BIN}" script/run.py \
  --config-name=pre_diffusion_mlp \
  --config-dir=cfg/aloha/pretrain/close_middle_drawer \
  train_dataset_path="${OUT_DIR}/${TRAIN_NPZ_NAME}" \
  train.n_epochs="${EPOCHS}" \
  train.max_updates="${MAX_UPDATES}" \
  train.lr_scheduler.first_cycle_steps="${EPOCHS}" \
  train_dataset.max_n_episodes="${MAX_EPISODES}"
