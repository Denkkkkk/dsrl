#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -d "${SCRIPT_DIR}/diffusion_policy" ]]; then
  ROOT_DIR="${SCRIPT_DIR}"
elif [[ -d "${SCRIPT_DIR}/../diffusion_policy" ]]; then
  ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
else
  echo "Cannot locate repo root from script directory: ${SCRIPT_DIR}" >&2
  exit 1
fi
if [[ -z "${PYTHON_BIN:-}" ]]; then
  if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
  else
    PYTHON_BIN="python"
  fi
fi

INPUT_DIR="${INPUT_DIR:-${ROOT_DIR}/datasets/close_the_lowest_drawer}"
MAX_EPISODES="${MAX_EPISODES:-10}"
MAX_UPDATES="${MAX_UPDATES:-3500}"
DEVICE="${DEVICE:-cuda:0}"
TRAIN_BS="${TRAIN_BS:-256}"
TRAIN_WORKERS="${TRAIN_WORKERS:-8}"
VAL_WORKERS="${VAL_WORKERS:-4}"
USE_WANDB="${USE_WANDB:-true}"
RUN_TS="$(date +%Y%m%d_%H%M%S)"
RUN_NAME="${RUN_NAME:-table8_aloha_close_lowest_diffusion_transformer_hybrid_camhighlow_qpos_rel_ddim}"
RUN_DIR="${RUN_DIR:-${ROOT_DIR}/logs/aloha-pretrain/${RUN_NAME}}"
ALLOW_RUN_DIR_REUSE="${ALLOW_RUN_DIR_REUSE:-false}"

resolve_run_dir_conflict() {
  local desired_dir="$1"
  local run_ts="$2"
  local candidate_dir="$desired_dir"
  local suffix=1

  if [[ "${ALLOW_RUN_DIR_REUSE}" == "true" || ! -e "${desired_dir}" ]]; then
    printf '%s\n' "${desired_dir}"
    return 0
  fi

  candidate_dir="${desired_dir}_${run_ts}"
  while [[ -e "${candidate_dir}" ]]; do
    candidate_dir="${desired_dir}_${run_ts}_${suffix}"
    suffix=$((suffix + 1))
  done
  printf '%s\n' "${candidate_dir}"
}

REQUESTED_RUN_DIR="${RUN_DIR}"
RUN_DIR="$(resolve_run_dir_conflict "${RUN_DIR}" "${RUN_TS}")"

if [[ ! -d "${INPUT_DIR}" ]]; then
  echo "Dataset directory not found: ${INPUT_DIR}" >&2
  exit 1
fi

if [[ "${RUN_DIR}" != "${REQUESTED_RUN_DIR}" ]]; then
  echo "Run directory already exists: ${REQUESTED_RUN_DIR}"
  echo "Using fresh run directory instead: ${RUN_DIR}"
fi

echo "[0/2] Preflight dependency check"
"${PYTHON_BIN}" - <<'PY'
import importlib
import numpy as np

mods = [
    "diffusers",
    "huggingface_hub",
    "zarr",
    "numcodecs",
    "av",
    "matplotlib",
    "robomimic",
]
for m in mods:
    importlib.import_module(m)

if int(np.__version__.split(".")[0]) >= 2:
    raise RuntimeError(
        f"Detected numpy={np.__version__}. "
        "This pipeline requires numpy<2 due binary deps in robomimic/matplotlib."
    )
print("Preflight OK")
PY

echo "[1/2] Start diffusion_policy training (Table-8 cam_high+cam_low+qpos, relative-qpos action target, DDIM sampling)"
echo "Output directory: ${RUN_DIR}"
cd "${ROOT_DIR}/diffusion_policy"

if [[ "${USE_WANDB}" == "true" ]]; then
  WANDB_MODE="online"
else
  WANDB_MODE="disabled"
fi

"${PYTHON_BIN}" train.py \
  --config-name=train_diffusion_transformer_aloha_table8_imgqpos_rel \
  task=aloha_close_lowest_cam_high_low_qpos_rel \
  task.dataset_path="${INPUT_DIR}" \
  task.dataset.max_train_episodes="${MAX_EPISODES}" \
  dataloader.batch_size="${TRAIN_BS}" \
  dataloader.num_workers="${TRAIN_WORKERS}" \
  dataloader.persistent_workers=$([[ "${TRAIN_WORKERS}" -gt 0 ]] && echo true || echo false) \
  val_dataloader.batch_size="${TRAIN_BS}" \
  val_dataloader.num_workers="${VAL_WORKERS}" \
  val_dataloader.persistent_workers=$([[ "${VAL_WORKERS}" -gt 0 ]] && echo true || echo false) \
  training.device="${DEVICE}" \
  training.max_updates="${MAX_UPDATES}" \
  optimizer.learning_rate=3e-4 \
  training.lr_warmup_steps=0 \
  logging.mode="${WANDB_MODE}" \
  hydra.run.dir="${RUN_DIR}"

echo "[2/2] Verify outputs"
if [[ ! -f "${RUN_DIR}/checkpoints/state_${MAX_UPDATES}.ckpt" ]]; then
  echo "Missing exact-step checkpoint: ${RUN_DIR}/checkpoints/state_${MAX_UPDATES}.ckpt" >&2
  exit 2
fi
if [[ ! -f "${RUN_DIR}/used_files.json" ]]; then
  echo "Missing used_files.json: ${RUN_DIR}/used_files.json" >&2
  exit 3
fi

echo "Done."
echo "Checkpoint: ${RUN_DIR}/checkpoints/state_${MAX_UPDATES}.ckpt"
echo "Used files: ${RUN_DIR}/used_files.json"
