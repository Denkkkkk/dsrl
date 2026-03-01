#!/usr/bin/env bash
set -euo pipefail

# Download handover_cube_wj episodes one-by-one without git-lfs.
# - Skips files that are already valid HDF5
# - Resumes partial downloads
# - Replaces git-lfs pointer files with real data files

BASE_URL="https://huggingface.co/datasets/zhou410/handover_cube_wj/resolve/main"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_OUT_DIR="${SCRIPT_DIR}/datasets/handover_cube_wj"
OUT_DIR="${1:-${DEFAULT_OUT_DIR}}"
START_IDX="${2:-0}"
END_IDX="${3:-39}"

if ! command -v curl >/dev/null 2>&1; then
  echo "Error: curl not found. Please install curl first."
  exit 1
fi

mkdir -p "${OUT_DIR}"

echo "Output dir: ${OUT_DIR}"
echo "Range: episode_${START_IDX}.hdf5 .. episode_${END_IDX}.hdf5"

is_valid_hdf5() {
  local file="$1"
  [[ -f "${file}" ]] || return 1
  local sig
  sig="$(dd if="${file}" bs=1 count=8 2>/dev/null | xxd -p -c 256 || true)"
  [[ "${sig}" == "894844460d0a1a0a" ]]
}

expected_size_from_pointer() {
  local file="$1"
  [[ -f "${file}" ]] || return 1
  awk '/^size [0-9]+$/ {print $2; exit}' "${file}" 2>/dev/null || true
}

for ((i=START_IDX; i<=END_IDX; i++)); do
  name="episode_${i}.hdf5"
  dst="${OUT_DIR}/${name}"
  tmp="${OUT_DIR}/${name}.part"
  url="${BASE_URL}/${name}?download=true"

  if is_valid_hdf5 "${dst}"; then
    size_now="$(stat -c%s "${dst}")"
    echo "[SKIP] ${name} already downloaded (${size_now} bytes)"
    continue
  fi

  expected_size="$(expected_size_from_pointer "${dst}")"
  if [[ -n "${expected_size}" ]]; then
    echo "[INFO] ${name} expected size from pointer: ${expected_size} bytes"
  fi

  echo "[DL ] ${name}"
  # Resume from tmp if it exists; if not, start new.
  curl -fL --retry 8 --retry-delay 5 --connect-timeout 20 -C - -o "${tmp}" "${url}"

  if ! is_valid_hdf5 "${tmp}"; then
    echo "[ERR] ${name} downloaded file is not valid HDF5: ${tmp}"
    exit 1
  fi

  if [[ -n "${expected_size}" ]]; then
    actual_size="$(stat -c%s "${tmp}")"
    if [[ "${actual_size}" != "${expected_size}" ]]; then
      echo "[WARN] ${name} size mismatch: expected=${expected_size}, actual=${actual_size}"
      echo "[WARN] Keep going because HDF5 signature is valid."
    fi
  fi

  mv -f "${tmp}" "${dst}"
  final_size="$(stat -c%s "${dst}")"
  echo "[OK ] ${name} (${final_size} bytes)"
done

echo "Done."
