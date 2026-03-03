#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

OUT="${OUT:-${ROOT_DIR}/datasets/close_the_middle_drawer}"
mkdir -p "$OUT"

curl -sL "https://huggingface.co/api/datasets/zhou410/close_lower_dawer1/tree/main?recursive=1" \
| jq -r '.[] | select(.type=="file" and (.path|endswith(".hdf5"))) | "\(.path)\t\(.size)"' \
| while IFS=$'\t' read -r p sz; do
  out="$OUT/$p"
  mkdir -p "$(dirname "$out")"

  if [ -f "$out" ] && [ "$(stat -c%s "$out" 2>/dev/null)" = "$sz" ]; then
    echo "[SKIP] $p ($sz bytes)"
    continue
  fi

  echo "[DL] $p"
  wget -c -O "$out" "https://huggingface.co/datasets/zhou410/close_lower_dawer1/resolve/main/$p?download=true"
done
