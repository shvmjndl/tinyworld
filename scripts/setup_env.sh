#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if ! command -v conda &>/dev/null; then
  echo "conda not found." >&2
  exit 1
fi

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"

if conda env list | awk '{print $1}' | grep -qx tinyworld; then
  conda env update -n tinyworld -f environment.yml --prune
else
  conda env create -f environment.yml
fi

conda activate tinyworld
pip install -e .
echo "Ready. Activate with: conda activate tinyworld"
