#!/usr/bin/env bash
# Create/update conda env and start training.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CONFIG="${CONFIG:-configs/tiny.yaml}"
OUTPUT="${OUTPUT:-runs/tiny}"

echo "Training with config=$CONFIG output=$OUTPUT"
tinyworld-train --config "$CONFIG" --output "$OUTPUT" "$@"
