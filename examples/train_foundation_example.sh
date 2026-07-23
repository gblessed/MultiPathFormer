#!/usr/bin/env bash
set -euo pipefail

python scripts/train_foundation.py \
  --config configs/foundation_27scenarios.yaml \
  --checkpoint-dir checkpoints \
  --artifact-dir weights
