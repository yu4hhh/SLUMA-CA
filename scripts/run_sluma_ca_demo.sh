#!/usr/bin/env bash
# Quick CPU smoke test of SLUMA-CA conflict-aware recalibration on synthetic logits.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

"${PYTHON_BIN}" "${REPO_ROOT}/src/sluma/sluma_ca.py" \
    --input "${REPO_ROOT}/examples/dummy_sluma_ca_logits.json"
