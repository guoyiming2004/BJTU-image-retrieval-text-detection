#!/usr/bin/env bash
set -euo pipefail

# ==============================
# Path Resolution
# ==============================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ENV_PATH="${PROJECT_ROOT}/.conda-mmocr-dbnet"
CONFIG_PATH="${PROJECT_ROOT}/repro/configs/mmocr/dbnet_resnet18_jiaoda.py"
WORK_DIR="${1:-${PROJECT_ROOT}/repro/artifacts/mmocr_dbnet_train}"

# ==============================
# Training Entry
# ==============================

shift || true

conda run -p "${ENV_PATH}" python \
  "${PROJECT_ROOT}/third_party/mmocr-main/tools/train.py" \
  "${CONFIG_PATH}" \
  --work-dir "${WORK_DIR}" \
  "$@"
