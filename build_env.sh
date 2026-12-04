#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
SCRIPTS_DIR="${PROJECT_ROOT}/scripts"
ENV_DIR="${PROJECT_ROOT}/.venv-espada-pipeline"
OUTPUT_PATH="${PROJECT_ROOT}/environments/pipeline.env"

FORCE=false

SCRIPTS=(
    "setup/external.sh"
    "setup/install_environment.sh"
    "setup/runtime_config.sh"
)

error() {
    echo "[ERROR] $1" >&2
    exit 1
}

usage() {
    cat <<EOF
Usage: $(basename "$0") [--force]

By default, completed stages are validated and skipped.
Use --force to run every stage again.
EOF
}

parse_arguments() {
    if [[ $# -gt 1 ]]; then
        usage >&2
        exit 2
    fi

    case "${1:-}" in
        "")
            ;;
        --force)
            FORCE=true
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            usage >&2
            exit 2
            ;;
    esac
}

check_external_stage() {
    bash "$SCRIPTS_DIR/setup/external.sh" --check "$PROJECT_ROOT" >/dev/null
}

check_environment_stage() {
    local python_bin="${ENV_DIR}/bin/python"

    [[ -f "${ENV_DIR}/pyvenv.cfg" && -x "$python_bin" ]] || return 1

    "$python_bin" - <<'PY' >/dev/null 2>&1
import importlib
import os
import torch

required_modules = [
    "espada_pipeline",
    "mmcv",
    "mmdet",
    "mmyolo",
    "depth_anything_3",
]

for module_name in required_modules:
    importlib.import_module(module_name)

importlib.import_module("mmcv._ext")
mmcv_ops = importlib.import_module("mmcv.ops")
getattr(mmcv_ops, "nms")

if torch.__version__.split("+")[0] != "2.6.0":
    raise RuntimeError("Unexpected PyTorch version")

if os.environ.get("ESPADA_BUILD_ONLY") != "1" and not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable")
PY
}

check_configuration_stage() {
    [[ -s "$OUTPUT_PATH" ]] || return 1
}

stage_is_complete() {
    case "$1" in
        setup/external.sh)
            check_external_stage
            ;;
        setup/install_environment.sh)
            check_environment_stage
            ;;
        setup/runtime_config.sh)
            check_configuration_stage
            ;;
        *)
            return 1
            ;;
    esac
}

parse_arguments "$@"

[[ "$(uname -s)" == Linux ]] || error "Annotation setup requires Linux with CUDA 12.4. Use the README's offline dry-run on other platforms."
command -v nvcc >/dev/null || error "CUDA toolkit not found (nvcc). Install CUDA 12.4 before setup."
if [[ "${ESPADA_BUILD_ONLY:-0}" != 1 ]]; then
    command -v nvidia-smi >/dev/null || error "NVIDIA driver not found (nvidia-smi)."
fi

for script_name in "${SCRIPTS[@]}"; do
    [[ -f "${SCRIPTS_DIR}/${script_name}" ]] \
        || error "Required script not found: scripts/${script_name}."
done

echo "=============================================="
echo " ESpaDa Environment Build"
echo " Project root: ${PROJECT_ROOT}"
echo "=============================================="

for script_name in "${SCRIPTS[@]}"; do
    if [[ "$FORCE" == false ]] && stage_is_complete "$script_name"; then
        echo
        echo "[BUILD] scripts/${script_name} is already complete. Skipping."
        continue
    fi

    echo
    echo "[BUILD] Running scripts/${script_name}..."
    bash "${SCRIPTS_DIR}/${script_name}" "$PROJECT_ROOT"

    stage_is_complete "$script_name" \
        || error "Stage scripts/${script_name} finished, but its result validation failed."
done

echo
echo "[SUCCESS] ESpaDa environment build completed successfully."
