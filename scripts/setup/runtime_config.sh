#!/usr/bin/env bash

set -euo pipefail

#############################################
# ESpaDa Pipeline Configuration Generator
# Strict validation, atomic output, minimal logs
#############################################

ENV_NAME=".venv-espada-pipeline"
OUTPUT_RELATIVE_PATH="environments/pipeline.env"

REPOSITORIES=(
    "recognize-anything"
    "YOLO-World"
    "Depth-Anything-3"
    "PerspectiveFields"
)

REQUIRED_MODULES=(
    "espada_pipeline"
    "torch"
    "mmcv"
    "mmdet"
    "mmyolo"
    "depth_anything_3"
)

RAM_CHECKPOINT_RELATIVE_PATH="checkpoints/ram/ram_plus_swin_large_14m.pth"
YOLO_WORLD_CHECKPOINT_RELATIVE_PATH="checkpoints/yolo-world/yolo_world_v2_x_obj365v1_goldg_cc3mlite_pretrain_1280ft-14996a36.pth"
PERSPECTIVE_FIELDS_CHECKPOINT_RELATIVE_PATH="checkpoints/perspective-fields/paramnet_360cities_edina_rpfpp.pth"

info() {
    echo
    echo "[INFO] $1"
}

success() {
    echo "[SUCCESS] $1"
}

error() {
    echo
    echo "[ERROR] $1"
    exit 1
}

usage() {
    cat <<EOF
Usage: $(basename "$0") [PROJECT_ROOT]

PROJECT_ROOT defaults to the repository root containing this script.
EOF
}

resolve_project_root() {
    if [[ $# -gt 1 ]]; then
        usage >&2
        exit 2
    fi

    if [[ ${1:-} == "-h" || ${1:-} == "--help" ]]; then
        usage
        exit 0
    fi

    local script_dir requested_root
    script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
    requested_root="${1:-${script_dir}/../..}"

    [[ -d "$requested_root" ]] \
        || error "Project root not found: ${requested_root}."

    PROJECT_ROOT=$(cd -- "$requested_root" && pwd -P)

    case "$PROJECT_ROOT" in
        *$'\n'*|*'"'*)
            error "Project root contains unsupported characters."
            ;;
    esac

    EXTERNAL_DIR="${PROJECT_ROOT}/external"
    ENV_DIR="${PROJECT_ROOT}/${ENV_NAME}"
    OUTPUT_PATH="${PROJECT_ROOT}/${OUTPUT_RELATIVE_PATH}"

    if [[ -d "${PROJECT_ROOT}/src/espada_pipeline" ]]; then
        PIPELINE_DIR="${PROJECT_ROOT}/src/espada_pipeline"
    elif [[ -d "${PROJECT_ROOT}/espada_pipeline" ]]; then
        PIPELINE_DIR="${PROJECT_ROOT}/espada_pipeline"
    elif [[ ${PROJECT_ROOT##*/} == "espada_pipeline" ]]; then
        PIPELINE_DIR="$PROJECT_ROOT"
    else
        error "Pipeline directory not found under ${PROJECT_ROOT}/src/espada_pipeline or ${PROJECT_ROOT}/espada_pipeline, and the project root is not named espada_pipeline."
    fi
}

validate_project_layout() {
    [[ -f "${PROJECT_ROOT}/requirements.txt" ]] \
        || error "requirements.txt not found in ${PROJECT_ROOT}."

    [[ -d "$PIPELINE_DIR" ]] \
        || error "Pipeline directory not found: ${PIPELINE_DIR}."
}

validate_repositories() {
    local repository

    for repository in "${REPOSITORIES[@]}"; do
        [[ -d "${EXTERNAL_DIR}/${repository}/.git" ]] \
            || error "Repository validation failed: external/${repository}."
    done
}

validate_checkpoint() {
    local relative_path="$1"
    local legacy_filename="$2"
    local target="${PROJECT_ROOT}/${relative_path}"
    local legacy_target="${EXTERNAL_DIR}/model_weights/${legacy_filename}"

    if [[ -s "$target" ]]; then
        return
    fi

    if [[ -s "$legacy_target" ]]; then
        error "Checkpoint is still in the legacy location: external/model_weights/${legacy_filename}; expected ${relative_path}."
    fi

    error "Checkpoint validation failed: ${relative_path}."
}

validate_checkpoints() {
    validate_checkpoint \
        "$RAM_CHECKPOINT_RELATIVE_PATH" \
        "ram_plus_swin_large_14m.pth"

    if [[ ! -s "${PROJECT_ROOT}/${YOLO_WORLD_CHECKPOINT_RELATIVE_PATH}" \
        && -s "${EXTERNAL_DIR}/model_weights/x_stage1-62b674ad.pth" ]]; then
        error "The downloaded YOLO-World checkpoint is x_stage1-62b674ad.pth, but the pipeline requires $(basename "$YOLO_WORLD_CHECKPOINT_RELATIVE_PATH")."
    fi

    validate_checkpoint \
        "$YOLO_WORLD_CHECKPOINT_RELATIVE_PATH" \
        "yolo_world_v2_x_obj365v1_goldg_cc3mlite_pretrain_1280ft-14996a36.pth"

    validate_checkpoint \
        "$PERSPECTIVE_FIELDS_CHECKPOINT_RELATIVE_PATH" \
        "paramnet_360cities_edina_rpfpp.pth"
}

validate_environment() {
    local python_bin="${ENV_DIR}/bin/python"

    [[ -f "${ENV_DIR}/pyvenv.cfg" && -x "$python_bin" ]] \
        || error "Virtual environment is not ready: ${ENV_NAME}."

    ESPADA_REQUIRED_MODULES="${REQUIRED_MODULES[*]}" "$python_bin" - <<'PY' >/dev/null 2>&1 \
        || error "Pipeline dependency validation failed in .venv-espada-pipeline."
import importlib
import os

for module_name in os.environ["ESPADA_REQUIRED_MODULES"].split():
    importlib.import_module(module_name)

import torch

if os.environ.get("ESPADA_BUILD_ONLY") != "1" and not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable")
PY
}

validate() {
    info "Running final validation..."

    validate_project_layout
    validate_repositories
    validate_checkpoints
    validate_environment

    success "Validation completed."
}

write_configuration() {
    local output_dir="${OUTPUT_PATH%/*}"
    local temp_path

    info "Creating pipeline configuration..."

    mkdir -p "$output_dir"
    temp_path=$(mktemp "${output_dir}/.pipeline.env.XXXXXX")
    trap 'rm -f "${temp_path:-}"' EXIT

    cat >"$temp_path" <<EOF
# Generated machine-specific configuration. See pipeline.env.example.

ESPADA_RAM_ROOT="${PROJECT_ROOT}/external/recognize-anything"
ESPADA_RAM_CHECKPOINT="${PROJECT_ROOT}/${RAM_CHECKPOINT_RELATIVE_PATH}"

ESPADA_YOLO_WORLD_ROOT="${PROJECT_ROOT}/external/YOLO-World"
ESPADA_YOLO_WORLD_CHECKPOINT="${PROJECT_ROOT}/${YOLO_WORLD_CHECKPOINT_RELATIVE_PATH}"

ESPADA_DEPTH_ANYTHING_ROOT="${PROJECT_ROOT}/external/Depth-Anything-3"

ESPADA_PERSPECTIVE_FIELDS_ROOT="${PROJECT_ROOT}/external/PerspectiveFields"
ESPADA_PERSPECTIVE_FIELDS_CHECKPOINT="${PROJECT_ROOT}/${PERSPECTIVE_FIELDS_CHECKPOINT_RELATIVE_PATH}"

ESPADA_VLM_BASE_URL="https://YOUR_VLM_HOST/v1"
ESPADA_VLM_API_KEY="REPLACE_WITH_VLM_API_KEY"
ESPADA_VLM_MODEL_NAME_1="REPLACE_WITH_VLM_MODEL_NAME_1"
# Add ESPADA_VLM_MODEL_NAME_2, _3, ... for every additional instance.

ESPADA_JUDGE_VLM_BASE_URL="https://YOUR_JUDGE_VLM_HOST/v1"
ESPADA_JUDGE_VLM_API_KEY="REPLACE_WITH_JUDGE_VLM_API_KEY"
ESPADA_JUDGE_VLM_MODEL_NAME_1="REPLACE_WITH_JUDGE_VLM_MODEL_NAME_1"
# Add ESPADA_JUDGE_VLM_MODEL_NAME_2, _3, ... for every additional instance.
EOF

    chmod 600 "$temp_path"

    if [[ -f "$OUTPUT_PATH" ]] && cmp -s "$temp_path" "$OUTPUT_PATH"; then
        rm -f "$temp_path"
        trap - EXIT
        info "${OUTPUT_RELATIVE_PATH} is already up to date."
        return
    fi

    if [[ -e "$OUTPUT_PATH" ]]; then
        rm -f "$temp_path"
        trap - EXIT
        error "${OUTPUT_RELATIVE_PATH} already exists and differs; it was not overwritten."
    fi

    mv "$temp_path" "$OUTPUT_PATH"
    trap - EXIT

    success "Configuration created: ${OUTPUT_PATH}."
}

main() {
    echo "=============================================="
    echo " ESpaDa Pipeline Configuration"
    echo "=============================================="

    resolve_project_root "$@"
    validate
    write_configuration

    echo
    success "Pipeline configuration completed successfully."
}

main "$@"
