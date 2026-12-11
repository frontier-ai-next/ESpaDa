#!/usr/bin/env bash

set -euo pipefail

#############################################
# ESpaDa External Repositories & Model Weights Setup
# Minimal logs, preflight checks, idempotent execution
#############################################

REPOSITORIES=(
    "recognize-anything|https://github.com/xinyu1205/recognize-anything.git|7cb804a8609e9f4b1a50b7f31436d2df40bb9481"
    "YOLO-World|https://github.com/AILab-CVC/YOLO-World.git|4f70adbaacf5685bd9ec5bea85f1f91057f6fc0b"
    "Depth-Anything-3|https://github.com/ByteDance-Seed/Depth-Anything-3.git|3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
    "PerspectiveFields|https://github.com/jinlinyi/PerspectiveFields.git|d54be737d6eacfb9d39a2b7079a494924b45bb6c"
)

WEIGHTS=(
    "checkpoints/ram/ram_plus_swin_large_14m.pth|https://huggingface.co/xinyu1205/recognize-anything-plus-model/resolve/84d4aee3a0265c4e0df1f714f0572011d1bf2ec3/ram_plus_swin_large_14m.pth|497c178836ba66698ca226c7895317e6e800034be986452dbd2593298d50e87d"
    "checkpoints/yolo-world/yolo_world_v2_x_obj365v1_goldg_cc3mlite_pretrain_1280ft-14996a36.pth|https://huggingface.co/wondervictor/YOLO-World/resolve/4340b03f4f59f46279a6581bbb818e0f77765d4d/yolo_world_v2_x_obj365v1_goldg_cc3mlite_pretrain_1280ft-14996a36.pth|14996a36e4e0c2ee6d1cf40bdff6081d1a7012d96d527e58d8f07bc46f5d1921"
    "checkpoints/perspective-fields/paramnet_360cities_edina_rpfpp.pth|https://huggingface.co/spaces/jinlinyi/PerspectiveFields/resolve/7bd81cc708454976b917699ba206d9a39c713b38/models/paramnet_360cities_edina_rpfpp.pth|5220df6d9d89380d490bb9a3e4a162a8a5ca8eeb8610510173410076719fca67"
)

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
    EXTERNAL_DIR="${PROJECT_ROOT}/external"
}

preflight() {
    info "Running preflight checks..."

    if ! command -v git >/dev/null 2>&1; then
        error "git not found."
    fi

    if command -v curl >/dev/null 2>&1; then
        DOWNLOADER="curl"
    elif command -v wget >/dev/null 2>&1; then
        DOWNLOADER="wget"
    else
        error "Neither curl nor wget is installed."
    fi

    info "Checking network connectivity..."

    git ls-remote https://github.com/xinyu1205/recognize-anything.git HEAD >/dev/null 2>&1 \
        || error "Cannot access GitHub."

    if [[ "$DOWNLOADER" == "curl" ]]; then
        curl -Is --max-time 15 https://huggingface.co >/dev/null 2>&1 \
            || error "Cannot access Hugging Face."
    else
        wget -q --spider --timeout=15 https://huggingface.co \
            || error "Cannot access Hugging Face."
    fi

    success "Preflight checks passed."
}

prepare_directories() {
    info "Preparing project directories..."

    mkdir -p \
        "$EXTERNAL_DIR" \
        "${PROJECT_ROOT}/checkpoints/ram" \
        "${PROJECT_ROOT}/checkpoints/yolo-world" \
        "${PROJECT_ROOT}/checkpoints/perspective-fields"

    success "Directories ready."
}

clone_repository() {
    local name="$1"
    local url="$2"
    local revision="$3"
    local target="${EXTERNAL_DIR}/${name}"

    info "Preparing repository: ${name}..."

    if [[ -d "${target}/.git" ]]; then
        [[ "$(git -C "$target" rev-parse HEAD)" == "$revision" ]] \
            || error "$name has another revision. Move that checkout aside and rerun setup."
    else
        [[ ! -e "$target" ]] || error "$target already exists and is not a Git repository."
        git clone --quiet --no-checkout "$url" "$target" || error "Failed to clone $name."
        git -C "$target" checkout --quiet --detach "$revision" || error "Missing revision $revision for $name."
    fi

    git -C "$target" submodule update --init --recursive --quiet \
        || error "Failed to initialize submodules for $name."
    success "${name} at ${revision}."
}

clone_repositories() {
    info "Cloning external repositories into ${EXTERNAL_DIR}..."

    local entry name url revision
    for entry in "${REPOSITORIES[@]}"; do
        IFS='|' read -r name url revision <<< "$entry"
        clone_repository "$name" "$url" "$revision"
    done

    success "External repositories are ready."
}

patch_external_sources() {
    info "Applying validated external source patches..."

    python3 "${PROJECT_ROOT}/scripts/setup/patch_yolo_world.py" \
        "${EXTERNAL_DIR}/YOLO-World/yolo_world/models/detectors/yolo_world.py"

    success "External source patches applied."
}

verify_weight() {
    local path="$1" digest="$2"
    [[ -s "$path" ]] && [[ "$(sha256sum -- "$path" | cut -d' ' -f1)" == "$digest" ]]
}

download_with_curl() {
    local url="$1" temp="$2" status=0 http_status
    local options=(--fail --location --silent --show-error --retry 3 --retry-delay 2)

    if [[ -s "$temp" ]]; then
        http_status=$(curl "${options[@]}" --continue-at - \
            --write-out '%{http_code}' --output "$temp" "$url") || status=$?

        # curl rejects an ignored Range before appending bytes (error 33).
        # An unsatisfiable range can also mean the partial file is oversized.
        if [[ "$status" != 33 && "$http_status" != 416 ]]; then
            return "$status"
        fi
        info "Server rejected the requested range. Retrying from the beginning."
    fi
    curl "${options[@]}" --output "$temp" "$url"
}

download_file() {
    local relative_path="$1"
    local url="$2" digest="$3"
    local target="${PROJECT_ROOT}/${relative_path}"
    local temp="${target}.part"

    info "Preparing weights: ${relative_path}..."

    if [[ -e "$target" ]]; then
        verify_weight "$target" "$digest" || error "Checksum mismatch for $target. Move the file aside and rerun setup."
        info "${relative_path} verified."
        return
    fi

    mkdir -p "${target%/*}"
    if [[ -L "$temp" || ( -e "$temp" && ! -f "$temp" ) ]]; then
        error "Checkpoint partial path is not a regular file: $temp. Move it aside and rerun setup."
    fi
    if ! verify_weight "$temp" "$digest"; then
        if [[ "$DOWNLOADER" == "curl" ]]; then
            download_with_curl "$url" "$temp" \
                || error "Failed to download ${relative_path}. Rerun setup to resume."
        else
            wget -q --continue --tries=3 --timeout=30 \
                --output-document="$temp" "$url" \
                || error "Failed to download ${relative_path}. Rerun setup to resume."
        fi
    fi

    if ! verify_weight "$temp" "$digest"; then
        rm -f "$temp"
        error "Checksum mismatch for downloaded file ${relative_path}."
    fi

    mv "$temp" "$target"
    success "${relative_path} downloaded."
}

download_weights() {
    info "Downloading model weights into ${PROJECT_ROOT}/checkpoints..."

    local entry relative_path url digest
    for entry in "${WEIGHTS[@]}"; do
        IFS='|' read -r relative_path url digest <<< "$entry"
        download_file "$relative_path" "$url" "$digest"
    done

    success "Model weights are ready."
}

validate() {
    info "Running final validation..."

    local entry name url revision relative_path digest
    for entry in "${REPOSITORIES[@]}"; do
        IFS='|' read -r name url revision <<< "$entry"
        [[ "$(git -C "$EXTERNAL_DIR/$name" rev-parse HEAD 2>/dev/null)" == "$revision" ]] || return 1
    done
    for entry in "${WEIGHTS[@]}"; do
        IFS='|' read -r relative_path url digest <<< "$entry"
        verify_weight "$PROJECT_ROOT/$relative_path" "$digest" || return 1
    done
    success "Validation completed."
}

main() {
    echo "=============================================="
    echo " ESpaDa External Dependencies Setup"
    echo "=============================================="

    resolve_project_root "$@"
    preflight
    prepare_directories
    clone_repositories
    patch_external_sources
    download_weights
    validate

    echo
    success "External dependencies setup completed successfully."
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    if [[ "${1:-}" == "--check" ]]; then
        shift
        resolve_project_root "$@"
        validate
    else
        main "$@"
    fi
fi
