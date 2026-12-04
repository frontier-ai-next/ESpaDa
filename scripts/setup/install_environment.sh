#!/usr/bin/env bash

set -euo pipefail

#############################################
# ESpaDa Pipeline Environment Installer
# Fixed torch index, Python-based patching, minimal logs
#############################################

ENV_NAME=".venv-espada-pipeline"
PYTHON_VERSION="3.10"

TORCH_VERSION="2.6.0"
TORCH_INDEX="https://download.pytorch.org/whl/cu124"

GSPLAT_COMMIT="0b4dddf04cb687367602c01196913cde6a743d70"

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
    ENV_DIR="${PROJECT_ROOT}/${ENV_NAME}"
    REQUIREMENTS_FILE="${PROJECT_ROOT}/requirements.txt"
    DEPTH_ANYTHING_DIR="${PROJECT_ROOT}/external/Depth-Anything-3"
    export UV_CONSTRAINT="${UV_CONSTRAINT:-${PROJECT_ROOT}/scripts/setup/torch-cu124.constraints.txt}"
    export UV_BUILD_CONSTRAINT="${UV_BUILD_CONSTRAINT:-${PROJECT_ROOT}/scripts/setup/build.constraints.txt}"
}

preflight() {
    info "Running preflight checks..."

    if [[ "$OSTYPE" != "linux-gnu"* ]]; then
        error "This installer supports Linux only."
    fi

    if [[ "${ESPADA_BUILD_ONLY:-0}" != 1 ]] \
        && ! command -v nvidia-smi >/dev/null 2>&1; then
        error "nvidia-smi not found. NVIDIA driver is unavailable."
    fi

    if [[ "${ESPADA_BUILD_ONLY:-0}" == 1 \
        && -z "${TORCH_CUDA_ARCH_LIST:-}" ]]; then
        error "TORCH_CUDA_ARCH_LIST is required for a build without GPU validation."
    fi

    if ! command -v nvcc >/dev/null 2>&1; then
        error "nvcc not found. CUDA toolkit is required."
    fi

    CUDA_VERSION=$(nvcc --version | sed -nE 's/.*release ([0-9]+\.[0-9]+).*/\1/p' | head -n 1)
    [[ -n "$CUDA_VERSION" ]] \
        || error "Could not determine the CUDA compiler version."
    info "Detected CUDA compiler: ${CUDA_VERSION}"

    if ! command -v uv >/dev/null 2>&1; then
        error "uv is not installed."
    fi

    if ! command -v git >/dev/null 2>&1; then
        error "git not found."
    fi

    if ! command -v curl >/dev/null 2>&1; then
        error "curl not found."
    fi

    if [[ ! -f "$REQUIREMENTS_FILE" ]]; then
        error "requirements.txt not found in ${PROJECT_ROOT}."
    fi

    if [[ ! -d "${DEPTH_ANYTHING_DIR}/.git" ]]; then
        error "external/Depth-Anything-3 is not ready in ${PROJECT_ROOT}."
    fi

    AVAILABLE_SPACE=$(df -Pk "$PROJECT_ROOT" | awk 'NR==2 {print int($4 / 1024 / 1024)}')
    if [[ -z "$AVAILABLE_SPACE" || "$AVAILABLE_SPACE" -lt 20 ]]; then
        error "Less than 20GB free disk space available in ${PROJECT_ROOT}."
    fi

    info "Checking network connectivity..."
    curl -Is --max-time 15 https://pypi.org >/dev/null \
        || error "Cannot access PyPI."
    git ls-remote https://github.com/nerfstudio-project/gsplat.git HEAD >/dev/null 2>&1 \
        || error "Cannot access GitHub."

    success "Preflight checks passed."
}

create_environment() {
    info "Creating virtual environment in ${ENV_DIR}..."

    if [[ -d "$ENV_DIR" ]]; then
        [[ -f "${ENV_DIR}/pyvenv.cfg" && -x "${ENV_DIR}/bin/python" ]] \
            || error "${ENV_DIR} exists but is not a valid virtual environment."
        info "${ENV_NAME} already exists. Reusing it."
    else
        uv venv "$ENV_DIR" --python "$PYTHON_VERSION"
    fi

    # shellcheck disable=SC1091
    source "${ENV_DIR}/bin/activate"
    python --version

    success "Virtual environment ready."
}

install_pytorch() {
    info "Installing PyTorch ${TORCH_VERSION} from ${TORCH_INDEX}..."

    uv pip install \
        torch=="${TORCH_VERSION}" \
        torchvision \
        torchaudio \
        --index-url "${TORCH_INDEX}"

    python - <<'PY'
import os
import torch

print("Torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if os.environ.get("ESPADA_BUILD_ONLY") != "1" and not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable after torch installation")
PY

    success "PyTorch installed successfully."
}

install_requirements() {
    info "Installing pipeline dependencies..."

    uv pip install -r "$REQUIREMENTS_FILE"
    uv pip install --no-deps -e "$PROJECT_ROOT"

    success "Requirements installed."
}

build_mmcv_ops() {
    info "Building MMCV C++ and CUDA operators..."

    MMCV_WITH_OPS=1 FORCE_CUDA=1 uv pip install \
        --no-cache \
        --force-reinstall \
        --no-build-isolation \
        --no-binary mmcv \
        --no-deps \
        "mmcv==2.2.0"

    python - <<'PY'
import importlib

importlib.import_module("mmcv._ext")
mmcv_ops = importlib.import_module("mmcv.ops")
getattr(mmcv_ops, "nms")

print("[OK] MMCV native operators are available")
PY

    success "MMCV C++ and CUDA operators built successfully."
}

patch_mmcv() {
    info "Patching mmcv compatibility versions..."

    python <<'PY'
import os
import re
import site

packages = site.getsitepackages()
target_files = []
for package_dir in packages:
    for relative_path in ["mmyolo/__init__.py", "mmdet/__init__.py"]:
        path = os.path.join(package_dir, relative_path)
        if os.path.isfile(path):
            target_files.append(path)

if not target_files:
    raise RuntimeError("Could not find mmyolo or mmdet __init__.py in site-packages")

for filepath in target_files:
    with open(filepath, "r", encoding="utf-8") as source_file:
        content = source_file.read()
    new_content = re.sub(
        r'mmcv_maximum_version\s*=\s*["\'].*?["\']',
        'mmcv_maximum_version = "2.3.0"',
        content,
    )
    if new_content != content:
        with open(filepath, "w", encoding="utf-8") as target_file:
            target_file.write(new_content)
        print(f"Patched {filepath}")
    else:
        print(f"No change needed in {filepath}")
PY

    success "mmcv compatibility patches applied."
}

install_external() {
    info "Installing Depth-Anything-3..."

    pushd "$DEPTH_ANYTHING_DIR" >/dev/null
    uv pip install --no-deps -e .
    popd >/dev/null

    info "Installing gsplat..."

    local install_options=(--no-build-isolation --no-deps)
    if [[ "${ESPADA_BUILD_ONLY:-0}" == 1 ]]; then
        install_options=(--no-build-isolation)
    fi
    uv pip install \
        "${install_options[@]}" \
        git+https://github.com/nerfstudio-project/gsplat.git@"${GSPLAT_COMMIT}"

    success "External dependencies installed."
}

validate() {
    info "Running final validation..."

    python <<'PY'
import importlib
import os
import torch

print("=" * 60)
print("Torch version:")
print(torch.__version__)
print()
print("CUDA version:")
print(torch.version.cuda)
print()
if os.environ.get("ESPADA_BUILD_ONLY") != "1":
    print("GPU:")
    print(torch.cuda.get_device_name(0))
    print()
else:
    print("GPU execution has not been validated during image assembly.")

modules = [
    "espada_pipeline",
    "mmcv",
    "mmdet",
    "mmyolo",
    "depth_anything_3",
]

for module in modules:
    try:
        __import__(module)
        print("[OK]", module)
    except Exception as error:
        print("[FAIL]", module, error)
        raise

importlib.import_module("mmcv._ext")
mmcv_ops = importlib.import_module("mmcv.ops")
getattr(mmcv_ops, "nms")
print("[OK] mmcv native operators")
print("=" * 60)
PY

    success "Environment validation completed."
}

main() {
    echo "=============================================="
    echo " ESpaDa Pipeline Environment Installation"
    echo "=============================================="

    resolve_project_root "$@"
    preflight
    create_environment
    install_pytorch
    install_requirements
    build_mmcv_ops
    patch_mmcv
    install_external
    validate

    echo
    success "Installation completed successfully."

    echo
    echo "Activate environment:"
    echo
    echo "source \"${ENV_DIR}/bin/activate\""
}

main "$@"
