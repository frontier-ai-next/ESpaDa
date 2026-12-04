#!/usr/bin/env bash
set -euo pipefail

cd /opt/espada
annotation="$PWD/.venv-espada-pipeline/bin"
transfer="${SMOL_ENV_ROOT:-/opt/transfer-envs}/smol-transfer/bin"
plus="${SMOL_ENV_ROOT:-/opt/transfer-envs}/libero-plus/bin"
mkdir -p "$HOME" "$HF_HOME"
export NUMBA_CACHE_DIR="$HOME/.cache/numba"
export MPLCONFIGDIR="$HOME/.cache/matplotlib"
export JUPYTER_RUNTIME_DIR="$HOME/.local/share/jupyter/runtime"

# The CUDA base image may select a forward-compatibility library that rejects
# GeForce GPUs (CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE). In this case load
# the host driver's libcuda without changing how PyTorch finds its other libs.
host_cuda=/usr/lib/x86_64-linux-gnu/libcuda.so.1
if [[ -r "$host_cuda" ]] && python3 -c \
    'import ctypes, sys; sys.exit(ctypes.CDLL("libcuda.so.1").cuInit(0) != 804)'; then
    export LD_PRELOAD="$host_cuda${LD_PRELOAD:+:$LD_PRELOAD}"
fi

case "${1:-check}" in
    check|check-annotation)
        nvidia-smi --query-gpu=name,driver_version --format=csv
        "$annotation/python" docker/check.py annotation
        if [[ "$1" == check ]]; then
            "$transfer/python" docker/check.py transfer
            "$plus/python" docker/check.py plus
        fi
        exec "$annotation/espada" run --dry-run
        ;;
    annotate)
        for prefix in ESPADA_VLM ESPADA_JUDGE_VLM; do
            for suffix in BASE_URL API_KEY MODEL_NAME_1; do
                key="${prefix}_${suffix}"
                case "${!key:-}" in
                    ''|replace-me|*.example/*) echo "Set $key in environments/docker.env." >&2; exit 2 ;;
                esac
            done
        done
        if [[ -z "$(find images -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) -print -quit)" ]]; then
            echo 'Place input JPG or PNG files in images/ before running annotation.' >&2; exit 2
        fi
        exec "$annotation/espada" run
        ;;
    smoke|smoke-espada|lab)
        # LIBERO-Plus installs assets inside its source tree on first use.
        # Keep a versioned writable copy so assets and downloads survive --rm.
        export SMOL_LIBERO_PLUS="$HOME/libero-plus-4976dc30028e"
        (
            flock -x 9
            if [[ ! -d "$SMOL_LIBERO_PLUS" ]]; then
                tmp=$(mktemp -d "$HOME/.libero-plus.XXXXXXXX")
                trap 'rm -rf -- "$tmp"' EXIT
                cp -R /opt/libero-plus-template/. "$tmp/"
                mv -T "$tmp" "$SMOL_LIBERO_PLUS"
            fi
        ) 9>"$HOME/.libero-plus.lock"
        # nvidia-smi indices may be host indices when Docker exposes a GPU subset.
        # PyTorch numbers the visible devices from zero inside the container.
        export SMOL_GPUS
        SMOL_GPUS=$("$transfer/python" -c 'import torch; print(",".join(map(str, range(torch.cuda.device_count()))))')
        [[ -n "$SMOL_GPUS" ]] || { echo "No GPU visible to the transfer environment." >&2; exit 1; }
        cd transfer
        if [[ "$1" == lab ]]; then
            exec "$transfer/jupyter-lab" --no-browser --ip=0.0.0.0 --port=8888 --allow-root
        fi
        exec "$transfer/python" ../docker/smoke.py "$@"
        ;;
    *) echo "Unknown container command: $1" >&2; exit 2 ;;
esac
