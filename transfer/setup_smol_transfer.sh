#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

profile=${1:-all}
case "$profile" in core|vlm|vla|all) ;; *) echo "Usage: $0 [core|vlm|vla|all]" >&2; exit 2 ;; esac
[[ "$(uname -s)" == Linux ]] || { echo "Transfer training requires Linux with an NVIDIA GPU." >&2; exit 1; }
command -v uv >/dev/null || { echo "Install uv first (https://docs.astral.sh/uv/)." >&2; exit 1; }
env_root=${SMOL_ENV_ROOT:-"$PWD/.venvs"}
export UV_CACHE_DIR=${UV_CACHE_DIR:-"$env_root/uv-cache"}
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-"$env_root/python"}
export UV_LINK_MODE=${UV_LINK_MODE:-copy}
mkdir -p -- "$env_root" "$UV_CACHE_DIR"
echo "uv cache: $UV_CACHE_DIR"
main="$env_root/smol-transfer/bin/python"
[[ -x "$main" ]] || uv venv --seed --python 3.12 "$env_root/smol-transfer"
uv pip install --constraint "$PWD/constraints-main.txt" --python "$main" \
  torch==2.9.1 torchvision==0.24.1 transformers==5.3.0 'datasets>=4,<5' \
  'peft>=0.18,<0.19' 'accelerate>=1.10,<2' 'huggingface-hub>=1,<2' \
  num2words Pillow ipykernel nbconvert
if [[ "$profile" == vla || "$profile" == all ]]; then
  uv pip install --constraint "$PWD/constraints-main.txt" --python "$main" 'lerobot[smolvla,libero]==0.5.1' transformers==5.3.0 \
    'datasets>=4,<5' 'peft>=0.18,<0.19' torch==2.9.1 torchvision==0.24.1 av

  plus=${SMOL_LIBERO_PLUS:-"$PWD/smol_transfer/sources/LIBERO-plus"}
  if [[ ! -f "$plus/libero/libero/benchmark/task_classification.json" ]]; then
    revision=4976dc30028e805ff8094b55501d532c48fec182
    archive="$UV_CACHE_DIR/libero-plus-$revision.tar.gz"
    if [[ ! -f "$archive" ]]; then
      curl --fail --location --retry 3 --retry-all-errors \
        "https://codeload.github.com/sylvestf/LIBERO-plus/tar.gz/$revision" -o "$archive.part"
      mv -- "$archive.part" "$archive"
    fi
    mkdir -p -- "$plus"
    tar -xzf "$archive" --strip-components=1 -C "$plus"
  fi

  plus_python="$env_root/libero-plus/bin/python"
  [[ -x "$plus_python" ]] || uv venv --python 3.12 "$env_root/libero-plus"
  uv pip install --python "$plus_python" --index https://download.pytorch.org/whl/cpu 'torch==2.9.1+cpu' ||
    uv pip install --python "$plus_python" torch==2.9.1
  uv pip install --python "$plus_python" numpy==1.26.4 mujoco==3.2.3 robosuite==1.4.1 bddl==1.0.1 \
    'opencv-python<4.12' Wand scikit-image scipy h5py easydict termcolor future hydra-core gym==0.26.2 \
    matplotlib numba

  # Keep native libraries separate from the Python environments.
  native="$env_root/rendering"
  mamba="$env_root/bin/micromamba"
  install_native() {
    if [[ ! -x "$mamba" ]]; then
      case "$(uname -m)" in
        x86_64) platform=linux-64 ;;
        aarch64) platform=linux-aarch64 ;;
        *) echo "Unsupported architecture for the rendering packages." >&2; return 1 ;;
      esac
      curl --fail --location --retry 3 "https://micro.mamba.pm/api/micromamba/$platform/2.3.3" \
        -o "$UV_CACHE_DIR/micromamba.tar.bz2"
      tar -xjf "$UV_CACHE_DIR/micromamba.tar.bz2" -C "$env_root" bin/micromamba
    fi
    local action=create
    [[ ! -d "$native/conda-meta" ]] || action=install
    MAMBA_ROOT_PREFIX="$env_root/mamba-cache" "$mamba" "$action" -y --no-rc \
      --prefix "$native" --override-channels -c conda-forge "$@"
  }

  if [[ -z "${SMOL_MAGICK_LIB_DIR:-}" ]]; then
    compgen -G "$native/lib/libMagickWand*.so*" >/dev/null || install_native imagemagick
    SMOL_MAGICK_LIB_DIR="$native/lib"
  fi
  LD_LIBRARY_PATH="$SMOL_MAGICK_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    "$plus_python" -c 'from wand.version import MAGICK_VERSION; print(MAGICK_VERSION)'

  egl_probe() (
    if [[ -n "$2" ]]; then
      export LD_LIBRARY_PATH="$2${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
    if [[ -n "$3" ]]; then
      export LD_PRELOAD="$3${LD_PRELOAD:+:$LD_PRELOAD}"
    fi
    MUJOCO_GL=egl PYOPENGL_PLATFORM=egl EGL_PLATFORM=device "$1" - <<'PY'
from mujoco import GLContext

ctx = GLContext(16, 16)
ctx.make_current()
ctx.free()
PY
  )
  # Docker exposes the host EGL driver when the finished image starts.
  if [[ "${SMOL_DEFER_EGL:-0}" != 1 ]]; then
    if ! egl_probe "$main" "${SMOL_EGL_LIB_DIR:-}" "" > "$env_root/egl-check.log" 2>&1; then
      compgen -G "$native/lib/libEGL.so.1*" >/dev/null || install_native libegl
      SMOL_EGL_LIB_DIR="$native/lib"
    fi
    # Keep the working host EGL in front of any EGL bundled with ImageMagick.
    if [[ -z "${SMOL_EGL_LIB_DIR:-}" && -z "${SMOL_EGL_LIBRARY:-}" ]]; then
      SMOL_EGL_LIBRARY=$( { ldconfig -p 2>/dev/null || true; } |
        awk '$1 == "libEGL.so.1" && !found {print $NF; found=1}')
    fi
    plus_libs="$SMOL_MAGICK_LIB_DIR${SMOL_EGL_LIB_DIR:+:$SMOL_EGL_LIB_DIR}"
    if ! { egl_probe "$main" "${SMOL_EGL_LIB_DIR:-}" "" &&
           egl_probe "$plus_python" "$plus_libs" "${SMOL_EGL_LIBRARY:-}"; } > "$env_root/egl-check.log" 2>&1; then
      cat "$env_root/egl-check.log" >&2
      echo "MuJoCo EGL initialization failed. Check that the host GPU driver exposes its EGL vendor libraries to this session." >&2
      exit 1
    fi
    echo "MuJoCo EGL context verified in both environments."
  fi
  "$main" - "$env_root/rendering.json" "$SMOL_MAGICK_LIB_DIR" \
    "${SMOL_EGL_LIB_DIR:-}" "${SMOL_EGL_LIBRARY:-}" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
keys = ("SMOL_MAGICK_LIB_DIR", "SMOL_EGL_LIB_DIR", "SMOL_EGL_LIBRARY")
settings = {key: value for key, value in zip(keys, sys.argv[2:]) if value}
temp = path.with_suffix(".json.tmp")
temp.write_text(json.dumps(settings, indent=2) + "\n")
temp.replace(path)
PY
fi

kernel_args=(--user --name smol-transfer --display-name 'SmolVLM / SmolVLA (Python 3.12)')
for name in SMOL_ENV_ROOT SMOL_LIBERO_PLUS SMOL_MAGICK_LIB_DIR SMOL_EGL_LIB_DIR SMOL_EGL_LIBRARY; do
  if [[ -n "${!name:-}" ]]; then
    kernel_args+=(--env "$name" "${!name}")
  fi
done
"$main" -m ipykernel install "${kernel_args[@]}"
server_jupyter_data=${SMOL_JUPYTER_DATA_DIR:-}
if [[ -n "$server_jupyter_data" && "$server_jupyter_data" != "${JUPYTER_DATA_DIR:-}" ]]; then
  JUPYTER_DATA_DIR="$server_jupyter_data" "$main" -m ipykernel install "${kernel_args[@]}"
fi
