# syntax=docker/dockerfile:1
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04@sha256:5645fec64549cc35930eee9d85aafd2b0006c0c3f22632be5a1d85e2604e9749 AS pipeline

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ARG DEBIAN_FRONTEND=noninteractive
ARG TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0+PTX"
ARG MAX_JOBS=4
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates cmake curl git ninja-build pkg-config \
        python3 python3.10-dev python3.10-venv util-linux ffmpeg libegl1 libgl1 libglvnd0 \
        libglib2.0-0 libgomp1 libmagickwand-6.q16-6 libosmesa6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/espada
ENV CUDA_HOME=/usr/local/cuda \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics

COPY requirements.txt pyproject.toml build_env.sh ./
COPY scripts/setup/ scripts/setup/
COPY src/ src/
COPY configs/ configs/
RUN python3.10 -m venv .venv-espada-pipeline \
    && .venv-espada-pipeline/bin/pip install --no-cache-dir "$(grep '^uv==' requirements.txt)" \
    && ln -s /opt/espada/.venv-espada-pipeline/bin/uv /usr/local/bin/uv \
    && ESPADA_BUILD_ONLY=1 UV_NO_CACHE=1 bash build_env.sh \
    && chmod 644 environments/pipeline.env \
    && .venv-espada-pipeline/bin/espada run --dry-run

# A source archive may be extracted with a private umask on a shared host.
# The runtime UID needs to read the public code and configuration in the image.
RUN chmod -R a+rX src configs scripts/setup \
    && chmod a+r requirements.txt pyproject.toml build_env.sh

FROM pipeline AS annotation
COPY docker/entrypoint.sh docker/check.py docker/
RUN chmod 755 docker && chmod 644 docker/*
ENV HOME=/work/home HF_HOME=/work/huggingface
ENTRYPOINT ["/bin/bash", "/opt/espada/docker/entrypoint.sh"]
CMD ["check-annotation"]

FROM pipeline AS transfer
ENV SMOL_ENV_ROOT=/opt/transfer-envs
COPY transfer/constraints-main.txt transfer/setup_smol_transfer.sh transfer/
RUN export UV_CACHE_DIR=/tmp/espada-uv UV_PYTHON_INSTALL_DIR=/opt/transfer-envs/python JUPYTER_DATA_DIR=/usr/local/share/jupyter \
    && uv python install 3.12.15 \
    && SMOL_DEFER_EGL=1 SMOL_MAGICK_LIB_DIR=/usr/lib/x86_64-linux-gnu \
       bash transfer/setup_smol_transfer.sh all \
    && uv pip install --constraint transfer/constraints-main.txt \
       --python /opt/transfer-envs/smol-transfer/bin/python 'jupyterlab==4.6.6' \
    && mv transfer/smol_transfer/sources/LIBERO-plus /opt/libero-plus-template \
    && rm -rf "$UV_CACHE_DIR" \
    && /opt/transfer-envs/smol-transfer/bin/python -c \
       "import torch, lerobot, nbclient; assert (torch.__version__.split('+')[0], torch.version.cuda) == ('2.9.1', '12.8')" \
    && test -r /usr/local/share/jupyter/kernels/smol-transfer/kernel.json

COPY transfer/*.py transfer/*.ipynb transfer/
COPY docker/entrypoint.sh docker/check.py docker/smoke.py docker/
RUN chmod 755 docker transfer && chmod 644 docker/* transfer/*.py transfer/*.ipynb
ENV HOME=/work/home \
    HF_HOME=/work/huggingface \
    MUJOCO_GL=egl \
    PYOPENGL_PLATFORM=egl \
    EGL_PLATFORM=device
ENTRYPOINT ["/bin/bash", "/opt/espada/docker/entrypoint.sh"]
CMD ["check"]
