# Run ESpaDa in Docker

Use these commands from the repository root on an **x86-64 Linux server with Docker Engine, an NVIDIA driver and NVIDIA Container Toolkit**. The annotation image uses a CUDA 12.4 PyTorch runtime. The full image also includes a CUDA 12.8 PyTorch runtime for transfer training, the two simulator environments and JupyterLab. NVIDIA documents a sample container command for checking host GPU access. [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/sample-workload.html)

## Build and check the server

For image annotation, build `espada:annotation` and check its CUDA operator and CLI. This target skips the transfer environment and all LIBERO downloads.

```bash
bash docker/run.sh verify-annotation
```

To repeat the check on that image, use `bash docker/run.sh check-annotation`. The `annotate` command uses `espada:annotation` when present and otherwise uses the full image. Set `ESPADA_IMAGE` to choose a specific image.

For a clean build that reruns dependency installation and native compilation, use `ESPADA_BUILD_NO_CACHE=1 bash docker/run.sh verify-annotation`. To test a cold annotation run as well, start from a fresh repository directory with an empty model cache, state and export.

The annotation target was tested on one RTX 3090 (24 GiB), NVIDIA driver 535.86.10 and Docker Engine 28.1.1. For this card the build used `TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=3 bash docker/run.sh verify-annotation`. The resulting image was 20.6 GB. During annotation of 10 JPEGs, the highest device memory reading sampled at eight-second intervals was 15,301 MiB. The Hub cache used 8.3 GiB after this run. These figures apply to the annotation workload.

For annotation **and** the transfer notebooks, build and check the full image.

```bash
bash docker/run.sh verify
```

This builds the local image `espada:preprint` and runs the following checks on the visible GPU. It can be repeated after a driver or image change. To reuse an already built image, run `bash docker/run.sh check`.

| Component | What the check executes |
| --- | --- |
| Annotation environment | Python 3.10, PyTorch 2.6.0 with CUDA 12.4, and the compiled MMCV non-maximum suppression operator on GPU |
| Transfer environment | Python 3.12, PyTorch 2.9.1 with CUDA 12.8, and a bfloat16 matrix multiplication on GPU |
| Both simulator environments | MuJoCo renders a 64 × 64 RGB scene through NVIDIA EGL in each interpreter |
| ESpaDa CLI | Reads the annotation configuration and discovers inputs and pipeline stages |

The reference build targets Ampere, Ada and Hopper GPUs (compute capabilities 8.0, 8.6, 8.9, 9.0). For a single A100 server, `TORCH_CUDA_ARCH_LIST=8.0 bash docker/run.sh verify` reduces native compilation. A GPU with a newer compute capability, such as Blackwell, requires a separately validated annotation stack. Allow disk space for the CUDA image, build cache, two PyTorch installations, datasets and checkpoints. For provisioning, 150 GB of free SSD space is a starting estimate. Actual peak usage and GPU memory requirements remain to be measured on a full run.

The image build needs network access to the package indexes, GitHub and Hugging Face. It downloads the annotation source dependencies and three pinned checkpoint files (about 4.4 GB combined). Other model snapshots, transfer datasets and LIBERO-Plus assets download on first use. These assets have their own upstream terms. The two multimodal generation services are configured separately.

## Run the transfer demo

```bash
bash docker/run.sh smoke
```

This runs both supplied notebooks on the default EgoSafety example. It performs three VLM updates, passes that run's merged checkpoint to SmolVLA, trains each policy for three updates and evaluates 40 episodes. The final check reads the episode files, recomputes the four summary scores and verifies that the policies saw matching tasks and perturbations. A zero success rate is valid for this short run. The seven optional VLM benchmarks can be run interactively.

Executed notebooks are saved under `transfer/smol_transfer/checks/<run>/`. The verified policy summary is in `transfer/smol_transfer/vla/smoke/<run>/eval/summary.json`. To work interactively, run `bash docker/run.sh lab`. Open the token URL printed by Jupyter. The host port is bound to localhost. On a remote server, forward port 8888 over SSH.

## Run the full path with your images

1. Place authorized JPG or PNG files in `images/`. Provide enough usable images for the judge to accept at least two scenes containing the selected task.
2. Run `cp environments/docker.env.example environments/docker.env`. Fill in the two endpoint URLs, model IDs and keys. Both URLs must be reachable **from the container**. On Linux, a service listening on the Docker host's bridge interface can use `host.docker.internal` in its URL. The annotation and judge endpoints receive the images and prompts.
3. Run the two commands below. The second command selects Spatial VQA, builds a scene-disjoint train/validation dataset, and runs the same paired transfer smoke test on it. Other annotation families are listed in the [transfer guide](../transfer/README.md#use-an-espada-export).

```bash
bash docker/run.sh annotate
bash docker/run.sh smoke-espada spatial_reasoning
```

The launcher mounts input images read-only. Annotation exports, pipeline state and training outputs persist on the host under `ESpaDa-Ego-Dataset/`, `data/` and `transfer/smol_transfer/`. `docker-data/` holds runtime caches, the container home directory and the writable LIBERO-Plus assets. Each container runs with the invoking user's UID and GID.

If a paired VQA reply reaches the output token limit, the client requests JSON object output on the next attempt using the same prompt, image, model pool and token budget. Replies still pass the ordinary schema and Judge checks. If the endpoint rejects JSON mode with HTTP 400 or 422, the client uses ordinary output when another attempt remains.

If annotation exits with errors, inspect the diagnostic log named in the terminal output under `data/state/logs/`. After resolving the reported issue, rerun `bash docker/run.sh annotate` with the same inputs and output directories. In a recovery test on 10 images, a rerun skipped 106 completed stages and finished the four remaining stages. A third run skipped all 110 stages and made zero VLM requests.

The full image can be built separately with `bash docker/run.sh build`. Set `ESPADA_GPUS=device=0` to select one GPU, or `MAX_JOBS` to limit parallel CUDA compilation. The hardware check, EgoSafety smoke and ESpaDa smoke each verify a different part of the release. Preserve the final image ID, GPU/driver output and evaluation summary when recording a successful run.
