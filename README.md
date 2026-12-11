<h1 align="center">ESpaDa: Extracting Spatial Data from Internet Videos</h1>

<p align="center">
  Turn individual RGB frames into object boxes, pointing targets, captions and grounded visual question–answer pairs.
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#outputs">Outputs</a> ·
  <a href="docker/README.md">Docker guide</a> ·
  <a href="transfer/README.md">Transfer notebooks</a>
</p>

<picture>
  <source media="(max-width: 640px)" srcset="docs/assets/scene-grounding-mobile.webp">
  <img src="docs/assets/scene-grounding.webp" width="100%" alt="A desk with a smartphone, clock, headphones, two notebooks and a yellow mug, each marked with a box and a point. Four QA examples cover counting black objects, placing the mug on the red notebook, locating the clock above the phone and pointing to the clock at pixel (123, 278).">
</picture>

*All six boxes, six points and four QA pairs come from the same ESpaDa-Ego frame. Coordinates are in pixels of the original 1024 × 1024 image.*

## Quick start

Use an **x86-64 Linux host with an NVIDIA GPU** and a compatible driver. The annotation container includes Python, PyTorch and CUDA. On a fresh host, install Docker Engine with Buildx and configure NVIDIA Container Toolkit for Docker. [Docker installation](https://docs.docker.com/engine/install/) · [NVIDIA setup](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)

### 1. Add your frames

Clone or download this repository. Open a terminal in the folder containing `Dockerfile` and create the input directory.

```bash
mkdir -p images
```

Copy your JPG, JPEG or PNG frames into `images/`. For a video, extract the frames you want to annotate first. Both model services receive images and prompts, so use authorized images and neutral filenames.

### 2. Connect the two model services

Create a private configuration file and open it in your editor. The command preserves an existing configuration.

```bash
test -e environments/docker.env || install -m 600 environments/docker.env.example environments/docker.env
```

In `environments/docker.env`, fill in `BASE_URL`, `API_KEY` and `MODEL_NAME_1` for each prefix below. Use plain `NAME=value` lines and endpoint URLs reachable from the container. Both endpoints must support multimodal Chat Completions and disabling reasoning. The client appends `/chat/completions` to each base URL. [Configuration template](environments/docker.env.example)

| Role | Variable prefix | Model used in the study |
| --- | --- | --- |
| Generate annotations | `ESPADA_VLM_` | Qwen3.8-27B |
| Review annotations | `ESPADA_JUDGE_VLM_` | Qwen3.5-35B-A3B |

### 3. Build the container and check the GPU

```bash
bash docker/run.sh verify-annotation
```

The first build downloads dependencies and compiles CUDA operators. At the end, check that the command prints your GPU and that `discovered_samples` matches your input count. [GPU options and tested hardware](docker/README.md#build-and-check-the-server)

### 4. Generate annotations

```bash
bash docker/run.sh annotate
```

The first run also downloads model weights. Accepted scenes appear in `ESpaDa-Ego-Dataset/`. If a request fails, check `data/state/logs/` and rerun the same command in the same directory to resume.

## Outputs

Each accepted frame has its own folder under `ESpaDa-Ego-Dataset/shard_*/image_*/`. It contains the original image, including its metadata, and JSON records with `images`, `question` and `answer` fields.

| Output | What you get |
| --- | --- |
| Boxes and points | `bboxing.json` and `pointing.json` contain object labels and pixel coordinates. |
| Caption | `general_captioning.json` describes the scene. |
| Visual questions | Four families cover general VQA, robotics, spatial reasoning and spatial reasoning grounded in points. |

**Train on your export.** The transfer notebooks adapt SmolVLM2 with LoRA, train a SmolVLA action expert and compare policies on matched LIBERO tasks. [Use an ESpaDa export](transfer/README.md#use-an-espada-export) · [Run the transfer demo in Docker](docker/README.md#run-the-transfer-demo)

For a native installation or a CPU-only configuration check, see the [native setup guide](docs/native-install.md). The [CI workflow](.github/workflows/checks.yml) covers configuration, state recovery, data conversion and notebook checks.

## Saved scenes and targeted datasets

Use `espada run --profile 2d` for image localization, or `--profile spatial`
for image-plane qualitative relations. The default `full` profile retains the
original Judge-approved export. See [execution recipes](docs/recipes.md) and
[scene storage and review](docs/scene-store.md) to start.

Saved revisions support [executable queries](docs/query-engine.md) and
[action grounding](docs/action-grounding.md). [Short video episodes](docs/video.md)
store tracking evidence and ordered training frames. The
[dataset builder](docs/dataset-builder.md) selects from saved revisions and
episodes using a separate recipe. The [roadmap](docs/roadmap.md) records
integration and acceptance checks.

## License

Apache License 2.0 (`Apache-2.0`) applies only to original code written by the ESpaDa team, including the annotation pipeline, scripts and VLM-to-VLA notebook code. [Full license text](LICENSE)

Third-party software, model weights and datasets are subject to their own licenses. YOLO-World uses GPLv3. The default Depth Anything 3 weights use CC BY-NC 4.0. [YOLO-World license](https://github.com/AILab-CVC/YOLO-World/blob/4f70adbaacf5685bd9ec5bea85f1f91057f6fc0b/LICENSE) · [Depth checkpoint model card](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE-1.1)

The Docker build downloads PerspectiveFields under the Adobe Research License. Its terms permit noncommercial use and prohibit redistribution of the covered materials. Redistributing a built image containing PerspectiveFields requires separate permission. [PerspectiveFields license](https://github.com/jinlinyi/PerspectiveFields/blob/d54be737d6eacfb9d39a2b7079a494924b45bb6c/LICENSE)

---

<sub>Companion code for <em>Which Egocentric Annotations Transfer to Robot Control under Test-Time Perturbations?</em></sub>
