# Native installation

Run these commands from the repository root. For the Docker installation, see the [quick start](../README.md#quick-start).

## Inspect the pipeline offline

With Python 3.10 or later, inspect the default configuration from a fresh copy before installing dependencies or configuring services.

```bash
PYTHONPATH=src python3 -B -S -m espada_pipeline run --dry-run
```

The command prints the resolved paths, the number of discovered images and the stage dependency graph. Expect `discovered_samples: 0` with the supplied files. This check requires only the Python standard library and reads local configuration. It does not run inference or contact either VLM service.

## Generate annotations on your own images

Use x86-64 Linux (target Ubuntu 22.04), an NVIDIA GPU with a compatible driver, CUDA toolkit 12.4 with `nvcc`, a C++ build toolchain, Python 3, `uv`, Git and curl. The installer selects Python 3.10 and PyTorch 2.6.0 with CUDA 12.4 wheels. It checks for at least 20 GiB of free space. Setup downloads packages, external source trees and model weights. The installer pins four external Git checkouts and verifies the SHA-256 of three checkpoint downloads. The first inference can fetch additional Hub assets, including SAM 2.1, DA3 and CLIP, by model name. For a repeatable study run, retain those Hub snapshots and the versions served by both VLM endpoints.

```bash
bash build_env.sh
source .venv-espada-pipeline/bin/activate
mkdir -p images
```

1. Edit the generated `environments/pipeline.env`. Keep its local model paths and replace the service placeholders using `environments/pipeline.env.example` as a reference. Use private credentials for two OpenAI-compatible multimodal Chat Completions roles that support disabling reasoning. The study used Qwen3.8-27B for annotation and Qwen3.5-35B-A3B for review. Enter the model identifiers served by your endpoints. Configure both the annotation group (`ESPADA_VLM_`) and the Judge group (`ESPADA_JUDGE_VLM_`). Each needs a `BASE_URL`, an `API_KEY` and at least one `MODEL_NAME_1`. For additional replicas, use consecutive indices and distinct model names. The client appends `/chat/completions` to each base URL. Existing shell variables take precedence over the file.
2. Place authorized JPG, JPEG or PNG files in `images/`, or set `paths.images_dir` in `configs/data.json`. Use neutral filenames and subdirectory names. Both services receive JPEG images and prompts. Requests can also include relative image paths, object descriptions and spatial relations. Choose endpoints approved for those data and use HTTPS for remote services. The default `--api-type local` selects a request format and uses the URLs you configured.
3. Run the configuration check, then start generation.

```bash
espada run --dry-run
espada run
```

By default, accepted scenes are written under `ESpaDa-Ego-Dataset/shard_*/image_*/` with annotation JSON and a copy of the original image, including any embedded metadata. Run state and diagnostic logs are stored under `data/state/`. On restart, the pipeline skips completed stages and retries failed or incomplete work. Use a fresh copy or select fresh data directories in `configs/data.json` for a new experiment.

To train on these records, follow **Use an ESpaDa export** in the [transfer README](../transfer/README.md#use-an-espada-export). You can also start the transfer notebooks directly with the public EgoSafety caption example.
