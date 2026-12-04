# VLM-to-VLA transfer

This example adapts SmolVLM2-500M with LoRA, freezes its merged weights inside SmolVLA, and trains a new action expert and state projector on LIBERO demonstrations. It trains a second policy with the original frozen backbone using the same episodes and optimizer. Both policies run on matched tasks and initial states.

## Quick start with Docker

From the repository root, run `bash docker/run.sh verify` to build and check the image. Then run `bash docker/run.sh smoke` for the two notebooks, or `bash docker/run.sh lab` for JupyterLab. See the [Docker guide](../docker/README.md) to use your own ESpaDa annotations.

## Native setup

Use x86-64 Linux with an NVIDIA GPU that supports bfloat16, a compatible driver, JupyterLab or Notebook, Git, curl, tar and uv. Rendering needs the host NVIDIA EGL libraries. Setup creates a Python 3.12 environment for training and a separate environment for the LIBERO-Plus simulator. It installs ImageMagick, tests a headless EGL context in both environments and registers the Jupyter kernel. The transfer and annotation environments use different PyTorch versions. The [main environment constraints](constraints-main.txt) pin the training packages resolved for Linux x86-64.

From the repository root, run these commands in a new shell.

```bash
cd transfer
bash setup_smol_transfer.sh all
jupyter lab
```

1. Open [01_smolvlm_sft_eval.ipynb](01_smolvlm_sft_eval.ipynb) and select **SmolVLM / SmolVLA (Python 3.12)**. Run through the example prediction to train a LoRA adapter and export the merged VLM. The last cell runs seven optional benchmarks and downloads additional data.
2. Open [02_smolvla_libero_libero_plus.ipynb](02_smolvla_libero_libero_plus.ipynb) with the same kernel and run it from top to bottom. It picks up the merged VLM, trains the base and adapted policies, then evaluates both in LIBERO and LIBERO-Plus. One GPU runs the two training jobs in sequence. Two GPUs allow parallel training.
3. Inspect `smol_transfer/vla/smoke/<run>/eval/summary.json`. A completed default run has four entries covering `base` and `sft` on `libero` and `libero_plus`, with ten episode records per entry. A zero success rate is possible with three training steps and a 12-step rollout horizon.

The default data for the first notebook are EgoSafety captions from Ego4D frames. The original frames are subject to the Ego4D license. The second notebook downloads the LIBERO demonstration dataset even in smoke mode. The first LIBERO-Plus run also downloads approximately 6.4 GB of simulator assets and unpacks approximately 9 GB. Allow additional space for the datasets, environments and checkpoints. [EgoSafety dataset card](https://huggingface.co/datasets/hanjianghu/EgoSafety)

## Use an ESpaDa export

Generate annotations with the [repository pipeline](../README.md) or supply an existing sharded export. From `transfer/`, run the following after setup and before starting Jupyter. This example uses Spatial VQA.

```bash
.venvs/smol-transfer/bin/python prepare_espada.py \
    ../ESpaDa-Ego-Dataset smol_transfer/data/espada-spatial \
    --task spatial_reasoning
export SMOL_DATA_CACHE="$PWD/smol_transfer/data/espada-spatial"
jupyter lab
```

On an already running Jupyter server, set `os.environ["SMOL_DATA_CACHE"]` to the prepared directory in the first notebook before the **Set run paths and select GPUs** cell. Notebook 2 consumes the exported VLM weights.

The converter uses one annotation family per run. It reads the original image, maps the ESpaDa question to `prompt` and the answer to `caption`, and serializes localization answers as JSON. It creates a portable Hugging Face DatasetDict with embedded images and a `provenance.json` listing the scenes and record counts. Its default 90/10 split uses seed 42 and keeps all records for an exported scene in the same split. Supply at least two accepted scenes containing the selected task. This split is for the demo. To reproduce a study split, supply a prepared DatasetDict and its provenance using the same interface.

Supported tasks in the default layout are `general_captioning`, `bboxing`, `pointing`, `general_vqa`, `robotics_related_vqa`, `spatial_reasoning` and `combined_pointing_spatial`. Pass `--data-config` if you changed the pipeline export layout. Use a new output directory for each conversion.

## Run profiles

| Setting | Smoke (default) | Full demo |
| --- | --- | --- |
| EgoSafety train / validation examples | 12 / 4 | 1,024 / 128 |
| VLM training | 3 updates | 5 epochs |
| Optional VLM benchmarks | 3 examples per benchmark | Full configured splits |
| SmolVLA training per backbone | 3 updates | 30,000 updates |
| Closed-loop evaluation per backbone | 10 Spatial tasks, 1 clean + 1 perturbed episode per task, up to 12 action steps | Same tasks and episodes, up to 280 action steps |

For the full demo, set `SMOL_SMOKE=0` and `SMOL_VLA_SMOKE=0` before starting Jupyter, or set `SMOKE = False` in both notebooks. Custom ESpaDa inputs use the supplied split sizes in either profile. To select a specific merged export, set `SMOL_SFT_MODEL` to its absolute path. Set `HF_HOME` to reuse a Hugging Face cache, or `SMOL_LIBERO_PLUS` for an existing LIBERO-Plus checkout. To run only the first notebook, use `bash setup_smol_transfer.sh core` and a Jupyter installation available in the launching shell.

## Relation to the preprint

Scaling the training schedule changes the amount of optimization. Reproducing a reported table additionally requires the corresponding ESpaDa supervision and splits, model revisions, benchmark selection and scoring protocol. The demo uses one initial state per Spatial task and selects a seeded texture or lighting variant. The paper's LIBERO evaluations span four suites, additional perturbation categories and five action-sampling seeds. LIBERO-PRO, RoboCasa365 and the paper's offline policy validation are outside this demo. The notebook VLM runner reports option accuracy and normalized exact match, which also differs from the paper protocol, especially for MSMU.

## Outputs

- `smol_transfer/vlm/<profile>/<run>/` contains training settings, checkpoints, merged weights and optional benchmark predictions.
- `smol_transfer/vla/<profile>/<run>/` contains the LIBERO split, policy configs and checkpoints, per-episode JSON, videos and the evaluation summary.
- `.venvs/` holds local environments and package caches. If a hosted Jupyter server uses a separate kernel directory, set `SMOL_JUPYTER_DATA_DIR` during setup.
