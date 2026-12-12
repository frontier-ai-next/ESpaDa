# Execution recipes

```sh
python -m espada_pipeline run --dry-run --profile 2d
python -m espada_pipeline run --profile 2d
python -m espada_pipeline run --profile spatial
python -m espada_pipeline run --outputs box,mask,spatial
python -m espada_pipeline run --profile full
```

The full profile is the original VLM and Judge flow. Image-only recipes
publish a snapshot and a strict task document at
`data/state/scene-exports/REVISION/strict.json`. A run with a different set of
outputs keeps the earlier export available for reproducible datasets. Select outputs `box`, `point`, `mask`, and
`spatial` independently. Spatial uses original-image box center relations
with a configurable pixel ambiguity margin. The 2D and spatial profiles
skip depth, camera, lifting, and the VLM Judge by construction.

Profiles can be named in `task_recipes.profiles` in pipeline JSON. The default
grounding backend uses production RAM and YOLO-World and uses SAM2 for
`point` or `mask`. Choose `task_recipes.grounding_backend: opencv_hog` to
run on CPU with Pillow, NumPy and OpenCV. This alternative detects people with
the OpenCV default HOG model and computes foreground masks with GrabCut.
The pipeline records both the backend and its candidate exclusions. It keeps
detection coverage unknown even when the model returns zero proposals.

The dry run reports the resolved stages, backends, and checkpoint usage.
Cached results are verified against actual files during normal execution.
To re-export a corrected scene without perception, use the `query` command.

Use `espada refine SNAPSHOT OBJECT REVIEW.json` for one HOG pass on the
selected crop, or add `--anchor ID --predicate left_of` to recheck one
image-plane relation. Both produce a review suggestion without editing the
snapshot. The policy controls crop padding, proposal limit, and relation margin.

## CPU acceptance

Run `python tests/fixtures/verify_scene_recipe.py data/recipe-verification`
with OpenCV, NumPy, Pillow and the project installed, or set `PYTHONPATH=src`.
The script downloads OpenCV 4.11.0’s basketball fixture, resolves and runs the
CPU recipe twice, submits a correction through the local review endpoint,
and exports the corrected task. `review-overlay.png` shows the reviewed boxes.
