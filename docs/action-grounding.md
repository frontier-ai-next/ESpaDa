# Action grounding from a saved scene

Run action grounding on one saved scene revision. A lightweight environment needs NumPy and Pillow. Install Requests for the part command. These commands read the source RGB image and full-frame masks named by the snapshot. Relative paths resolve against the snapshot's directory. Pass `--asset-root` if the snapshot is stored separately from its assets. The snapshot revision, source content and dimensions must match. Mask hashes are verified when present.

## Functional parts

Use an OpenAI-compatible multimodal model with visual grounding support. Set `ESPADA_ACTION_VLM_BASE_URL`, `ESPADA_ACTION_VLM_API_KEY`, and `ESPADA_ACTION_VLM_MODEL_NAME_1` in the environment or private `environments/pipeline.env` file. The base URL ends before `/chat/completions`. This path requires one model name, so each observation can identify its source. Set `vlm.revision` in a copy of `configs/action_grounding.json` to record a pinned model revision. Omitted revisions remain unknown. Prompt changes produce a different prompt hash.

```sh
python -m espada_pipeline action part data/scenes/example/snapshot.json \
  --object mug_1 --query "the visible handle on the selected object" \
  --output data/review/example-handle
```

The VLM sees a resized crop of the chosen object's box. Its response is kept
as a model observation, including visible, concealed, absence, and uncertainty.
A model response from a crop cannot establish whether the part exists or
belongs to the selected object. Part exports therefore carry `status: unknown`
and leave `part_bbox` empty. A valid region is written as `candidate_bbox` and,
when available, `candidate_polygon` in original-image pixels. A cyan candidate
passes geometric checks. An orange candidate failed a geometric check and the
export includes the reason. These checks cover crop extent, usable pixel size,
and overlap with the selected and competing instances. For a polygon the
overlap uses its pixel footprint. The export can support visual review.

### Local referring-expression segmentation

Choose `--backend florence` to ground a visible region using the pinned
`florence-community/Florence-2-base-ft` checkpoint. The adapter uses Torch and
Transformers 4.57.6 with the checkpoint's built-in processor. It exports a
single candidate polygon and its box in original-image pixels. A missing
or unresolved polygon leaves the candidate fields empty. The model may
localize the wrong region, especially for fine parts or ambiguous expressions.

```sh
SNAPSHOT=$(python tests/fixtures/action_car_demo.py data/review/car-demo)
python -m espada_pipeline action part "$SNAPSHOT" --object car \
  --query "the wheel on the right" --backend florence --output data/review/right-wheel
```

The example publishes a photo with a manually reviewed whole-car box. Use
`--model-path DIRECTORY` to run a predownloaded safetensors checkpoint
offline. Local runs record the weight-file SHA-256. The default revision is
`0b03b6f15a4a211370fb204aee4e7dd48887ea37`; its weight file SHA-256 is
`ab06dea66b16d5e54513256d64854be2194443452fd0d84353b40a278bf87d42`.
The original image is from the Transformers documentation sample set. On this
fixture, Florence-2 returned a 13-vertex polygon around the right wheel with
original-image box `[454, 276, 553, 371]`. The overlay was inspected against
the two visible wheels. Other queries on the same photo exposed errors: the
left-wheel polygon covered only part of the target, a request for the
concealed far-side wheel returned the visible wheel, and an absent roof rack
returned a small roof polygon. Geometry checks confer no semantic review.
Review Florence proposals before using them as supervision.

## Visual placement

Select a support surface by ID and pass a controlled instruction through one or more `--relative RELATION ANCHOR` constraints. The relations are `left of`, `right of`, `above`, `below` and `near`. Directional constraints compare centers under consideration to the specified anchor's box edges. Near uses distance to that box and `policy.near_distance_px`. Multiple constraints form a conjunction. The algorithm considers every object in the inventory as a potential obstacle except the support itself.

```sh
python -m espada_pipeline action placement data/scenes/example/snapshot.json \
  --surface desk_0 --relative "left of" mug_1 --relative "below" clock_0 \
  --footprint-px 40 30 --output data/review/example-placement
```

Choose `--footprint-px WIDTH HEIGHT` to test an axis-aligned footprint in pixels. Provide `--size-mm WIDTH HEIGHT --mm-per-pixel SCALE` when you have a known, isotropic scale across the visible plane. Millimeter dimensions alone remain in the result and the footprint stays unchecked. All results are visual candidate centers. Even with scale, physical fit remains unverified. Image perspective, hidden obstacles, depth clearance and robot reachability can affect real placements.

Supported centers fit the supplied extent within the support mask and clear visible obstacle masks. A support box or an obstacle without a mask contributes uncertainty. The action produces a union of possible centers, including disjoint areas, and can return an empty region. Green marks candidate centers, amber marks uncertain centers, and red marks excluded centers within the visible surface. Full-frame binary PNGs preserve all three regions.

## Export and verification

An action writes `action.json`, `overlay.png` and any region masks to a new directory. The JSON names the source revision, image hash, object IDs, coordinate convention, evidence and output files. This command preserves the snapshot and can be repeated into another output directory after a review edit.

```sh
PYTHONPATH=src python -m unittest discover -s tests -p test_scene_actions.py -v
PYTHONPATH=src python tests/fixtures/action_scene_demo.py data/review/action-demo
python -m espada_pipeline action placement data/review/action-demo/snapshot.json \
  --surface desk --relative "left of" mug --relative "below" clock \
  --footprint-px 32 24 --output data/review/action-demo-placement
python -m espada_pipeline action part data/review/action-demo/snapshot.json \
  --object mug --query "the visible loop handle" --output data/review/action-demo-handle
```

The example uses the repository's published desk photograph with a manually reviewed support polygon and obstacle boxes. The preexisting labels are visible in the source crop. The part command uses a real configured model, while the unit tests use controlled responses only for coordinate and uncertainty checks. Use clean source frames for dataset generation.

The desk example was run with the two anchors and a 32 × 24 pixel footprint. The result contained 61,904 candidate centers and 131,088 uncertain centers. The overlay was inspected against the desk boundary, the clock and mug constraints, and the projected case and phone boxes.

With `--footprint-px 52 24` and a different output directory, the same photo yielded two disconnected candidate regions of 20,900 and 32,634 centers. Their overlay showed the phone separating the two regions.

### Local model smoke test

This run used llama.cpp build b13171 with Vulkan on an RTX 4090, Qwen3.5-0.8B Q4_0 and its Q8_0 vision projector. Both model files came from `ggml-org/Qwen3.5-0.8B-GGUF` revision `1c0b5292de5ccd62235595d1557c0d70d46c3d9d`. The grammar constrains the response structure.

```sh
llama-server -m Qwen3.5-0.8B-Q4_0.gguf --mmproj mmproj-Qwen3.5-0.8B-Q8_0.gguf \
  --host 127.0.0.1 --port 18499 --alias espada-qwen-test -c 8192 -ngl 99 \
  --image-min-tokens 1024 --grammar-file configs/action_part.gbnf --parallel 1
```

Set `ESPADA_ACTION_VLM_BASE_URL=http://127.0.0.1:18499/v1`, `ESPADA_ACTION_VLM_API_KEY=local` for this unauthenticated loopback server and `ESPADA_ACTION_VLM_MODEL_NAME_1=espada-qwen-test`. In a copy of the action config in the same `configs` directory, set `vlm.revision` to `ggml-org/Qwen3.5-0.8B-GGUF@1c0b5292de5ccd62235595d1557c0d70d46c3d9d:Q4_0+mmproj-Q8_0` and `policy.max_crop_side` to `224`. Pass that copy as `--config` to the desk-photo part command.

The GPU run exported six requests with crop provenance and overlays. Two requests for the mug handle, the hidden mug underside, a notebook corner and a headphone earpiece produced whole-crop or nearly whole-crop predictions. The action marked those regions unknown and withheld a part box. The snap-on lid query produced an absence observation and no box. Its explanation was weak. The handle overlay was inspected and the VLM remained unable to localize any of the tested visible parts. This run verifies the live request and uncertainty path. Spatial localization quality requires a grounding model that resolves a part within the crop.
