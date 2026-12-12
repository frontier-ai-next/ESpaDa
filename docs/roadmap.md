# ESpaDa roadmap

Base: origin/main at `4188383359e54cdcea31521f9b7402701e9081d0`. The initial
checkout was empty. Work is isolated in a separate worktree from the clean clone.

| Stage | Acceptance path |
| --- | --- |
| B1 Scene contract | Unit checks passed. Capture all returned proposals and per-task eligibility. Bound localization questions to identifiable targets. |
| B2 Scene store | Unit checks cover migration, invalidation and review revisions. Publish immutable snapshots and apply a revision-checked review. |
| B3 Query engine | Unit checks cover stale facts, ambiguity and ID/order invariance. Execute checked operators against snapshots and render answers from the execution result. |
| B4 Task recipes | Real CPU run produced 12 examples and two refusals; resume and review re-export verified. Resolve requested outputs to the existing runner's stages and exercise a 2D plan. |
| B5 Action grounding | Visual placement verified on the desk photo. Florence-2 proposals stay unverified and preserve candidate geometry. |
| B6 Video | Replayed 90 recorded frames with 163 tracklets, 48 supported events and 30 temporal examples. Identity alternatives block temporal supervision. |
| B7 Dataset builder | Built JSONL and SmolVLM exports from one revision manifest and opened a real training batch. |

## Baseline findings

The grounder capped proposals after geometry filters and class-agnostic NMS.
Segmentation retained metadata for its input candidates but computed pointing
only for the objects selected by 3D quality and quotas. Final localization
claimed to cover every instance of the resulting labels. Scene geometry labels
such as touching and inside originate from cloud and box heuristics. The VLM
and judge have prompt-level rules alongside structural checks. The fixed DAG
runs all annotation families before validation and removes checkpoints after
commit. State previously identified samples by path.

## Scene contract (B1)

The inventory sidecar is `inventory.json` in the segmentation checkpoint.
It records original-image pixels, every proposal returned by the detector
wrapper, grounding and 3D exclusion reasons, per-candidate mask and point
availability, and duplicate proposals suppressed by NMS. The detector's own
threshold and raw result limit define what proposals it returns. Detection
leaves visible-frame completeness unknown. Per-task targets are separate from
inventory membership.

The legacy localization JSON retains images/question/answer. Its question
specifies the proposed centers and labels of the intended objects. Existing
free-form QA remains the VLM/judge path. The strict facts API distinguishes box
proximity and point inclusion from physical contact and containment.

Run `python -m unittest discover -s tests -p test_scene_inventory.py -v`.

## Integrated acceptance

- `python -m unittest discover -s tests -q` passed 76 tests. The dependency-free `run --dry-run` worked in all three profiles, and shell scripts passed syntax checks.
- `python tests/fixtures/verify_scene_recipe.py data/stack-acceptance/scene` used the OpenCV basketball image. The HOG and GrabCut recipe produced 12 examples and two refusals without depth, camera, Torch inference or VLM. Re-running reused the checkpoints, and an HTTP review correction generated a revision-linked export. Switching to spatial retained the original export byte for byte. The overlay showed an accurate left-hand player box and an inaccurate second proposal near the right-hand player.
- The action placement example confirmed two disjoint candidate regions, with 20,900 and 32,634 centers for a 52 × 24 pixel footprint. Florence-2 produced a visually accurate right-wheel candidate on a real photograph. It also proposed regions for a concealed wheel and an absent roof rack. All three are now exported at `unknown` with the model's candidate geometry and without a confirmed region. See [action grounding](action-grounding.md) for reproductions.
- The main video CLI processed 90 recorded frames from OpenCV `vtest.avi`. It saved 163 foreground-region tracklets, 48 supported events and 30 temporal examples. The inspected overlay showed a consistent right-hand pedestrian track and an ambiguous merged pair. See [video](video.md).
- The same saved input manifest, including the real basketball scene, the `vtest` episode and two controlled stills, yielded 8 localization, 12 QA and 12 temporal JSONL examples. The SmolVLM recipe yielded seven single-image localization examples across three split groups. The transfer collator accepted two rows using processor revision `7b375e1b73b11138ff12fe22c8f2822d8fe03467`, yielding tensor shapes `[2,13,3,512,512]` for `pixel_values` and `[2,925]` for `labels`. See [dataset building](dataset-builder.md).

## Pre-merge audit

The original B1–B6 snapshots failed the CPU suite because contract and
retention tests were updated only on B7. The audit moved those changes into
B1 and B2. The rebuilt sequence keeps each stage’s implementation and
regressions together.

- B1 stores object IDs with internal pointing records and derives their points
  from the same masks as the inventory.
- B2 separates segmentation input from region-enriched output. Cache resume
  validates both and tolerates explicitly compacted intermediates only when
  the final artifacts still match. SQLite prevents concurrent coordinators
  for a state root and can recover a damaged active snapshot JSON.
- B3 keeps contradictory evidence visible even when the caller provides fact
  IDs. Counts refuse unlocated competitors. The export validates and indexes
  evidence once per saved scene.
- B4 sends SAM2 work through the existing GPU batch dispatcher. CPU HOG and
  YOLO checkpoints have distinct paths. Export paths include the scene revision.
- B5 exports model proposals without asserting that a part exists or is absent.
  Polygon boxes and pixel-level mask ownership are checked together.
- B6 stops linking identity when a recently lost track competes with an active
  hypothesis. Episode manifests bind exported masks with SHA-256.
- B7 checks the scene's immutable image and mask references before selecting
  rows. Every episode frame participates in split grouping, even if the
  episode generated zero tasks. The SmolVLM adapter retains the unrotated
  pixel raster used by annotation coordinates.

## Full-profile follow-up

The Windows integration run used the `full` profile on the public OpenCV
basketball image and the COCO cats image. Each scene completed all 11 stages,
including Judge, validation and commit. The run used PyTorch 2.2 CPU and
compiled MMCV CPU ops, the original SHA-256-verified RAM++, YOLO-World and
Perspective Fields checkpoints, SAM 2.1 Hiera Tiny and DA3-SMALL. Qwen3.5-0.8B
generated annotations and a separate Qwen3-VL-2B-Instruct endpoint performed
Judge review over authenticated loopback. The final rerun reused all 22 stage
results and all eight exported files retained their hashes.

- RAM++ output matched the official `generate_tag` on two real frames.
  Production single-frame and two-frame batch tagging returned identical
  ordered tags.
- Perspective Fields now uses the upstream image augmenter. The old resize
  shifted vertical field of view by up to 8.215 degrees on the two checked
  frames. All six compared parameters match upstream after the change.
- DA3-SMALL processes independent images in a batch on CPU. The standalone
  model supplies relative depth. Saved coordinate frames carry that unit and
  the relation engine omits absolute distances and scale-dependent predicates.
- Structured VLM decoding checks object and fact references and keeps valid
  QA when another candidate fails. On token exhaustion the grouped request
  switches to a smaller schema. The optional grounding-label lock prevented a
  false `ball` label from replacing the detector's `doorway` label in the
  same saved image. The final export contains boxes, pointing records and
  captions. The separate Judge retained zero QA from these frames.
- The strict query export refused one ambiguous target and produced eight
  localization examples. Two dataset builds produced identical manifests and
  JSONL splits. The saved Hugging Face DatasetDict opened with six training
  rows and two validation rows. An empty optional test split remains in the
  JSONL and manifest.

## Remaining runtime checks

The CUDA production setup with the study's larger DA3, SAM 2.1, generation
and Judge models needs its own integration and quality pass. Real RGB-D
physical placement and open/closed video events were not demonstrated.
Video state changes were verified with controlled observed endpoint states.
The CPU video backend tracks visual regions and can fragment tracks at overlaps.
