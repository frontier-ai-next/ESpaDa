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

## Remaining runtime checks

The full legacy orchestration and loader paths remain available. On this host,
the native `full` run stopped at missing `ESPADA_RAM_ROOT` for tagging and
missing `ESPADA_VLM_MODEL_NAME_1` for captioning. The RAM/YOLO-World/SAM2/depth/camera bundle and
production generation/Judge endpoints were unavailable for a successful
end-to-end run. Run `bash docker/run.sh verify-annotation` and then
`bash docker/run.sh annotate` on the configured CUDA host documented in the
README. Real RGB-D physical placement and open/closed video events were
not demonstrated. Video state changes were verified with controlled observed
endpoint states. The CPU video backend tracks visual regions and can fragment
tracks at overlaps.
