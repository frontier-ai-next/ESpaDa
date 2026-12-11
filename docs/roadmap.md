# ESpaDa roadmap

Base: origin/main at `4188383359e54cdcea31521f9b7402701e9081d0`. The initial
checkout was empty. Work is isolated in a separate worktree from the clean clone.

| Stage | Acceptance path |
| --- | --- |
| B1 Scene contract | Unit checks passed. Capture all returned proposals and per-task eligibility. Bound localization questions to identifiable targets. |
| B2 Scene store | Unit checks cover migration, invalidation and review revisions. Publish immutable snapshots and apply a revision-checked review. |
| B3 Query engine | Unit checks cover stale facts, ambiguity and ID/order invariance. Execute checked operators against snapshots and render answers from the execution result. |
| B4 Task recipes | Real CPU run produced 12 examples and two refusals; resume and review re-export verified. Resolve requested outputs to the existing runner's stages and exercise a 2D plan. |
| B5 Action grounding | Real image placement overlay verified; part model acceptance tracked in the action guide. Ground a visible part and export visual placement regions and overlays. |
| B6 Video | Verified recorded OpenCV footage: 90 frames, 111 local tracks and 30 temporal examples. Process a continuous clip and produce evidence-linked temporal training examples. |
| B7 Dataset builder | Select two datasets from the same saved documents and exercise the training loader. |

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
