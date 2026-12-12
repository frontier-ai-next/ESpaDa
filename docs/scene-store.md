# Scene snapshots and review

The full profile publishes each accepted image to `data/state/scenes`. An
immutable JSON revision points to content-addressed image and mask assets.
`scenes.sqlite3` holds each scene's active revision. Use the image path hash
from the checkpoint directory or the state database as the scene ID.

```sh
python -m espada_pipeline scene head SCENE_ID
python -m espada_pipeline scene review SCENE_ID --port 7878
python -m espada_pipeline scene correct SCENE_ID REVISION correction.json
```

Open the loopback address printed by review. Use the object ID shown in the
overlay. The browser and CLI accept the same JSON and compare against the head
revision. For example, submit
`{"kind":"label","object_id":"cup_0","value":"bowl","basis":"visible rim"}`.
Use `kind: attribute` with `key` and `value`, `kind: relation` with
`target_id`, `predicate`, `frame` and `value` (supported, contradicted or
unknown), or `kind: box` with `value: [x1,y1,x2,y2]` in image pixels.
Box changes invalidate the old mask, point and affected spatial facts.
The scene store reapplies corrections when inference is repeated on identical
image content. Changed proposal geometry produces a review conflict.

## Migration and cache

Keep the existing state database and output paths. Older SQLite records lack
fingerprints and are recomputed on the next production run. Immutable snapshots
are newly created, and the historical legacy export paths remain supported.
Records and judge decisions embedded in a snapshot preserve the original
inference and judge outputs. Use the executable exporter for reviewed labels
and relations. For output-driven recipe snapshots, the review interface
reruns the stored queries on the new revision and links the current export.
Each export remains associated with its own immutable revision. The manual
`query` command can re-export any subset of queries.

Cache entries include source content, stage configuration, applicable prompt
content, checkpoint content when present, model revision overrides, output
digests and parent output digests. Execution worker counts are independent.
Missing files invalidate the producing stage and consumers. Keep checkpoints
to enable partial reruns. Set `storage.retain_scene_artifacts` to retain
historical copies of intermediate payloads alongside required images and masks.
Removing working checkpoint assets recovers space and triggers recomputation
when a later run needs them. Set `storage.checkpoint_retention` to `compact`
to remove full-profile checkpoints after publishing each scene. A verified
unchanged final export can still be reused, and invalidating it rebuilds any
needed compacted stages. Saved scene revisions stay readable.
The active revision has a recovery record in SQLite so damage to its JSON
file does not silently discard reviews. One coordinator can write a given
pipeline state root at a time.

The full profile exports numeric distance evidence only when
`scene_geometry.metric_calibration` records a calibration basis for the inputs.
Its values are model-based estimates. Without calibration, relative-depth
observations remain usable for qualitative queries.

External API model names can float. Set `model_revisions` in pipeline JSON
keyed by stage to record known model versions. Unversioned VLM reuse defaults
to `reuse`; choose `refresh` in `storage.unversioned_vlm_cache` to repeat
unversioned VLM results on each run.
