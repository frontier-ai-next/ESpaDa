# Build a target dataset from saved examples

The execution recipe determines which perception and annotation stages run. A dataset recipe selects from existing scene and episode revisions. A dataset build reads saved artifacts and verifies their media without initializing perception backends.

## Pin inputs

Create a snapshot manifest with an explicit list of revision artifacts. Paths are relative to the manifest. Each example's media paths are relative to its own document. The optional SHA-256 pin helps catch accidental changes to a supplied document.

```json
{
  "documents": [
    "exports/image-queries.json",
    "clips/clip-01/episode.json",
    {"path": "scenes/original-revision.json", "include_legacy_judge": true}
  ],
  "known_duplicate_groups": [["source-camera-a", "source-camera-a-copy"]]
}
```

A strict query export supplies `scene_id`, `revision`, its media reference, and its `examples`. A video export supplies an episode revision and the frame paths for each temporal example. You can also use an inline `examples` array of normalized rows when adapting a data source. Each row has an ID, scene or episode ID, version, source ID, task, status, evidence records with `source` and `id`, and the `images`, `question`, and `answer` fields. Supply `object_categories`, `relations`, `challenges`, and `group_ids` where the source provides them. A document can also provide `source_id` and `group_ids` for all of its examples.

The builder checks a linked scene revision and matches each exported image and mask to its recorded hash. Episode inputs verify every registered frame against its saved hash. Each temporal example must contain exactly the ordered frames of its event.

Legacy import is opt-in per document and requires saved judge decisions. It reads reviewed caption and QA records from the original scene revision, gives them source `legacy_judge` and status `unverified`, and rejects a scene that has edits after those records were generated. Set `statuses` to include `unverified` to select them. Default recipes accept only `supported`. Other available statuses are `unknown` and `ambiguous`; their answer text should express that uncertainty.

## Select and export

With `PYTHONPATH=src` and Pillow installed, use the same snapshot with different recipe files.

```sh
python -m espada_pipeline dataset snapshot.json configs/dataset-multitask.json out/multitask
python -m espada_pipeline dataset snapshot.json configs/dataset-localization.json out/localization
```

The localization recipe produces a Hugging Face `DatasetDict` that the project's SmolVLM loader can train on. Install `datasets>=4,<5` and Pillow for this export. The transfer collator consumes one image per item. Temporal and other multi-image rows are recorded with reason `unsupported_media` in SmolVLM exports. Mask targets are recorded with reason `unsupported_target`. Use JSONL for these examples, including mask and ordered frame assets. Each format includes split JSONL files with the legacy three fields and copied, content-addressed media. Manifest rows follow the order of the corresponding JSONL and Hugging Face splits. Empty splits remain
in the manifest and JSONL export. The Hugging Face DatasetDict stores only
splits with examples.

Scene coordinates use the raw image pixels. Decode the source assets referenced by JSONL with automatic EXIF rotation disabled. For the Hugging Face export, an image with an EXIF orientation is embedded as a lossless PNG of the raw pixel raster so loader rotation cannot move box or point targets.

The training loader uses `train` and `validation`. SmolVLM export needs at least two independent selected groups. To validate a batch with the same collator, save the following processor settings to `out/sft-settings.json`, or use the settings from the transfer notebook. For an offline check, pass the processor directory with `--processor`.

```json
{
  "model": {
    "repo_id": "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
    "revision": "7b375e1b73b11138ff12fe22c8f2822d8fe03467",
    "max_sequence_length": 4096
  },
  "caption_prompt": "Describe the action in this image."
}
```

```sh
python transfer/smolvlm_train.py check-batch --cache out/localization \
  --config out/sft-settings.json --split train --batch-size 2
```

This check loads processor and tokenizer files at the configured model revision. It prints tensor shapes including `labels` and requires the transfer dependencies. No checkpoint weights are used for this check.

## Recipe fields

| Field | Effect |
| --- | --- |
| `format` | `jsonl` for single- or multi-image examples, or `smolvlm` for single-image training. |
| `task_mix` | Integer weights for `qa`, `localization`, `caption`, and `temporal`. When `count` is set, weights determine task quotas. |
| `count` | Target sample count. Unfilled quotas are reported by task and examples are never duplicated to fill them. Without a count all eligible examples can be selected. |
| `object_categories`, `relations`, `challenges` | Optional allowlists. At least one value must match within each configured field. Example metadata can express similar objects or multiple conditions. Stored inventories also supply `same_class`, `identity_ambiguity`, and `overlapping_boxes` scene flags when present. Overlap is based on image coordinates. |
| `evidence_sources`, `statuses` | Optional source allowlist and explicit status policy. If evidence sources are restricted, every cited source must be allowed. |
| `max_per_scene`, `max_per_prompt` | Global caps on examples per scene or episode and normalized question. Exact media, question, and answer repeats are removed separately. |
| `split_weights`, `seed` | Integer group allocation weights for `train`, `validation`, and `test`, and a deterministic selection and split seed. The allocation unit is the source group, so record counts can vary with group size. |
| `group_by_source` | Group records sharing a source ID by default. Scene identity, episode identity, explicit relationships, and exact image hashes are always grouped. |
| `near_duplicate_bits` | Optional Hamming threshold from 0 to 8 for a 64-bit orientation-normalized grayscale difference hash. This can match resized copies and can merge unrelated images with similar gradients. Set to `null` to disable it. |

Connected groups include all frames from the same episode, explicit group IDs, duplicate source lists, and shared image bytes. Episodes with the same original video digest stay together. An episode can connect rows even when it contains zero eligible examples. Grouping happens before selection so an excluded record can still connect related sources. Review the manifest when different revisions or labels for the same underlying image are expected.

The manifest records input documents and SHA-256 digests, media digests, parameters, versions, evidence, per-split example order, group IDs and exclusions. Save it with the recipe and immutable inputs to reproduce selection. Temporal records retain ordered frame references. Strict multiple-choice records retain the negative-option evidence supplied by the query engine. JSONL preserves the text and typed answer from upstream.
