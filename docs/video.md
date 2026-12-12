# Short video episodes

`espada video` decodes a bounded contiguous interval, segments foreground regions
and tracks observations through consecutive frames. It writes one versioned
`episode.json`, original decoded frames, PNG masks, and annotated overlay PNGs.
The CPU profile uses OpenCV MOG2 and PyAV. It needs no model weights, depth,
camera calibration, or VLM credentials.

```bash
python -m pip install 'av==15.1.0'
# For an environment without OpenCV, install the CPU package.
python -m pip install 'opencv-python-headless==4.11.0.86'
espada video walk.avi output/walk --video-id walk --episode-id walk-01 --config configs/video.json
python -m unittest discover -s tests -p test_scene_video.py -v
```

The output path must be new. A decoding or validation error leaves it
unpublished. The JSON policy overrides defaults in `VideoPolicy`. Set
`frame_start` and `frame_limit` to choose a bounded interval. A repeated
`--cut N` declares each decoded frame index where continuity restarts.
Missing/nonmonotonic PTS, a gap beyond the configured timespan, and frame size
changes are handled separately. Frames with missing PTS or corruption stop the
run. The original signed PTS and rational time base are authoritative.

## Observations and limitations

MOG2 works on fixed-view footage with moving foreground. It can split one
physical object, merge overlapping objects, miss stationary objects, and
react to camera motion or lighting. The policy rejects widespread image
changes. A track identifies a locally consistent image region. Its
association uses a unique mutual label/proximity or overlap match between
adjacent observations. A recently lost compatible track is still a competing
identity. A contested detection starts an unresolved track and lists the
plausible alternatives; no supervision spans that contested association.
An unresolved track does not extend the lifetime of those alternatives.
A missed region has unknown visibility. Boundary visibility events describe
image observations.

Supply `--observations detections.json` to use detections or human-reviewed
observations from another backend. Each item must have the observed box,
label and evidence provenance. Missing frame entries are unknown. An
explicit empty `detections` array is an observed frame with zero detections.

```json
{
  "frames": [{
    "frame_index": 0,
    "detections": [{
      "label": "lid",
      "bbox_xyxy": [20, 33, 75, 120],
      "source": "manual_review",
      "version": "1",
      "basis": "Lid and hinge visible.",
      "state": {
        "value": "closed",
        "status": "supported",
        "source": "manual_review",
        "version": "1",
        "basis": "Lid aligned with the rim."
      }
    }]
  }]
}
```

An entry with `"scene": "relative/path/to/revision.json"` in place of
`"detections"` uses the saved scene inventory directly. The saved source image
must decode to the same RGB pixels as that video frame. Its revision and
object IDs are attached to the track observations. A saved mask must match
its digest and dimensions, and a supplied point must lie in its mask. An
inventory record with unresolved duplicates cannot establish a temporal
identity. The same image-coordinate
evidence and explicit object scopes are shared by static and temporal tasks.
The timeline records image-position changes, horizontal-order changes,
boundary visibility observations and supported open/closed state transitions.
Image motion uses image pixel coordinates and includes apparent motion caused
by the camera. The open/closed operator requires affirmative endpoint state
evidence. Relative order uses tracked points rather than physical or metric
geometry. For robot logs, `--robot-state telemetry.json` accepts
`{"records":[{"timestamp_seconds":1.2,"state":{},"action":[]}]}` on the same
time axis. Original records are retained and associated with the continuous
segment when the interval identifies one uniquely.

## Episode schema and examples

`episode.json` has schema version 1. Its revision hashes the inputs, policy,
algorithm version and backend versions. Frames carry stable IDs, original
presentation timestamps and root-relative image and overlay paths. Track
observations refer to frame IDs and retain boxes, points, optional masks and
their SHA-256 digests, visibility, identity status, competing track IDs and
provenance. Event and
fact intervals reference every frame in the uninterrupted association chain.
The policy caps the frame count per example at `max_example_frames`. Supported temporal examples use `images/question/answer` and include
the evidence, episode and event IDs in provenance. Their image paths are
relative to the episode's export directory. Episode examples can be collected
without decoding or running perception again.

## Recorded-footage smoke test

```bash
curl -fL https://raw.githubusercontent.com/opencv/opencv/4.11.0/samples/data/vtest.avi -o /tmp/vtest.avi
espada video /tmp/vtest.avi /tmp/espada-vtest --video-id opencv-vtest --episode-id vtest-01 --config configs/video.json
```

Inspect the overlays and the corresponding `episode.json` evidence endpoints
before collecting temporal examples from a clip.

The smoke run used OpenCV 4.11.0 and PyAV 15.1.0. The sample input SHA-256 was
`45cddc9490be69345cbdab64ca583be65987e864ca408038e648db99e10516cf`.
The first 90 frames covered source PTS 0.0–8.9 seconds. With algorithm version 2
they produced 163 region tracks, 48 fact/event records and 30 temporal examples.
The longest visible track spanned 51 consecutive frames. Inspection at 3.9,
5.6, 7.3, and 8.9 seconds confirmed that the rightmost pedestrian kept that
track. A merged pair and several later associations remained unresolved.
The checks verified 330 in-mask points and their mask hashes, all 90 frame
hashes, and the frame chains for all 30 examples. Two runs produced identical
episode JSON. Controlled tests also cover competing active and lost tracks,
discontinuities, camera changes, and explicitly observed state transitions.
