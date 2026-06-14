# Calibration Data Format

This document defines the first calibration sample format for the gaze tracking prototype.

## Goals

- Keep the format simple enough for early experiments
- Store enough information to train a baseline mapping model
- Make it easy to replay and compare experiments later

## Sample fields

Each calibration sample should contain:

- `experiment_id`: identifier for the capture session
- `point_index`: index of the calibration point in the sequence
- `point_phase`: capture phase, typically `settle` or `sample`
- `timestamp`: capture time in seconds
- `target_x`: normalized target x coordinate in the range `[0, 1]`
- `target_y`: normalized target y coordinate in the range `[0, 1]`
- `face_detected`: whether MediaPipe found a face
- `landmark_count`: number of face landmarks returned
- `iris_left`: left iris center if available
- `iris_right`: right iris center if available
- `face_bbox`: coarse face bounding box if available
- `head_pose`: optional head pose vector or placeholder
- `image_width`: frame width
- `image_height`: frame height

## Storage format

Use JSON Lines (`.jsonl`) for the first version.

One line equals one sample. Example:

```json
{"timestamp": 1234567890.123, "target_x": 0.5, "target_y": 0.5, "face_detected": true, "landmark_count": 478, "image_width": 1280, "image_height": 720}
```

In addition to the sample file, the capture script also writes a session manifest next to it using the same base name and a `.manifest.json` suffix. The manifest stores:

- `experiment_id`
- `started_at`
- `finished_at`
- `sample_count`
- `point_counts`
- `phase_counts`
- `settle_time`
- `sample_time`
- `pause_time`
- `output`

## Calibration points

Start with a 5-point layout:

- center
- top-left
- top-right
- bottom-left
- bottom-right

Later versions can extend this to 9 points or more.

## Capture flow

The first version uses a two-stage flow for each point:

1. `settle` phase: the user looks at the point and the system waits for the eye pose to stabilize
2. `sample` phase: the system writes JSONL rows for a short sampling window

This makes the collected data easier to compare across sessions and reduces noisy frames at the start of each target point.

## Notes

- The first version does not need perfect head pose estimation.
- A missing field is allowed if the detection step fails, but the sample should still be recorded.
- Keep the format stable once data collection starts so experiments stay comparable.
