# scripts

This folder contains runnable scripts for capture, calibration, and evaluation.

## First prototype

Run the MediaPipe preview script after installing dependencies:

```bash
pip install -r requirements.txt
python scripts/capture/mediapipe_preview.py
```

Use `--camera`, `--width`, and `--height` to change capture settings.

If OpenCV reports that the camera is not authorized on macOS, enable camera access for the app you are running from, such as Terminal or VS Code, under System Settings > Privacy & Security > Camera.

All camera-facing scripts now show a confirmation dialog before opening the camera. Declining the dialog exits the script without touching the camera.

## Camera probe

Check whether the laptop camera is available and save a test frame with:

```bash
.venv/bin/python scripts/capture/camera_probe.py
```

If the camera is working, the script prints the camera index status and saves a snapshot under `data/demo/`.

## Calibration capture

Capture first calibration samples with:

```bash
python scripts/calibration/capture_calibration.py
```

The script writes JSONL samples to `data/calibration/calibration_samples.jsonl` by default.
It now supports a two-stage dwell flow with `--settle-time`, `--sample-time`, `--pause-time`, and `--experiment-id`, and writes a matching manifest file next to the samples.

## Baseline fitting

Fit the first linear mapping model with:

```bash
python scripts/evaluation/fit_baseline_mapping.py
```

The fitted weights are saved to `data/processed/linear_mapper.json` by default.

## Live gaze preview

Preview the fitted gaze output on camera with:

```bash
python scripts/evaluation/live_gaze_preview.py
```

This script loads `data/processed/linear_mapper.json` by default and overlays the predicted gaze point on the frame.

## Baseline evaluation

Evaluate the fitted model on calibration samples with:

```bash
python scripts/evaluation/evaluate_baseline_mapping.py
```

The script prints summary metrics such as mean error and mean jitter.

## Raw vs filtered comparison

Compare raw and filtered metrics with:

```bash
python scripts/evaluation/compare_raw_filtered.py
```

This is useful for checking whether the smoothing parameters actually improve jitter without hurting accuracy too much.

## Experiment report

Generate a markdown report from the current baseline with:

```bash
python scripts/evaluation/export_experiment_report.py
```

The report is written to `docs/reports/first_experiment_report.md` by default.

## Offline smoke test

If you do not have a camera or real calibration data yet, run the full offline pipeline with:

```bash
.venv/bin/python scripts/demo_smoke_test.py
```

This generates synthetic calibration data under `data/demo/`, fits the baseline model, evaluates raw vs filtered metrics, and writes `docs/reports/demo_smoke_report.md`.
