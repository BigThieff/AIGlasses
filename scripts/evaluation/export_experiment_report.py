import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT_STR = str(REPO_ROOT)
if REPO_ROOT_STR not in sys.path:
    sys.path.insert(0, REPO_ROOT_STR)

from src.evaluation.metrics import compute_metrics
from src.filtering.one_euro import OneEuroFilter
from src.tracking.baseline_mapping import build_feature_vector, load_linear_mapper


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a markdown report for the baseline gaze experiment")
    parser.add_argument("--input", type=str, default="data/calibration/calibration_samples.jsonl", help="Calibration JSONL file")
    parser.add_argument("--model", type=str, default="data/processed/linear_mapper.json", help="Path to fitted linear mapper")
    parser.add_argument("--output", type=str, default="docs/reports/first_experiment_report.md", help="Markdown report output path")
    return parser.parse_args()


def load_samples(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def load_manifest(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    model_path = Path(args.model)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = input_path.with_suffix(".manifest.json")

    mapper = load_linear_mapper(str(model_path))
    samples = list(load_samples(input_path))
    predicted_points = [mapper.predict(build_feature_vector(sample)) for sample in samples]
    x_filter = OneEuroFilter(min_cutoff=1.0, beta=0.01)
    y_filter = OneEuroFilter(min_cutoff=1.0, beta=0.01)
    filtered_points = []
    for sample, predicted_point in zip(samples, predicted_points):
        timestamp = float(sample["timestamp"])
        filtered_points.append(
            (
                x_filter.filter(predicted_point[0], timestamp),
                y_filter.filter(predicted_point[1], timestamp),
            )
        )

    metrics = compute_metrics(samples, predicted_points)
    filtered_metrics = compute_metrics(samples, filtered_points)
    manifest = load_manifest(manifest_path)

    error_delta = metrics.mean_error - filtered_metrics.mean_error
    jitter_delta = metrics.mean_jitter - filtered_metrics.mean_jitter

    report = f"""# First Experiment Report

## Overview

- Experiment ID: {manifest.get("experiment_id", "unknown")}
- Samples recorded: {manifest.get("sample_count", metrics.sample_count)}
- Calibration samples: {metrics.sample_count}
- Groups: {metrics.group_count}
- Settle time: {manifest.get("settle_time", "n/a")}
- Sample time: {manifest.get("sample_time", "n/a")}
- Pause time: {manifest.get("pause_time", "n/a")}

## Metrics

### Raw baseline

- Mean error: {metrics.mean_error:.6f}
- Max error: {metrics.max_error:.6f}
- Mean jitter: {metrics.mean_jitter:.6f}

### Filtered baseline

- Mean error: {filtered_metrics.mean_error:.6f}
- Max error: {filtered_metrics.max_error:.6f}
- Mean jitter: {filtered_metrics.mean_jitter:.6f}

### Delta

- Error improvement: {error_delta:.6f}
- Jitter improvement: {jitter_delta:.6f}

## Notes

- Generated from the current baseline linear mapper.
- The filtered section applies the current One Euro filter settings used by the live preview.
- Use this file as the first reference point for future calibration, smoothing, and model changes.
"""

    with output_path.open("w", encoding="utf-8") as handle:
        handle.write(report)


if __name__ == "__main__":
    main()