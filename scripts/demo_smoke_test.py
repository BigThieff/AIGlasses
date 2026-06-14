import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT_STR = str(REPO_ROOT)
if REPO_ROOT_STR not in sys.path:
    sys.path.insert(0, REPO_ROOT_STR)

from src.evaluation.metrics import compute_metrics
from src.filtering.one_euro import OneEuroFilter
from src.tracking.baseline_mapping import build_feature_vector, fit_linear_mapper, LinearGazeMapper


CALIBRATION_POINTS = [
    (0.5, 0.5),
    (0.2, 0.2),
    (0.8, 0.2),
    (0.2, 0.8),
    (0.8, 0.8),
]


def ensure_directories() -> None:
    Path("data/demo").mkdir(parents=True, exist_ok=True)
    Path("docs/reports").mkdir(parents=True, exist_ok=True)


def generate_sample(experiment_id: str, point_index: int, phase: str, timestamp: float, target_x: float, target_y: float, rng: random.Random) -> dict:
    noise = lambda scale: rng.uniform(-scale, scale)
    iris_left_x = 780.0 * target_x + 65.0 * target_y + 25.0 + noise(6.0)
    iris_left_y = 40.0 * target_x + 760.0 * target_y + 18.0 + noise(6.0)
    iris_right_x = 790.0 * target_x + 60.0 * target_y + 22.0 + noise(6.0)
    iris_right_y = 38.0 * target_x + 770.0 * target_y + 16.0 + noise(6.0)
    face_bbox_x = 120.0 + 180.0 * target_x + noise(8.0)
    face_bbox_y = 90.0 + 170.0 * target_y + noise(8.0)
    face_bbox_width = 320.0 + 22.0 * (1.0 - target_x) + noise(5.0)
    face_bbox_height = 250.0 + 20.0 * (1.0 - target_y) + noise(5.0)
    head_pose_x = 0.08 * math.sin(target_x * math.pi) + noise(0.01)
    head_pose_y = 0.08 * math.cos(target_y * math.pi) + noise(0.01)
    head_pose_z = 0.05 * (target_x - target_y) + noise(0.01)

    return {
        "experiment_id": experiment_id,
        "point_index": point_index,
        "point_phase": phase,
        "timestamp": timestamp,
        "target_x": target_x,
        "target_y": target_y,
        "face_detected": True,
        "landmark_count": 478,
        "image_width": 1280,
        "image_height": 720,
        "iris_left_x": iris_left_x,
        "iris_left_y": iris_left_y,
        "iris_right_x": iris_right_x,
        "iris_right_y": iris_right_y,
        "face_bbox_x": face_bbox_x,
        "face_bbox_y": face_bbox_y,
        "face_bbox_width": face_bbox_width,
        "face_bbox_height": face_bbox_height,
        "head_pose_x": head_pose_x,
        "head_pose_y": head_pose_y,
        "head_pose_z": head_pose_z,
    }


def write_jsonl(path: Path, samples: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample, ensure_ascii=False) + "\n")


def write_manifest(path: Path, samples: list[dict], experiment_id: str, settle_time: float, sample_time: float, pause_time: float) -> None:
    point_counts = Counter(sample["point_index"] for sample in samples)
    phase_counts = Counter(sample["point_phase"] for sample in samples)
    manifest = {
        "experiment_id": experiment_id,
        "started_at": samples[0]["timestamp"] if samples else 0.0,
        "finished_at": samples[-1]["timestamp"] if samples else 0.0,
        "sample_count": len(samples),
        "point_counts": dict(point_counts),
        "phase_counts": dict(phase_counts),
        "settle_time": settle_time,
        "sample_time": sample_time,
        "pause_time": pause_time,
        "output": str(path.with_suffix(".jsonl")),
    }
    with path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def fit_and_save_model(samples: list[dict], output_path: Path) -> LinearGazeMapper:
    mapper = fit_linear_mapper(samples)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump({"weights": mapper.weights.tolist()}, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    return mapper


def run_evaluation(samples: list[dict], mapper: LinearGazeMapper) -> tuple[dict, dict]:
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

    raw_metrics = compute_metrics(samples, predicted_points)
    filtered_metrics = compute_metrics(samples, filtered_points)

    return (
        {
            "sample_count": raw_metrics.sample_count,
            "mean_error": raw_metrics.mean_error,
            "max_error": raw_metrics.max_error,
            "mean_jitter": raw_metrics.mean_jitter,
            "group_count": raw_metrics.group_count,
        },
        {
            "sample_count": filtered_metrics.sample_count,
            "mean_error": filtered_metrics.mean_error,
            "max_error": filtered_metrics.max_error,
            "mean_jitter": filtered_metrics.mean_jitter,
            "group_count": filtered_metrics.group_count,
        },
    )


def write_demo_report(output_path: Path, experiment_id: str, raw_metrics: dict, filtered_metrics: dict, sample_count: int, settle_time: float, sample_time: float, pause_time: float) -> None:
    report = f"""# Demo Smoke Test Report

## Overview

- Experiment ID: {experiment_id}
- Samples recorded: {sample_count}
- Settle time: {settle_time}
- Sample time: {sample_time}
- Pause time: {pause_time}

## Metrics

### Raw baseline

- Mean error: {raw_metrics["mean_error"]:.6f}
- Max error: {raw_metrics["max_error"]:.6f}
- Mean jitter: {raw_metrics["mean_jitter"]:.6f}

### Filtered baseline

- Mean error: {filtered_metrics["mean_error"]:.6f}
- Max error: {filtered_metrics["max_error"]:.6f}
- Mean jitter: {filtered_metrics["mean_jitter"]:.6f}

### Delta

- Error improvement: {raw_metrics["mean_error"] - filtered_metrics["mean_error"]:.6f}
- Jitter improvement: {raw_metrics["mean_jitter"] - filtered_metrics["mean_jitter"]:.6f}

## Notes

- This report is generated from synthetic calibration data.
- It validates the full offline pipeline without a camera or real user samples.
"""

    with output_path.open("w", encoding="utf-8") as handle:
        handle.write(report)


def main() -> None:
    ensure_directories()

    experiment_id = "demo-smoke-test"
    settle_time = 0.5
    sample_time = 1.0
    pause_time = 0.2

    rng = random.Random(42)
    samples: list[dict] = []
    timestamp = 1_725_000_000.0
    samples_per_point = 12

    for point_index, (target_x, target_y) in enumerate(CALIBRATION_POINTS, start=1):
        for sample_index in range(samples_per_point):
            phase = "settle" if sample_index < 3 else "sample"
            samples.append(
                generate_sample(
                    experiment_id=experiment_id,
                    point_index=point_index,
                    phase=phase,
                    timestamp=timestamp,
                    target_x=target_x,
                    target_y=target_y,
                    rng=rng,
                )
            )
            timestamp += 0.03
        timestamp += pause_time

    input_path = Path("data/demo/calibration_samples.jsonl")
    manifest_path = Path("data/demo/calibration_samples.manifest.json")
    model_path = Path("data/demo/linear_mapper.json")
    report_path = Path("docs/reports/demo_smoke_report.md")

    write_jsonl(input_path, samples)
    write_manifest(manifest_path, samples, experiment_id, settle_time, sample_time, pause_time)

    mapper = fit_and_save_model(samples, model_path)
    raw_metrics, filtered_metrics = run_evaluation(samples, mapper)
    write_demo_report(report_path, experiment_id, raw_metrics, filtered_metrics, len(samples), settle_time, sample_time, pause_time)

    summary = {
        "input": str(input_path),
        "manifest": str(manifest_path),
        "model": str(model_path),
        "report": str(report_path),
        "sample_count": len(samples),
        "raw_mean_error": raw_metrics["mean_error"],
        "filtered_mean_error": filtered_metrics["mean_error"],
        "raw_mean_jitter": raw_metrics["mean_jitter"],
        "filtered_mean_jitter": filtered_metrics["mean_jitter"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()