import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT_STR = str(REPO_ROOT)
if REPO_ROOT_STR not in sys.path:
    sys.path.insert(0, REPO_ROOT_STR)

from src.evaluation.metrics import compute_metrics
from src.tracking.baseline_mapping import build_feature_vector, load_linear_mapper


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the fitted baseline gaze mapper")
    parser.add_argument("--input", type=str, default="data/calibration/calibration_samples.jsonl", help="Calibration JSONL file")
    parser.add_argument("--model", type=str, default="data/processed/linear_mapper.json", help="Path to fitted linear mapper")
    return parser.parse_args()


def load_samples(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    model_path = Path(args.model)

    mapper = load_linear_mapper(str(model_path))
    samples = list(load_samples(input_path))

    if not samples:
        raise ValueError(f"No samples found in {input_path}")

    predicted_points = [mapper.predict(build_feature_vector(sample)) for sample in samples]
    metrics = compute_metrics(samples, predicted_points)

    report = {
        "sample_count": metrics.sample_count,
        "mean_error": metrics.mean_error,
        "max_error": metrics.max_error,
        "mean_jitter": metrics.mean_jitter,
        "group_count": metrics.group_count,
    }

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
