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
    parser = argparse.ArgumentParser(description="Compare raw and filtered gaze metrics")
    parser.add_argument("--input", type=str, default="data/calibration/calibration_samples.jsonl", help="Calibration JSONL file")
    parser.add_argument("--model", type=str, default="data/processed/linear_mapper.json", help="Path to fitted linear mapper")
    parser.add_argument("--min-cutoff", type=float, default=1.0, help="One Euro filter min cutoff")
    parser.add_argument("--beta", type=float, default=0.01, help="One Euro filter beta")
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

    raw_predictions = []
    filtered_predictions = []
    x_filter = OneEuroFilter(min_cutoff=args.min_cutoff, beta=args.beta)
    y_filter = OneEuroFilter(min_cutoff=args.min_cutoff, beta=args.beta)

    for sample in samples:
        predicted_x, predicted_y = mapper.predict(build_feature_vector(sample))
        raw_predictions.append((predicted_x, predicted_y))

        timestamp = float(sample["timestamp"])
        filtered_x = x_filter.filter(predicted_x, timestamp)
        filtered_y = y_filter.filter(predicted_y, timestamp)
        filtered_predictions.append((filtered_x, filtered_y))

    raw_metrics = compute_metrics(samples, raw_predictions)
    filtered_metrics = compute_metrics(samples, filtered_predictions)

    report = {
        "raw": {
            "sample_count": raw_metrics.sample_count,
            "mean_error": raw_metrics.mean_error,
            "max_error": raw_metrics.max_error,
            "mean_jitter": raw_metrics.mean_jitter,
            "group_count": raw_metrics.group_count,
        },
        "filtered": {
            "sample_count": filtered_metrics.sample_count,
            "mean_error": filtered_metrics.mean_error,
            "max_error": filtered_metrics.max_error,
            "mean_jitter": filtered_metrics.mean_jitter,
            "group_count": filtered_metrics.group_count,
        },
        "filter": {
            "min_cutoff": args.min_cutoff,
            "beta": args.beta,
        },
    }

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
