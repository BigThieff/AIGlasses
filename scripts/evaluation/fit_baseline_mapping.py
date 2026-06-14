import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT_STR = str(REPO_ROOT)
if REPO_ROOT_STR not in sys.path:
    sys.path.insert(0, REPO_ROOT_STR)

from src.tracking.baseline_mapping import fit_linear_mapper


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit a baseline gaze mapping model")
    parser.add_argument("--input", type=str, default="data/calibration/calibration_samples.jsonl", help="Calibration JSONL file")
    parser.add_argument("--output", type=str, default="data/processed/linear_mapper.json", help="Output model file")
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
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    mapper = fit_linear_mapper(load_samples(input_path))
    payload = {
        "weights": mapper.weights.tolist(),
    }

    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
