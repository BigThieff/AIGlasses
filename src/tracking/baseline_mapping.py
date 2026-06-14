from dataclasses import dataclass
import json
from typing import Iterable, List, Sequence, Tuple

import numpy as np


@dataclass
class LinearGazeMapper:
    weights: np.ndarray

    def predict(self, features: Sequence[float]) -> Tuple[float, float]:
        vector = np.asarray([1.0, *features], dtype=float)
        output = vector @ self.weights
        return float(output[0]), float(output[1])


def load_linear_mapper(path: str) -> LinearGazeMapper:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    weights = np.asarray(payload["weights"], dtype=float)
    return LinearGazeMapper(weights=weights)


def build_feature_vector(sample: dict) -> List[float]:
    features: List[float] = []
    for key in (
        "iris_left_x",
        "iris_left_y",
        "iris_right_x",
        "iris_right_y",
        "face_bbox_x",
        "face_bbox_y",
        "face_bbox_width",
        "face_bbox_height",
        "head_pose_x",
        "head_pose_y",
        "head_pose_z",
    ):
        value = sample.get(key)
        features.append(0.0 if value is None else float(value))
    return features


def fit_linear_mapper(samples: Iterable[dict]) -> LinearGazeMapper:
    feature_rows: List[List[float]] = []
    targets: List[List[float]] = []

    for sample in samples:
        feature_rows.append([1.0, *build_feature_vector(sample)])
        targets.append([float(sample["target_x"]), float(sample["target_y"])])

    if not feature_rows:
        raise ValueError("No calibration samples provided")

    x_matrix = np.asarray(feature_rows, dtype=float)
    y_matrix = np.asarray(targets, dtype=float)
    weights, *_ = np.linalg.lstsq(x_matrix, y_matrix, rcond=None)
    return LinearGazeMapper(weights=weights)
