from dataclasses import dataclass
from math import hypot
from statistics import mean
from typing import Iterable, List, Sequence, Tuple


@dataclass
class EvaluationMetrics:
    sample_count: int
    mean_error: float
    max_error: float
    mean_jitter: float
    group_count: int


def sample_key(sample: dict) -> Tuple[float, float]:
    return float(sample["target_x"]), float(sample["target_y"])


def compute_metrics(samples: Sequence[dict], predicted_points: Sequence[Tuple[float, float]]) -> EvaluationMetrics:
    if not samples:
        raise ValueError("No samples provided")

    if len(samples) != len(predicted_points):
        raise ValueError("Sample count and prediction count do not match")

    errors: List[float] = []
    target_groups: List[Tuple[float, float]] = []

    for sample, predicted_point in zip(samples, predicted_points):
        target_x = float(sample["target_x"])
        target_y = float(sample["target_y"])
        errors.append(hypot(predicted_point[0] - target_x, predicted_point[1] - target_y))
        target_groups.append(sample_key(sample))

    group_jitters: List[float] = []
    current_group = None
    previous_point = None
    current_deltas: List[float] = []

    for point, group in zip(predicted_points, target_groups):
        if current_group is None:
            current_group = group
        if group != current_group:
            if current_deltas:
                group_jitters.append(mean(current_deltas))
            current_group = group
            previous_point = None
            current_deltas = []

        if previous_point is not None:
            current_deltas.append(hypot(point[0] - previous_point[0], point[1] - previous_point[1]))
        previous_point = point

    if current_deltas:
        group_jitters.append(mean(current_deltas))

    return EvaluationMetrics(
        sample_count=len(samples),
        mean_error=mean(errors),
        max_error=max(errors),
        mean_jitter=mean(group_jitters) if group_jitters else 0.0,
        group_count=len(group_jitters),
    )