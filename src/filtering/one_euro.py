from dataclasses import dataclass
from math import exp, pi
from typing import Optional


def alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


def smoothing_factor(dt: float, cutoff: float) -> float:
    return 1.0 / (1.0 + (1.0 / (2.0 * pi * cutoff)) / dt)


def exponential_smoothing(current: float, previous: float, factor: float) -> float:
    return factor * current + (1.0 - factor) * previous


@dataclass
class OneEuroFilter:
    min_cutoff: float = 1.0
    beta: float = 0.007
    d_cutoff: float = 1.0
    _previous_value: Optional[float] = None
    _previous_derivative: float = 0.0
    _previous_time: Optional[float] = None

    def reset(self) -> None:
        self._previous_value = None
        self._previous_derivative = 0.0
        self._previous_time = None

    def filter(self, value: float, timestamp: float) -> float:
        if self._previous_time is None:
            self._previous_time = timestamp
            self._previous_value = value
            self._previous_derivative = 0.0
            return value

        dt = max(timestamp - self._previous_time, 1e-6)
        derivative = (value - self._previous_value) / dt
        derivative_factor = alpha(self.d_cutoff, dt)
        filtered_derivative = exponential_smoothing(derivative, self._previous_derivative, derivative_factor)

        cutoff = self.min_cutoff + self.beta * abs(filtered_derivative)
        value_factor = alpha(cutoff, dt)
        filtered_value = exponential_smoothing(value, self._previous_value, value_factor)

        self._previous_time = timestamp
        self._previous_value = filtered_value
        self._previous_derivative = filtered_derivative
        return filtered_value