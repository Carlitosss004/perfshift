"""Score detectors against synthetic ground truth."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Sequence

from .analysis import Options, analyze_series
from .data import Series, build_history
from .synth import generate


@dataclass(frozen=True)
class Score:
    true_positives: int
    false_positives: int
    false_negatives: int

    @property
    def precision(self) -> float:
        found = self.true_positives + self.false_positives
        return self.true_positives / found if found else 1.0

    @property
    def recall(self) -> float:
        real = self.true_positives + self.false_negatives
        return self.true_positives / real if real else 1.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def __add__(self, other: "Score") -> "Score":
        return Score(
            self.true_positives + other.true_positives,
            self.false_positives + other.false_positives,
            self.false_negatives + other.false_negatives,
        )


def match(found: Sequence[int], truth: Sequence[int], tolerance: int) -> Score:
    """Greedy one-to-one matching of detections to true change points."""
    unused = list(truth)
    hits = 0
    for index in sorted(found):
        near = [t for t in unused if abs(t - index) <= tolerance]
        if near:
            unused.remove(min(near, key=lambda t: abs(t - index)))
            hits += 1
    return Score(hits, len(found) - hits, len(unused))


def threshold_detector(values: Sequence[float], threshold: float = 0.10) -> list[int]:
    """The common CI rule: alert when a run differs from the previous one."""
    return [
        i for i in range(1, len(values)) if abs(values[i] / values[i - 1] - 1) >= threshold
    ]


def evaluate(
    *,
    trials: int = 10,
    noise: float = 0.03,
    spike_rate: float = 0.03,
    tolerance: int = 2,
    options: Options = Options(),
    seed: int = 0,
) -> dict[str, Score]:
    if trials < 1:
        raise ValueError("trials must be at least 1")
    if tolerance < 0:
        raise ValueError("tolerance must not be negative")

    def energy(opts: Options) -> Callable[[Series], list[int]]:
        return lambda s: [c.index for c in analyze_series(s, opts)]

    detectors: dict[str, Callable[[Series], list[int]]] = {
        "threshold 10%": lambda s: threshold_detector(s.values),
        "e-divisive (raw values)": energy(replace(options, ranks=False)),
        "e-divisive (ranks)": energy(replace(options, ranks=True)),
    }
    totals = {name: Score(0, 0, 0) for name in detectors}

    for trial in range(trials):
        scenario = generate(noise=noise, spike_rate=spike_rate, seed=seed + trial)
        order: dict[str, int] = {}
        runs: dict[str, dict[str, list[float]]] = {}
        for commit, name, value in scenario.rows:
            order.setdefault(commit, len(order))
            runs.setdefault(name, {}).setdefault(commit, []).append(value)
        for series in build_history(order, runs).series:
            for name, detector in detectors.items():
                totals[name] += match(detector(series), scenario.truth[series.name], tolerance)
    return totals
