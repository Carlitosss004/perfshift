"""Synthetic benchmark histories with known change points."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Scenario:
    rows: list[tuple[str, str, float]]
    truth: dict[str, list[int]]  # benchmark -> indices where a new level starts


def generate(
    *,
    benchmarks: int = 6,
    commits: int = 120,
    noise: float = 0.03,
    spike_rate: float = 0.03,
    seed: int = 0,
) -> Scenario:
    """Create step-shaped timings with log-normal jitter and slow-runner spikes.

    Each benchmark gets zero, one or two steps of 10-35%, at least 20 commits
    apart and away from the ends.
    """
    if benchmarks < 1:
        raise ValueError("benchmarks must be at least 1")
    if commits < 60:
        raise ValueError("commits must be at least 60")
    if noise < 0 or not 0 <= spike_rate < 1:
        raise ValueError("noise must be >= 0 and spike_rate in [0, 1)")

    rng = np.random.default_rng(seed)
    hashes = [f"{h:07x}" for h in rng.choice(16**7, size=commits, replace=False)]
    values = np.empty((benchmarks, commits))
    truth: dict[str, list[int]] = {}

    for b in range(benchmarks):
        name = f"bench_{b:02d}"
        n_steps = b % 3
        points: list[int] = []
        while len(points) < n_steps:
            candidate = int(rng.integers(20, commits - 19))
            if all(abs(candidate - p) >= 20 for p in points):
                points.append(candidate)
        points.sort()

        level = np.full(commits, rng.uniform(5, 500))
        for point in points:
            step = rng.uniform(0.10, 0.35)
            level[point:] *= 1 + step if rng.random() < 0.65 else 1 / (1 + step)

        jitter = rng.lognormal(0.0, noise, commits)
        spikes = np.where(rng.random(commits) < spike_rate, rng.uniform(1.3, 2.0, commits), 1.0)
        values[b] = level * jitter * spikes
        truth[name] = points

    rows = [
        (hashes[i], f"bench_{b:02d}", float(values[b, i]))
        for i in range(commits)
        for b in range(benchmarks)
    ]
    return Scenario(rows, truth)
