"""E-divisive change point detection (Matteson & James, 2014).

The method is non-parametric: it compares distributions through the energy
distance and decides significance with a permutation test, so it makes no
normality assumption about benchmark noise.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class Split:
    """A significant change: the new regime starts at ``index``."""

    index: int
    p_value: float
    statistic: float


def rank_transform(values: np.ndarray) -> np.ndarray:
    """Replace values by their average ranks, so one huge spike cannot dominate."""
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    return (ends - (counts - 1) / 2.0)[inverse]


def best_split(dist: np.ndarray, min_size: int) -> tuple[int, float]:
    """Find the split of a segment that maximises the energy statistic.

    ``dist`` is the pairwise distance matrix of the segment. For every split
    ``tau`` and right end ``kappa`` the statistic compares ``x[:tau]`` with
    ``x[tau:kappa]``; varying ``kappa`` stops a later change from masking an
    earlier one. A 2D prefix sum makes each (tau, kappa) pair O(1).

    Returns ``(tau, statistic)``, or ``(0, -inf)`` if the segment is too short.
    """
    n = len(dist)
    if n < 2 * min_size:
        return 0, -np.inf

    prefix = np.zeros((n + 1, n + 1))
    prefix[1:, 1:] = dist.cumsum(axis=0).cumsum(axis=1)
    diag = prefix.diagonal()  # diag[k] = sum of dist[:k, :k]

    tau = np.arange(min_size, n - min_size + 1)[:, None]
    kappa = np.arange(2 * min_size, n + 1)[None, :]
    left = tau.astype(float)
    right = (kappa - tau).astype(float)

    within_left = diag[tau]  # ordered pairs, so each pair is counted twice
    cross = prefix[tau, kappa] - within_left
    within_right = diag[kappa] - within_left - 2.0 * cross

    with np.errstate(divide="ignore", invalid="ignore"):
        energy = (
            2.0 * cross / (left * right)
            - within_left / (left * (left - 1.0))
            - within_right / (right * (right - 1.0))
        )
        q = left * right / (left + right) * energy
    q = np.where(right >= min_size, q, -np.inf)

    row, col = np.unravel_index(np.argmax(q), q.shape)
    return int(tau[row, 0]), float(q[row, col])


def _permutation_p_value(
    dist: np.ndarray,
    observed: float,
    min_size: int,
    permutations: int,
    alpha: float,
    rng: np.random.Generator,
) -> float:
    """P-value of ``observed`` under exchangeability, stopping once hopeless."""
    # Smallest number of exceedances that already makes p > alpha.
    give_up = int(alpha * (permutations + 1) + 1e-9)
    exceed = 0
    for done in range(1, permutations + 1):
        order = rng.permutation(len(dist))
        _, stat = best_split(dist[np.ix_(order, order)], min_size)
        if stat >= observed:
            exceed += 1
            if exceed >= give_up:
                return (exceed + 1) / (done + 1)
    return (exceed + 1) / (permutations + 1)


def detect(
    values: Sequence[float],
    *,
    alpha: float = 0.01,
    permutations: int = 199,
    min_size: int = 5,
    ranks: bool = True,
    seed: int = 0,
) -> list[Split]:
    """Return all significant change points of ``values``, sorted by index.

    Segments are split hierarchically: find the best split, test it, and if it
    is significant recurse into both halves.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    if min_size < 2:
        raise ValueError("min_size must be at least 2")
    if permutations + 1 < 1 / alpha:
        raise ValueError(f"alpha={alpha} needs at least {int(np.ceil(1 / alpha)) - 1} permutations")

    data = np.asarray(values, dtype=float)
    if data.ndim != 1 or not np.isfinite(data).all():
        raise ValueError("values must be a flat sequence of finite numbers")
    if ranks and data.size:
        data = rank_transform(data)
    dist = np.abs(data[:, None] - data[None, :])

    rng = np.random.default_rng(seed)
    found: list[Split] = []
    pending = [(0, len(data))]
    while pending:
        start, end = pending.pop()
        segment = dist[start:end, start:end]
        tau, stat = best_split(segment, min_size)
        if stat <= 0:
            continue
        p = _permutation_p_value(segment, stat, min_size, permutations, alpha, rng)
        if p <= alpha:
            found.append(Split(start + tau, p, stat))
            pending += [(start, start + tau), (start + tau, end)]
    return sorted(found, key=lambda s: s.index)
