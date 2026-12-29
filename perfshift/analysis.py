"""Turn statistical change points into actionable findings."""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from statistics import median

from .data import History, Series
from .edivisive import Split, detect


@dataclass(frozen=True)
class Options:
    alpha: float = 0.01
    permutations: int = 199
    min_size: int = 5
    min_change: float = 0.03  # relative shift in the median worth reporting
    higher_is_better: bool = False
    ranks: bool = True
    seed: int = 0


@dataclass(frozen=True)
class Change:
    benchmark: str
    index: int  # index within the series where the new level starts
    commit: str
    previous_commit: str  # last commit measured at the old level
    position: int  # global position of ``commit``
    skipped: int  # unmeasured commits between previous_commit and commit
    before: float
    after: float
    p_value: float
    is_regression: bool

    @property
    def relative(self) -> float:
        return self.after / self.before - 1.0


def _levels(values: tuple[float, ...], splits: list[Split]) -> list[float]:
    bounds = [0, *(s.index for s in splits), len(values)]
    return [median(values[a:b]) for a, b in zip(bounds, bounds[1:])]


def prune_small(values: tuple[float, ...], splits: list[Split], min_change: float) -> list[Split]:
    """Drop changes too small to matter, weakest first.

    Removing a split merges two segments and so moves their median, which is
    why levels are recomputed after every removal.
    """
    kept = list(splits)
    while kept:
        levels = _levels(values, kept)
        shifts = [abs(b / a - 1.0) for a, b in zip(levels, levels[1:])]
        weakest = min(range(len(kept)), key=shifts.__getitem__)
        if shifts[weakest] >= min_change:
            break
        del kept[weakest]
    return kept


def analyze_series(series: Series, options: Options = Options()) -> list[Change]:
    splits = detect(
        series.values,
        alpha=options.alpha,
        permutations=options.permutations,
        min_size=options.min_size,
        ranks=options.ranks,
        # Independent but reproducible permutations per benchmark.
        seed=zlib.crc32(series.name.encode()) ^ options.seed,
    )
    splits = prune_small(series.values, splits, options.min_change)
    levels = _levels(series.values, splits)

    changes = []
    for split, before, after in zip(splits, levels, levels[1:]):
        i = split.index
        worse = after < before if options.higher_is_better else after > before
        changes.append(
            Change(
                benchmark=series.name,
                index=i,
                commit=series.commits[i],
                previous_commit=series.commits[i - 1],
                position=series.positions[i],
                skipped=series.positions[i] - series.positions[i - 1] - 1,
                before=before,
                after=after,
                p_value=split.p_value,
                is_regression=worse,
            )
        )
    return changes


def analyze(history: History, options: Options = Options()) -> list[Change]:
    """All changes across benchmarks, in commit order then by benchmark name."""
    changes = [c for s in history.series for c in analyze_series(s, options)]
    return sorted(changes, key=lambda c: (c.position, c.benchmark))
