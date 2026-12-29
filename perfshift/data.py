"""Loading and validating benchmark histories."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Iterable, TextIO

REQUIRED_COLUMNS = ("commit", "benchmark", "value")


class DataError(ValueError):
    """Raised when an input history cannot be used."""


@dataclass(frozen=True)
class Series:
    """One benchmark's history, ordered oldest first.

    ``positions[i]`` is the index of ``commits[i]`` in the global commit order,
    which lets callers see when a benchmark skipped some commits.
    """

    name: str
    commits: tuple[str, ...]
    values: tuple[float, ...]
    positions: tuple[int, ...]


@dataclass(frozen=True)
class History:
    commits: tuple[str, ...]
    series: tuple[Series, ...]


def parse_history(stream: TextIO) -> History:
    """Parse CSV with ``commit,benchmark,value`` columns.

    Commit order is the order of first appearance. Repeated runs of the same
    benchmark on the same commit are collapsed to their median.
    """
    reader = csv.DictReader(stream)
    if reader.fieldnames is None:
        raise DataError("input is empty")
    missing = [c for c in REQUIRED_COLUMNS if c not in reader.fieldnames]
    if missing:
        raise DataError(f"missing column(s): {', '.join(missing)}")

    order: dict[str, int] = {}
    runs: dict[str, dict[str, list[float]]] = {}
    for row in reader:
        line = reader.line_num
        commit = (row["commit"] or "").strip()
        name = (row["benchmark"] or "").strip()
        if not commit or not name:
            raise DataError(f"line {line}: commit and benchmark must be non-empty")
        try:
            value = float(row["value"])
        except (TypeError, ValueError):
            raise DataError(f"line {line}: value {row['value']!r} is not a number") from None
        if not math.isfinite(value) or value <= 0:
            raise DataError(f"line {line}: value must be a positive finite number")
        order.setdefault(commit, len(order))
        runs.setdefault(name, {}).setdefault(commit, []).append(value)

    if not runs:
        raise DataError("input has a header but no rows")
    return build_history(order, runs)


def build_history(order: dict[str, int], runs: dict[str, dict[str, list[float]]]) -> History:
    series = []
    for name in sorted(runs):
        commits = sorted(runs[name], key=order.__getitem__)
        series.append(
            Series(
                name=name,
                commits=tuple(commits),
                values=tuple(median(runs[name][c]) for c in commits),
                positions=tuple(order[c] for c in commits),
            )
        )
    return History(commits=tuple(order), series=tuple(series))


def load_history(path: str | Path) -> History:
    try:
        with open(path, newline="", encoding="utf-8-sig") as handle:
            return parse_history(handle)
    except OSError as exc:
        raise DataError(f"cannot read {path}: {exc.strerror}") from exc
    except UnicodeDecodeError as exc:
        raise DataError(f"{path} is not valid UTF-8") from exc
    except csv.Error as exc:
        raise DataError(f"{path}: malformed CSV: {exc}") from exc


def write_history(stream: TextIO, rows: Iterable[tuple[str, str, float]]) -> None:
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(REQUIRED_COLUMNS)
    for commit, name, value in rows:
        writer.writerow((commit, name, f"{value:.4f}"))
