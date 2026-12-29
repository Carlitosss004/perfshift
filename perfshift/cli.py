"""Command line interface.

Exit codes: 0 success, 1 regression found (only with --fail-on-regression),
2 bad usage or bad input.
"""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from .analysis import Options, analyze
from .data import DataError, load_history, write_history
from .evaluate import evaluate
from .report import html_report, json_report, text_report
from .synth import generate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="perfshift", description="Find the commit that changed benchmark performance."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("analyze", help="detect changes in a CSV history")
    run.add_argument("csv", help="file with commit,benchmark,value columns")
    run.add_argument("--alpha", type=float, default=0.01, help="significance level (default 0.01)")
    run.add_argument("--permutations", type=int, default=199)
    run.add_argument("--min-size", type=int, default=5, help="fewest commits per level")
    run.add_argument("--min-change", type=float, default=3.0, help="ignore shifts below this %%")
    run.add_argument("--higher-is-better", action="store_true", help="values are throughput")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--json", action="store_true", help="print JSON instead of text")
    run.add_argument("--html", metavar="PATH", help="also write an HTML report with charts")
    run.add_argument("--fail-on-regression", action="store_true", help="exit 1 on regressions")
    run.add_argument(
        "--recent", type=int, metavar="N", help="only fail on regressions in the last N commits"
    )

    gen = sub.add_parser("generate", help="print a synthetic history")
    gen.add_argument("--benchmarks", type=int, default=6)
    gen.add_argument("--commits", type=int, default=120)
    gen.add_argument("--seed", type=int, default=0)

    ev = sub.add_parser("evaluate", help="compare detectors on synthetic data")
    ev.add_argument("--trials", type=int, default=10)
    ev.add_argument("--tolerance", type=int, default=2, help="commits off that still count")
    ev.add_argument("--seed", type=int, default=0)

    for command in (gen, ev):
        command.add_argument("--noise", type=float, default=0.03, help="log-normal sigma")
        command.add_argument("--spike-rate", type=float, default=0.03)
    return parser


def _analyze(args: argparse.Namespace) -> int:
    if args.min_change < 0:
        raise ValueError("--min-change must not be negative")
    if args.recent is not None and args.recent < 1:
        raise ValueError("--recent must be at least 1")
    history = load_history(args.csv)
    options = Options(
        alpha=args.alpha,
        permutations=args.permutations,
        min_size=args.min_size,
        min_change=args.min_change / 100,
        higher_is_better=args.higher_is_better,
        seed=args.seed,
    )
    changes = analyze(history, options)

    short = [s.name for s in history.series if len(s.values) < 2 * args.min_size]
    if short:
        print(
            f"warning: too few commits to analyze (need {2 * args.min_size}): {', '.join(short)}",
            file=sys.stderr,
        )
    if args.html:
        try:
            with open(args.html, "w", encoding="utf-8") as handle:
                handle.write(html_report(history, changes))
        except OSError as exc:
            raise DataError(f"cannot write {args.html}: {exc.strerror}") from exc
    sys.stdout.write(json_report(changes) if args.json else text_report(history, changes))

    if args.fail_on_regression:
        first = 0 if args.recent is None else len(history.commits) - args.recent
        if any(c.is_regression and c.position >= first for c in changes):
            return 1
    return 0


def _generate(args: argparse.Namespace) -> int:
    scenario = generate(
        benchmarks=args.benchmarks,
        commits=args.commits,
        noise=args.noise,
        spike_rate=args.spike_rate,
        seed=args.seed,
    )
    write_history(sys.stdout, scenario.rows)
    for name, points in scenario.truth.items():
        commits = [scenario.rows[i * args.benchmarks][0] for i in points]
        print(f"truth {name}: {', '.join(commits) or 'no change'}", file=sys.stderr)
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    scores = evaluate(
        trials=args.trials,
        noise=args.noise,
        spike_rate=args.spike_rate,
        tolerance=args.tolerance,
        seed=args.seed,
    )
    print(f"{'detector':<26}{'precision':>10}{'recall':>8}{'F1':>7}{'false alarms':>15}")
    for name, s in scores.items():
        print(f"{name:<26}{s.precision:>10.2f}{s.recall:>8.2f}{s.f1:>7.2f}{s.false_positives:>15}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {"analyze": _analyze, "generate": _generate, "evaluate": _evaluate}
    try:
        return handlers[args.command](args)
    except ValueError as exc:  # includes DataError
        print(f"perfshift: error: {exc}", file=sys.stderr)
        return 2
