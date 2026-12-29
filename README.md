# perfshift

**Which commit made it slower?** perfshift reads a CI benchmark history and
reports the commits where performance really changed, ignoring ordinary jitter
and the occasional slow runner.

The common CI rule, "alert if a run is 10% slower than the previous one", looks
at two noisy numbers at a time. perfshift looks at the whole history, using
E-divisive change point detection ([Matteson & James, 2014](https://arxiv.org/abs/1306.4933)),
which assumes nothing about the shape of the noise.

## Install

Python 3.10+; the only runtime dependency is NumPy.

```bash
pip install .
```

## Usage

The input is a CSV with `commit,benchmark,value` columns, oldest commits first.
Repeated runs of one benchmark on one commit are reduced to their median.

```console
$ cd examples
$ perfshift analyze history.csv
4 benchmark(s), 100 commit(s)

bench_00  ▁▂▁▁▂▁▂█▁▁▂▁▂▁▂▂▂▂▁▂▂▂▂▂▁█▁▁▂▁▂▂▁▂▂▂▂▂▂▂▁▁▁▂▂▁▁▂▁▂▂▁▁▂▁▂▁▁▂▆
bench_01  ▃▃▃▃▃▃▃▃▃▃▃▃▃▃▃▃▃▃▃▃▃▄▃▃▃▃▃▃▃▃▃▃▃▃▃▁▂▁▁▁█▁▁▁▂▁▁▂▁▇▁▁▁▁▁▁▁▁▁▁
bench_02  ▂▂▂▂▂▂▂▂▂▂▂▂▂▇▂▂▂▂▃▃█▃▃▄▃▃▃▃▃▃▃▃▃▃▃▃▃▃▃▃▃▃▃▇▃▁▁▁▁▁▁▄▁▂▁▁▁▁▁▁
bench_03  ▁▂▁▂▂▂▂▁▂▁▂▁▂▂▁▂▁▂▂▂▁▂▂▂▁▂▂▁▁▂▁▂▂▁▇▂▂▁▂▂█▂▁▂▁▂▂▂▂▂▂▁▂▁▂▂▂▁▂▂

commit fbd802b
  REGRESSION  bench_02: 308.5 -> 370.7 (+20.2%, p=0.005)
commit 7bced26
  improvement bench_01: 289.3 -> 238.8 (-17.5%, p=0.005)
commit 2240cb7
  improvement bench_02: 370.7 -> 274.1 (-26.0%, p=0.005)
```

The tall isolated bars are slow-runner spikes, and none is reported. The three
findings are exactly the changes planted by the generator.

Other options:

```bash
perfshift analyze history.csv --json                    # machine readable
perfshift analyze history.csv --html report.html        # standalone page with SVG charts
perfshift analyze history.csv --higher-is-better        # throughput, not latency
perfshift analyze history.csv --fail-on-regression --recent 10   # CI gate
```

Exit codes: `0` ok, `1` regression found (only with `--fail-on-regression`),
`2` bad input or usage. `--recent N` keeps old, already-known regressions from
failing every build. A change can only be confirmed after `--min-size` commits
(default 5) exist at the new level, so the gate reacts with that delay; make
`--recent` comfortably larger.

The bundled example was made with:

```bash
perfshift generate --benchmarks 4 --commits 100 --seed 11 > examples/history.csv
```

## How well does it work?

`perfshift evaluate` scores detectors on synthetic histories with known change
points (a detection within 2 commits counts).

```console
$ perfshift evaluate --trials 20
detector                   precision  recall     F1   false alarms
threshold 10%                   0.10    0.95   0.18           1050
e-divisive (raw values)         0.98    0.99   0.98              3
e-divisive (ranks)              0.98    0.98   0.98              2
```

F1 under other noise settings (`--noise`, `--spike-rate`, 20 trials each):

| noise sigma | spike rate | threshold 10% | E-divisive, raw | E-divisive, ranks |
|---:|---:|---:|---:|---:|
| 0.01 | 0.00 | 0.98 | 1.00 | 0.98 |
| 0.03 | 0.03 | 0.18 | 0.98 | 0.98 |
| 0.03 | 0.15 | 0.06 | 0.73 | 0.77 |
| 0.08 | 0.03 | 0.04 | 0.90 | 0.91 |

Reading this honestly:

- On very clean data the simple threshold is fine.
- The rank transform is not a free win. It mainly helps recall with frequent
  spikes (0.76 vs 0.67, at the cost of more false alarms: 25 vs 18).
- The baseline compares adjacent runs, the weakest form of threshold alerting; a
  rolling-median threshold would do better. It is not implemented here.
- The data comes from a simple model (independent noise, clean steps). Real
  histories with drift or correlated noise will score worse.

## Design

```
perfshift/
  data.py        CSV parsing, validation, per-commit aggregation
  edivisive.py   energy statistic, permutation test, hierarchical splitting
  analysis.py    practical-significance filter, commit attribution
  synth.py       synthetic histories with ground truth
  evaluate.py    precision/recall against that truth, baseline detector
  report.py      text, JSON and HTML output
  cli.py         argument handling and exit codes
```

- **Fast split search.** The statistic compares `x[:tau]` with `x[tau:kappa]`
  for all pairs, so that a later change cannot mask an earlier one. A 2D prefix
  sum over the distance matrix makes each pair O(1), giving O(n²) per search
  rather than O(n⁴). Tests check it against a brute-force version.
- **Permutation test with early exit.** Once enough shuffles beat the observed
  statistic that `p <= alpha` is impossible, the test stops.
- **Statistical and practical significance are separate.** A 0.5% shift can be
  highly significant and still irrelevant, so `--min-change` (default 3%)
  removes small changes, weakest first, recomputing levels after each removal.
- **Honest attribution.** If a benchmark was not run on some commits, the report
  says how many are unmeasured instead of blaming one commit with false confidence.
- **Reproducible.** Permutations are seeded from the benchmark name and `--seed`.

## Limitations

- A regression reverted within fewer than `--min-size` commits looks like a spike.
- Gradual drift is reported as one or more steps, or missed.
- `--alpha` applies to each test, with no correction across many benchmarks.
- The distance matrix uses O(n²) memory: fine for hundreds or a few thousand
  commits per benchmark, so trim longer histories.

## Tests

```bash
pip install -e ".[test]"
pytest
```

## License

MIT


---
<sub>Part of my daily project series, built autonomously with Ponos and Claude Code.</sub>
