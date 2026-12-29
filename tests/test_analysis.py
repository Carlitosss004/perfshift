import io

import pytest

from perfshift.analysis import Options, analyze, prune_small
from perfshift.data import DataError, load_history, parse_history
from perfshift.edivisive import Split


def history(rows, header="commit,benchmark,value"):
    return parse_history(io.StringIO("\n".join([header, *rows]) + "\n"))


def step_rows(before, after, n=20, name="b"):
    values = [before + (i % 3) * 0.1 for i in range(n)] + [after + (i % 3) * 0.1 for i in range(n)]
    return [f"c{i:02d},{name},{v}" for i, v in enumerate(values)]


def test_repeated_runs_collapse_to_median_and_keep_commit_order():
    h = history(["z,b,1", "z,b,9", "z,b,2", "a,b,5"])
    assert h.commits == ("z", "a")
    assert h.series[0].values == (2.0, 5.0)


@pytest.mark.parametrize(
    "rows, message",
    [
        (["a,b,fast"], "line 2: value 'fast'"),
        (["a,b,-1"], "positive"),
        (["a,b,inf"], "positive"),
        (["a,b"], "not a number"),
        ([",b,1"], "non-empty"),
        ([], "no rows"),
    ],
)
def test_bad_rows(rows, message):
    with pytest.raises(DataError, match=message):
        history(rows)


def test_bad_header_empty_and_missing_file(tmp_path):
    with pytest.raises(DataError, match="missing column"):
        history(["a,1"], header="commit,value")
    with pytest.raises(DataError, match="empty"):
        parse_history(io.StringIO(""))
    with pytest.raises(DataError, match="cannot read"):
        load_history(tmp_path / "nope.csv")


def test_regression_is_attributed_to_first_slow_commit():
    (change,) = analyze(history(step_rows(10, 13)))
    assert (change.commit, change.previous_commit, change.skipped) == ("c20", "c19", 0)
    assert change.is_regression
    assert change.relative == pytest.approx(0.297, abs=0.01)


def test_higher_is_better_flips_direction():
    (change,) = analyze(history(step_rows(10, 13)), Options(higher_is_better=True))
    assert not change.is_regression


def test_small_but_significant_shift_is_filtered():
    h = history(step_rows(100, 101))
    assert analyze(h, Options(min_change=0.03)) == []
    assert len(analyze(h, Options(min_change=0.0))) == 1


def test_gap_in_measurements_reports_suspect_range():
    # Benchmark "a" is measured everywhere; "b" skips two commits before its step.
    rows = [f"c{i:02d},a,1" for i in range(40)]
    rows += [r for r in step_rows(10, 13) if r.split(",")[0] not in ("c20", "c21")]
    (change,) = analyze(history(rows))
    assert (change.previous_commit, change.commit, change.skipped) == ("c19", "c22", 2)


def test_prune_recomputes_levels_after_each_removal():
    values = (100.0,) * 5 + (102.0,) * 5 + (103.9,) * 5
    splits = [Split(5, 0.01, 1.0), Split(10, 0.01, 1.0)]
    # Each step is 2%, but merging two segments leaves a 2.95% step: still below 3%.
    assert prune_small(values, splits, 0.03) == []
    assert len(prune_small(values, splits, 0.025)) == 1
