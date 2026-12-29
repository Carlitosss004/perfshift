import json

import pytest

from perfshift.cli import main
from perfshift.evaluate import Score, evaluate, match, threshold_detector
from perfshift.report import sparkline
from perfshift.synth import generate


def test_match_is_one_to_one():
    assert match([10, 11, 50], [10, 30], tolerance=2) == Score(1, 2, 1)
    assert match([], [], tolerance=0).f1 == 1.0


def test_threshold_detector_flags_spike_twice():
    assert threshold_detector([10, 10, 20, 10]) == [2, 3]


def test_generator_is_deterministic_and_shaped():
    a, b = generate(seed=3), generate(seed=3)
    assert a == b
    assert len(a.rows) == 6 * 120
    assert [len(p) for p in a.truth.values()] == [0, 1, 2, 0, 1, 2]


@pytest.mark.parametrize("kwargs", [{"commits": 10}, {"benchmarks": 0}, {"spike_rate": 1.0}])
def test_generator_rejects_bad_parameters(kwargs):
    with pytest.raises(ValueError):
        generate(**kwargs)


def test_energy_detector_beats_threshold():
    scores = evaluate(trials=2)
    best = scores["e-divisive (ranks)"]
    assert best.f1 > 0.85
    assert best.f1 > scores["threshold 10%"].f1 + 0.3


def test_sparkline():
    assert sparkline((1.0, 2.0, 3.0)) == "▁▅█"
    assert sparkline((4.0,) * 100, width=10) == "▁" * 10


@pytest.fixture
def csv_file(tmp_path):
    path = tmp_path / "h.csv"
    rows = [f"c{i},<x>,{10 if i < 20 else 15}" for i in range(40)]
    path.write_text("commit,benchmark,value\n" + "\n".join(rows) + "\n")
    return str(path)


def test_cli_json_and_html(csv_file, tmp_path, capsys):
    page = tmp_path / "r.html"
    assert main(["analyze", csv_file, "--json", "--html", str(page)]) == 0
    (change,) = json.loads(capsys.readouterr().out)["changes"]
    assert change["commit"] == "c20" and change["regression"]
    text = page.read_text()
    assert "&lt;x&gt;" in text and "<x>" not in text


@pytest.mark.parametrize(
    "extra, code",
    [([], 1), (["--recent", "20"], 1), (["--recent", "19"], 0), (["--higher-is-better"], 0)],
)
def test_cli_fail_on_regression(csv_file, extra, code):
    assert main(["analyze", csv_file, "--fail-on-regression", *extra]) == code


@pytest.mark.parametrize(
    "extra",
    [["--alpha", "2"], ["--recent", "0"], ["--min-change", "-1"], ["--html", "/no/such/dir/x"]],
)
def test_cli_errors_exit_2(csv_file, extra, capsys):
    assert main(["analyze", csv_file, *extra]) == 2
    assert "perfshift: error:" in capsys.readouterr().err


def test_cli_warns_about_short_series(tmp_path, capsys):
    path = tmp_path / "s.csv"
    path.write_text("commit,benchmark,value\na,b,1\n")
    assert main(["analyze", str(path)]) == 0
    assert "too few commits" in capsys.readouterr().err


def test_cli_generate_then_analyze(tmp_path, capsys):
    assert main(["generate", "--benchmarks", "2"]) == 0
    out = capsys.readouterr()
    path = tmp_path / "g.csv"
    path.write_text(out.out)
    assert "truth bench_00: no change" in out.err
    assert main(["analyze", str(path)]) == 0
