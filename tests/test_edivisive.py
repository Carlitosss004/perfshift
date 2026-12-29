import numpy as np
import pytest

from perfshift.edivisive import best_split, detect, rank_transform


def brute_force_split(x, min_size):
    """Direct evaluation of the definition, to check the prefix-sum version."""

    def mean_within(a):
        n = len(a)
        return sum(abs(a[i] - a[j]) for i in range(n) for j in range(i + 1, n)) / (n * (n - 1) / 2)

    best = (0, -np.inf)
    for tau in range(min_size, len(x) - min_size + 1):
        for kappa in range(tau + min_size, len(x) + 1):
            a, b = x[:tau], x[tau:kappa]
            cross = sum(abs(i - j) for i in a for j in b) / (len(a) * len(b))
            q = len(a) * len(b) / (len(a) + len(b)) * (2 * cross - mean_within(a) - mean_within(b))
            if q > best[1]:
                best = (tau, q)
    return best


@pytest.mark.parametrize("seed", range(5))
def test_best_split_matches_brute_force(seed):
    x = np.random.default_rng(seed).normal(size=17)
    tau, stat = best_split(np.abs(x[:, None] - x[None, :]), 3)
    expected_tau, expected_stat = brute_force_split(x, 3)
    assert tau == expected_tau
    assert stat == pytest.approx(expected_stat)


def test_best_split_short_segment():
    assert best_split(np.zeros((5, 5)), 3) == (0, -np.inf)


def test_rank_transform_averages_ties():
    assert rank_transform(np.array([10.0, 30.0, 10.0, 20.0])).tolist() == [1.5, 4.0, 1.5, 3.0]


def noisy_steps(levels, length=40, seed=1):
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.normal(level, 1.0, length) for level in levels])


def test_single_step_found_exactly():
    assert [s.index for s in detect(noisy_steps([100, 120]))] == [40]


def test_two_steps_that_cancel_out():
    assert [s.index for s in detect(noisy_steps([100, 120, 100]))] == [40, 80]


def test_pure_noise_and_constant_series_have_no_changes():
    assert detect(noisy_steps([100], length=100)) == []
    assert detect([5.0] * 50) == []
    assert detect([]) == []


def test_isolated_spike_is_not_a_change():
    values = noisy_steps([100], length=60)
    values[30] = 1000
    assert detect(values) == []


def test_reproducible():
    values = noisy_steps([100, 103])
    assert detect(values, seed=7) == detect(values, seed=7)


@pytest.mark.parametrize(
    "kwargs", [{"alpha": 0}, {"alpha": 1}, {"min_size": 1}, {"alpha": 0.001, "permutations": 99}]
)
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        detect([1.0] * 20, **kwargs)


def test_non_finite_values_rejected():
    with pytest.raises(ValueError):
        detect([1.0, float("nan")] * 10)
