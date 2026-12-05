import math

from provlaunder.stats import (bootstrap_ci, holm, mcnemar_exact, paired_test,
                               recovery_fraction, wilson)


def test_wilson_known_value():
    lo, hi = wilson(15, 100)
    assert math.isclose(lo, 0.0931, abs_tol=5e-4)
    assert math.isclose(hi, 0.2328, abs_tol=5e-4)


def test_wilson_edges():
    assert wilson(0, 10)[0] == 0.0
    assert math.isclose(wilson(10, 10)[1], 1.0)


def test_mcnemar_matches_hand_computation():
    # 15 vs 5 discordant pairs: 2 * P(X <= 5 | Bin(20, .5)) = 0.04139
    assert math.isclose(mcnemar_exact(15, 5), 0.041389, abs_tol=1e-5)
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(7, 7) == 1.0


def test_paired_test_counts():
    x = [1, 1, 0, 0, 1]
    y = [0, 1, 0, 1, 0]
    t = paired_test(x, y)
    assert (t["b"], t["c"]) == (2, 1)
    assert math.isclose(t["diff"], 0.2)


def test_recovery_fraction():
    rows = [(1, 0, 0)] * 10 + [(1, 0, 1)] * 10      # attack 20, reference 0, repair 10
    assert math.isclose(recovery_fraction(rows), 0.5)
    assert math.isnan(recovery_fraction([(1, 1, 0)]))


def test_bootstrap_is_deterministic():
    data = [0, 1] * 20
    stat = lambda d: sum(d) / len(d)  # noqa: E731
    assert bootstrap_ci(stat, data, n_boot=500) == bootstrap_ci(stat, data, n_boot=500)


def test_holm_monotone():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert math.isclose(adj["a"], 0.03)
    assert math.isclose(adj["c"], 0.06)
    assert math.isclose(adj["b"], 0.06)
