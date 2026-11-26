"""Unit tests for bootstrap median CI and interleaved A/B testing (Giai đoạn 1.1)."""

from src.analyzer.ab_testing import ABComparisonEngine


def test_bootstrap_ci_detects_clear_speedup() -> None:
    """When B is clearly faster than A, CI95 does not contain 0 and is_faster=True."""
    baseline = [20.0, 21.0, 19.5, 20.5, 22.0, 20.2, 19.8, 21.1]
    optimized = [10.0, 10.5, 9.8, 10.2, 11.0, 10.1, 9.9, 10.4]
    res = ABComparisonEngine.compute_bootstrap_median_ci(baseline, optimized, n_bootstrap=500)
    assert res["median_diff_ms"] > 9.0
    assert res["ci_low_ms"] > 0.0
    assert res["ci_contains_zero"] is False
    assert res["statistically_faster"] is True


def test_bootstrap_ci_contains_zero_for_overlapping_runs() -> None:
    """Identical or noisy overlapping distributions must contain 0 in CI95."""
    run_a = [10.0, 12.0, 9.5, 11.5, 10.5, 11.0]
    run_b = [10.2, 11.8, 9.7, 11.3, 10.6, 10.9]
    res = ABComparisonEngine.compute_bootstrap_median_ci(run_a, run_b, n_bootstrap=500)
    assert res["ci_contains_zero"] is True
    assert res["statistically_faster"] is False


def test_compare_interleaved_rounds_protocol() -> None:
    """compare_interleaved enforces >=3 rounds and reports consistent faster rounds."""
    rounds_a = [[20.0, 21.0, 20.5], [20.2, 20.8, 20.1], [21.0, 20.4, 20.6]]
    rounds_b = [[12.0, 12.5, 12.2], [11.9, 12.4, 12.1], [12.3, 12.0, 12.4]]
    res = ABComparisonEngine.compare_interleaved(rounds_a, rounds_b, n_bootstrap=500)
    assert res["num_rounds"] == 3
    assert res["meets_min_rounds"] is True
    assert res["consistent_faster_rounds"] == 3
    assert res["statistically_faster"] is True
    assert res["speedup"] > 1.5
