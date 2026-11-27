"""A/B Testing and statistical significance comparison engine."""

import logging
import random
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

try:
    from scipy import stats
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


def _median(values: List[float]) -> float:
    """Compute sample median without external dependencies."""
    if not values:
        return 0.0
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        return float(ordered[mid])
    return 0.5 * (float(ordered[mid - 1]) + float(ordered[mid]))


class ABComparisonEngine:
    """Computes statistical significance, bootstrap CI, effect sizes, and speedup."""

    @staticmethod
    def compute_speedup(latencies_a: List[float], latencies_b: List[float]) -> float:
        """Calculate overall speedup (Mean_A / Mean_B) based on total model iterations."""
        if not latencies_a or not latencies_b:
            return 1.0
        mean_a = sum(latencies_a) / len(latencies_a)
        mean_b = sum(latencies_b) / len(latencies_b)
        if mean_b <= 0.0:
            return 1.0
        return round(mean_a / mean_b, 4)

    @staticmethod
    def compute_cliffs_delta(sample_a: List[float], sample_b: List[float]) -> float:
        """Calculate Cliff's Delta non-parametric effect size."""
        n_a, n_b = len(sample_a), len(sample_b)
        if n_a == 0 or n_b == 0:
            return 0.0

        greater = 0
        lesser = 0
        for x in sample_a:
            for y in sample_b:
                if x > y:
                    greater += 1
                elif x < y:
                    lesser += 1

        delta = (greater - lesser) / float(n_a * n_b)
        return round(delta, 4)

    @staticmethod
    def compute_bootstrap_median_ci(
        sample_a: List[float],
        sample_b: List[float],
        n_bootstrap: int = 2000,
        confidence: float = 0.95,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Compute median difference (A - B) and bootstrap confidence interval.

        Positive values indicate A has higher latency than B (B is faster).
        Concludes B is reliably faster only when the entire CI is strictly > 0.
        """
        if not sample_a or not sample_b:
            return {
                "median_a_ms": 0.0,
                "median_b_ms": 0.0,
                "median_diff_ms": 0.0,
                "ci_low_ms": 0.0,
                "ci_high_ms": 0.0,
                "ci_level": confidence,
                "ci_contains_zero": True,
                "statistically_faster": False,
            }

        med_a = _median(sample_a)
        med_b = _median(sample_b)
        med_diff = med_a - med_b

        rng = random.Random(seed)
        n_a, n_b = len(sample_a), len(sample_b)
        diffs: List[float] = []
        for _ in range(max(100, n_bootstrap)):
            boot_a = rng.choices(sample_a, k=n_a)
            boot_b = rng.choices(sample_b, k=n_b)
            diffs.append(_median(boot_a) - _median(boot_b))

        diffs.sort()
        alpha = 1.0 - confidence
        low_idx = max(0, min(len(diffs) - 1, int(round((alpha / 2.0) * (len(diffs) - 1)))))
        high_idx = max(0, min(len(diffs) - 1, int(round((1.0 - alpha / 2.0) * (len(diffs) - 1)))))
        ci_low = diffs[low_idx]
        ci_high = diffs[high_idx]
        contains_zero = ci_low <= 0.0 <= ci_high

        return {
            "median_a_ms": round(med_a, 4),
            "median_b_ms": round(med_b, 4),
            "median_diff_ms": round(med_diff, 4),
            "ci_low_ms": round(ci_low, 4),
            "ci_high_ms": round(ci_high, 4),
            "ci_level": confidence,
            "ci_contains_zero": contains_zero,
            "statistically_faster": ci_low > 0.0,
        }

    @classmethod
    def compare_runs(
        cls,
        latencies_a: List[float],
        latencies_b: List[float],
        alpha: float = 0.05,
        n_bootstrap: int = 2000,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Perform Mann-Whitney U test, Cliff's delta, speedup, and bootstrap CI."""
        speedup = cls.compute_speedup(latencies_a, latencies_b)
        cliffs_delta = cls.compute_cliffs_delta(latencies_a, latencies_b)
        boot = cls.compute_bootstrap_median_ci(
            latencies_a, latencies_b, n_bootstrap=n_bootstrap, confidence=1.0 - alpha, seed=seed
        )

        p_value = 1.0
        statistic = 0.0
        if HAS_SCIPY and len(latencies_a) >= 5 and len(latencies_b) >= 5:
            res = stats.mannwhitneyu(latencies_a, latencies_b, alternative="two-sided")
            p_value = float(res.pvalue)
            statistic = float(res.statistic)

        is_significant = p_value < alpha
        return {
            "speedup": speedup,
            "cliffs_delta": cliffs_delta,
            "mann_whitney_u": statistic,
            "p_value": p_value,
            "statistically_significant": is_significant,
            "sample_count_a": len(latencies_a),
            "sample_count_b": len(latencies_b),
            **boot,
        }

    @classmethod
    def compare_interleaved(
        cls,
        rounds_a: List[List[float]],
        rounds_b: List[List[float]],
        alpha: float = 0.05,
        n_bootstrap: int = 2000,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Compare interleaved A-B-A-B rounds (protocol section 6.3, >=3 rounds)."""
        n_rounds = min(len(rounds_a), len(rounds_b))
        pooled_a = [x for r in rounds_a[:n_rounds] for x in r]
        pooled_b = [x for r in rounds_b[:n_rounds] for x in r]
        summary = cls.compare_runs(
            pooled_a, pooled_b, alpha=alpha, n_bootstrap=n_bootstrap, seed=seed
        )
        round_diffs = [
            round(_median(rounds_a[i]) - _median(rounds_b[i]), 4)
            for i in range(n_rounds)
            if rounds_a[i] and rounds_b[i]
        ]
        summary["num_rounds"] = n_rounds
        summary["meets_min_rounds"] = n_rounds >= 3
        summary["round_median_diffs_ms"] = round_diffs
        summary["consistent_faster_rounds"] = sum(1 for d in round_diffs if d > 0.0)
        return summary
