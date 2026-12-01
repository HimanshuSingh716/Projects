import numpy as np
import pandas as pd

from src.evaluate import cluster_bootstrap_ci, confidence_intervals, paired_bootstrap_ci, per_benchmark_table


def _results():
    rows = []
    for benchmark in ["b1", "b2", "b3"]:
        for run in range(5):
            rows.append({"benchmark": benchmark, "run": run, "method": "a", "regret": 1.0})
            rows.append({"benchmark": benchmark, "run": run, "method": "b", "regret": 0.5})
    return pd.DataFrame(rows)


def test_cluster_bootstrap_ci_contains_mean():
    low, high = cluster_bootstrap_ci(_results(), "a", n_boot=500, seed=0)
    assert low <= 1.0 <= high


def test_paired_bootstrap_ci_detects_constant_difference():
    mean, low, high = paired_bootstrap_ci(_results(), "a", "b", n_boot=500, seed=0)
    assert np.isclose(mean, 0.5)
    assert np.isclose(low, 0.5) and np.isclose(high, 0.5)


def test_confidence_intervals_and_per_benchmark():
    results = _results()
    table = confidence_intervals(results, n_boot=500, seed=0)
    assert "mean regret [a]" in set(table["quantity"])
    assert set(table["experiment"]) == {"A"}
    per_benchmark = per_benchmark_table(results)
    assert list(per_benchmark.columns) == ["benchmark", "a", "b"]
    assert len(per_benchmark) == 3
