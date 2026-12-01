"""Evaluation on held-out benchmarks with baselines and an exhaustive oracle."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .baselines import greedy_walk, oracle, q_policy, random_design, random_walk
from .data import PreparedData
from .env import HLSDesignEnv
from .qlearning import QLearningAgent
from .reward import RewardWeights


def evaluate(
    agent: QLearningAgent,
    prepared: PreparedData,
    weights: RewardWeights,
    eval_episodes: int = 25,
    max_steps: int = 12,
    seed: int = 0,
    q_temperature: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (per-run results, per-method summary) on test benchmarks."""

    rows: list[dict[str, Any]] = []
    for benchmark in prepared.test_benchmarks:
        designs = prepared.by_benchmark[benchmark]
        oracle_row = oracle(
            HLSDesignEnv(designs, weights, prepared.budgets, max_steps=max_steps, seed=seed),
            weights,
            prepared.budgets,
        )
        oracle_score = oracle_row["best_score"]

        for run in range(eval_episodes):
            run_seed = seed + 1000 * run
            for method, run_one in (
                (
                    "q_learning",
                    lambda env: q_policy(agent, env, weights, prepared.budgets, temperature=q_temperature),
                ),
                ("random_walk", lambda env: random_walk(env, weights, prepared.budgets)),
                ("greedy_walk", lambda env: greedy_walk(env, weights, prepared.budgets)),
                ("random_design", lambda env: random_design(env, weights, prepared.budgets)),
            ):
                env = HLSDesignEnv(designs, weights, prepared.budgets, max_steps=max_steps, seed=run_seed)
                result = run_one(env)
                rows.append(
                    {
                        "benchmark": benchmark,
                        "method": method,
                        "run": run,
                        "oracle_score": oracle_score,
                        "regret": oracle_score - result["best_score"],
                        **result,
                    }
                )

    results = pd.DataFrame(rows)
    summary = (
        results.groupby("method")
        .agg(
            mean_best_score=("best_score", "mean"),
            mean_regret=("regret", "mean"),
            median_regret=("regret", "median"),
            feasible_rate=("feasible", "mean"),
            mean_latency=("best_latency", "mean"),
            mean_lut=("best_lut", "mean"),
        )
        .reset_index()
        .sort_values("mean_regret")
    )
    return results, summary


def _percentile_ci(values: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    lower, upper = (1.0 - level) / 2.0, (1.0 + level) / 2.0
    return float(np.quantile(values, lower)), float(np.quantile(values, upper))


def cluster_bootstrap_ci(
    results: pd.DataFrame,
    method: str,
    value: str = "regret",
    n_boot: int = 10000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float]:
    """Bootstrap CI for a method's mean, resampling whole benchmarks.

    Resampling benchmarks (rather than individual runs) preserves the paired
    structure of the experiment and treats benchmarks as the independent unit.
    """

    subset = results[results["method"] == method]
    benchmarks = sorted(subset["benchmark"].unique())
    means = np.array(
        [subset[subset["benchmark"] == b][value].mean() for b in benchmarks], dtype=float
    )
    rng = np.random.default_rng(seed)
    sampled = means[rng.integers(0, len(means), size=(n_boot, len(means)))].mean(axis=1)
    return _percentile_ci(sampled, level)


def paired_bootstrap_ci(
    results: pd.DataFrame,
    method_a: str,
    method_b: str,
    value: str = "regret",
    n_boot: int = 10000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float, float]:
    """Mean of (A - B) with a paired, benchmark-clustered bootstrap CI.

    Both methods are evaluated on the same (benchmark, run) pairs, so we
    resample benchmarks jointly and take the difference of their means.
    """

    subset = results[results["method"].isin([method_a, method_b])]
    benchmarks = sorted(subset["benchmark"].unique())
    a_means, b_means = [], []
    for benchmark in benchmarks:
        block = subset[subset["benchmark"] == benchmark]
        a_means.append(block[block["method"] == method_a][value].mean())
        b_means.append(block[block["method"] == method_b][value].mean())
    a_means = np.asarray(a_means, dtype=float)
    b_means = np.asarray(b_means, dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(benchmarks), size=(n_boot, len(benchmarks)))
    differences = a_means[indices].mean(axis=1) - b_means[indices].mean(axis=1)
    low, high = _percentile_ci(differences, level)
    return float(np.mean(a_means - b_means)), low, high


def confidence_intervals(
    experiment_a: pd.DataFrame,
    experiment_b: pd.DataFrame | None = None,
    n_boot: int = 10000,
    seed: int = 0,
) -> pd.DataFrame:
    """Build a CSV-ready table of 95% bootstrap CIs and paired comparisons."""

    rows: list[dict[str, Any]] = []
    for method in sorted(experiment_a["method"].unique()):
        low, high = cluster_bootstrap_ci(experiment_a, method, n_boot=n_boot, seed=seed)
        rows.append(
            {
                "experiment": "A",
                "quantity": f"mean regret [{method}]",
                "estimate": float(experiment_a.loc[experiment_a["method"] == method, "regret"].mean()),
                "ci_low": low,
                "ci_high": high,
            }
        )
    comparisons = [
        ("q_learning", "random_walk"),
        ("q_learning", "greedy_walk"),
        ("q_learning", "random_design"),
    ]
    available = set(experiment_a["method"].unique())
    for index, (a, b) in enumerate(comparisons):
        if a not in available or b not in available:
            continue
        estimate, low, high = paired_bootstrap_ci(
            experiment_a, a, b, n_boot=n_boot, seed=seed + index
        )
        rows.append(
            {
                "experiment": "A",
                "quantity": f"regret difference [{a} - {b}]",
                "estimate": estimate,
                "ci_low": low,
                "ci_high": high,
            }
        )
    if experiment_b is not None and not experiment_b.empty:
        for method in sorted(experiment_b["method"].unique()):
            low, high = cluster_bootstrap_ci(experiment_b, method, n_boot=n_boot, seed=seed)
            rows.append(
                {
                    "experiment": "B",
                    "quantity": f"mean regret [{method}]",
                    "estimate": float(experiment_b.loc[experiment_b["method"] == method, "regret"].mean()),
                    "ci_low": low,
                    "ci_high": high,
                }
            )
        available_b = set(experiment_b["method"].unique())
        if {"q_learning", "random_archetype"}.issubset(available_b):
            estimate, low, high = paired_bootstrap_ci(
                experiment_b, "q_learning", "random_archetype", n_boot=n_boot, seed=seed + 9
            )
            rows.append(
                {
                    "experiment": "B",
                    "quantity": "regret difference [q_learning - random_archetype]",
                    "estimate": estimate,
                    "ci_low": low,
                    "ci_high": high,
                }
            )
    return pd.DataFrame(rows)


def per_benchmark_table(results: pd.DataFrame) -> pd.DataFrame:
    """Mean regret by benchmark and method (useful for appendix tables)."""

    return (
        results.groupby(["benchmark", "method"])["regret"]
        .mean()
        .unstack("method")
        .round(3)
        .reset_index()
    )


def save_tables(
    results: pd.DataFrame,
    summary: pd.DataFrame,
    history: list[dict[str, Any]],
    output_dir: str | Path,
) -> None:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    results.to_csv(directory / "evaluation.csv", index=False)
    summary.to_csv(directory / "summary.csv", index=False)
    pd.DataFrame(history).to_csv(directory / "learning.csv", index=False)
