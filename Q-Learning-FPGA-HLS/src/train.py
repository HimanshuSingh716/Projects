"""End-to-end experiment: prepare data, train Q-learning, evaluate, plot.

Run from the project root::

    python -m src.train
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from . import archetype
from .data import prepare
from .evaluate import confidence_intervals, evaluate, per_benchmark_table, save_tables
from .plots import feasibility_bar, latency_resource_scatter, learning_curve, regret_bar
from .qlearning import QLearningAgent
from .reward import RewardWeights


def run(config_path: str | Path = "configs/default.json") -> None:
    config = json.loads(Path(config_path).read_text())
    data_config = config["data"]
    agent_config = config["agent"]
    output = config["output"]

    prepared = prepare(
        path=data_config["path"],
        test_fraction=data_config["test_fraction"],
        max_latency_factor=data_config["max_latency_factor"],
        n_buckets=data_config["n_buckets"],
        budget_quantile=data_config["budget_quantile"],
        seed=data_config["seed"],
    )
    weights = RewardWeights.from_dict(config["reward"])

    print(
        f"Designs: {len(prepared.frame)} | benchmarks: {len(prepared.by_benchmark)} "
        f"| train/test: {len(prepared.train_benchmarks)}/{len(prepared.test_benchmarks)}"
    )
    print(f"Test benchmarks: {', '.join(prepared.test_benchmarks)}")
    print(f"Resource budgets: {prepared.budgets}")

    agent = QLearningAgent(
        weights=weights,
        budgets=prepared.budgets,
        alpha=agent_config["alpha"],
        gamma=agent_config["gamma"],
        epsilon_start=agent_config["epsilon_start"],
        epsilon_min=agent_config["epsilon_min"],
        epsilon_decay=agent_config["epsilon_decay"],
        max_steps=agent_config["max_steps"],
        seed=agent_config["seed"],
    )
    history = agent.train(
        datasets=prepared.by_benchmark,
        train_benchmarks=prepared.train_benchmarks,
        episodes=agent_config["episodes"],
    )
    results, summary = evaluate(
        agent,
        prepared,
        weights,
        eval_episodes=agent_config["eval_episodes"],
        max_steps=agent_config["max_steps"],
        seed=agent_config["seed"] + 1,
        q_temperature=agent_config.get("eval_temperature"),
    )

    save_tables(results, summary, history, output["tables"])
    figures = Path(output["figures"])
    learning_curve(pd.DataFrame(history), figures / "learning_curve.png")
    regret_bar(summary, figures / "regret.png")
    feasibility_bar(summary, figures / "feasibility.png")
    latency_resource_scatter(results, figures / "latency_vs_lut.png", resource="lut")
    agent.save(output["model"])

    print("\n[Experiment A] Knob-neighbour environment — held-out benchmarks:")
    print(summary.to_string(index=False))

    # Experiment B: contextual archetype selection (complementary formulation).
    archetype_config = config.get("archetype", {})
    model = archetype.build_archetypes(prepared, archetype_config.get("n_archetypes", 8))
    arch_agent = archetype.train(
        prepared,
        weights,
        model,
        episodes=archetype_config.get("episodes", 3000),
        seed=archetype_config.get("seed", 1),
    )
    arch_results = archetype.evaluate(
        arch_agent,
        prepared,
        weights,
        model,
        episodes=archetype_config.get("eval_episodes", 20),
        seed=archetype_config.get("seed", 1) + 1,
    )
    arch_results.to_csv(Path(output["tables"]) / "archetype_evaluation.csv", index=False)
    arch_summary = (
        arch_results.groupby("method")
        .agg(
            mean_best_score=("best_score", "mean"),
            mean_regret=("regret", "mean"),
            median_regret=("regret", "median"),
            feasible_rate=("feasible", "mean"),
        )
        .reset_index()
        .sort_values("mean_regret")
    )
    arch_summary.to_csv(Path(output["tables"]) / "archetype_summary.csv", index=False)
    regret_bar(arch_summary, figures / "archetype_regret.png")

    # Uncertainty estimates: 95% bootstrap CIs, clustered by benchmark.
    ci = confidence_intervals(results, arch_results, seed=agent_config["seed"])
    ci.to_csv(Path(output["tables"]) / "confidence_intervals.csv", index=False)
    per_benchmark_table(results).to_csv(
        Path(output["tables"]) / "per_benchmark.csv", index=False
    )
    print("\n95% confidence intervals (benchmark-clustered bootstrap):")
    print(ci.to_string(index=False))
    print("\n[Experiment B] Contextual archetype selection — held-out benchmarks:")
    print(arch_summary.to_string(index=False))
    print(f"\nArtifacts written to {output['tables']}, {output['figures']}, {output['model']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.json")
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
