"""Publication-style figures generated from experiment results."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COLORS = {
    "q_learning": "#2b6cb0",
    "greedy_walk": "#dd6b20",
    "random_walk": "#718096",
    "random_design": "#a0aec0",
}


def _finish(figure: plt.Figure, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(figure)


def learning_curve(history: pd.DataFrame, path: str | Path, window: int = 50) -> None:
    returns = history["return"].to_numpy(dtype=float)
    if len(returns) < window:
        window = max(1, len(returns))
    smoothed = np.convolve(returns, np.ones(window) / window, mode="valid")
    figure, ax = plt.subplots(figsize=(7, 4))
    ax.plot(smoothed, color=COLORS["q_learning"], linewidth=1.8)
    ax.set_xlabel("Training episode")
    ax.set_ylabel(f"Episode return ({window}-episode mean)")
    ax.set_title("Q-learning convergence on training benchmarks")
    ax.grid(alpha=0.3)
    _finish(figure, path)


def regret_bar(summary: pd.DataFrame, path: str | Path) -> None:
    frame = summary.sort_values("mean_regret")
    figure, ax = plt.subplots(figsize=(7, 4))
    ax.bar(
        frame["method"],
        frame["mean_regret"],
        color=[COLORS.get(name, "#4a5568") for name in frame["method"]],
    )
    ax.set_ylabel("Mean regret vs. exhaustive oracle")
    ax.set_title("Selection quality on held-out benchmarks")
    ax.grid(axis="y", alpha=0.3)
    _finish(figure, path)


def feasibility_bar(summary: pd.DataFrame, path: str | Path) -> None:
    frame = summary.sort_values("feasible_rate", ascending=False)
    figure, ax = plt.subplots(figsize=(7, 4))
    ax.bar(
        frame["method"],
        100 * frame["feasible_rate"],
        color=[COLORS.get(name, "#4a5568") for name in frame["method"]],
    )
    ax.set_ylabel("Configurations satisfying resource budgets (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Resource-constraint satisfaction")
    ax.grid(axis="y", alpha=0.3)
    _finish(figure, path)


def latency_resource_scatter(results: pd.DataFrame, path: str | Path, resource: str = "lut") -> None:
    figure, ax = plt.subplots(figsize=(7, 4.5))
    for method, group in results.groupby("method"):
        ax.scatter(
            group[f"best_{resource}"],
            group["best_latency"],
            s=26,
            alpha=0.75,
            label=method,
            color=COLORS.get(method, "#4a5568"),
            edgecolors="none",
        )
    ax.set_xlabel(f"{resource.upper()} usage (best design found)")
    ax.set_ylabel("Latency (cycles, best design found)")
    ax.set_title("Performance / resource trade-off per method")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _finish(figure, path)
