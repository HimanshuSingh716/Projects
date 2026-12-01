"""Reward / score definition shared by the environment and baselines."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

from .data import RESOURCE_METRICS

Z_LATENCY = "z_latency_average_cycles"


@dataclass
class RewardWeights:
    latency: float = 1.0
    lut: float = 0.15
    ff: float = 0.10
    bram: float = 0.10
    dsp: float = 0.10
    constraint_penalty: float = 2.0
    step_cost: float = 0.02
    invalid_action_penalty: float = 0.5
    revisit_penalty: float = 0.05
    novelty_bonus: float = 0.01

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "RewardWeights":
        return cls(**{key: value for key, value in values.items() if key in cls.__dataclass_fields__})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _z_key(column: str) -> str:
    return "z_" + column


def violation(design: Mapping[str, Any], budgets: Mapping[str, float]) -> float:
    """Sum of relative budget overshoots (0 when every resource is within budget)."""

    total = 0.0
    for column in RESOURCE_METRICS:
        budget = budgets.get(column, float("inf"))
        if budget <= 0:
            continue
        total += max(0.0, float(design[column]) / budget - 1.0)
    return total


def is_feasible(design: Mapping[str, Any], budgets: Mapping[str, float]) -> bool:
    return violation(design, budgets) <= 1e-9


def score(
    design: Mapping[str, Any],
    weights: RewardWeights,
    budgets: Mapping[str, float],
) -> float:
    """Higher is better: low latency, low resources, no constraint violations."""

    terms = weights.latency * float(design[Z_LATENCY])
    for column, attribute in zip(RESOURCE_METRICS, ("lut", "ff", "bram", "dsp")):
        terms += getattr(weights, attribute) * float(design[_z_key(column)])
    return -terms - weights.constraint_penalty * violation(design, budgets)


def transition_reward(
    previous: Mapping[str, Any],
    next_design: Mapping[str, Any],
    weights: RewardWeights,
    budgets: Mapping[str, float],
) -> float:
    """Potential-based reward: improvement in score minus a small step cost."""

    return score(next_design, weights, budgets) - score(previous, weights, budgets) - weights.step_cost
