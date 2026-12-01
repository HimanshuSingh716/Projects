"""Baseline selection strategies used to judge the Q-learning agent."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .env import HLSDesignEnv, STOP_ACTION
from .qlearning import QLearningAgent
from .reward import RewardWeights, is_feasible, score

RAW_KEYS = {
    "latency": "latency_average_cycles",
    "lut": "resources_lut_used",
    "ff": "resources_ff_used",
    "bram": "resources_bram_used",
    "dsp": "resources_dsp_used",
}


def summarize(
    visited: Sequence[dict[str, Any]],
    weights: RewardWeights,
    budgets: Mapping[str, float],
) -> dict[str, Any]:
    """Summarise the best design found by a run."""

    best = max(visited, key=lambda design: score(design, weights, budgets))
    row: dict[str, Any] = {
        "best_score": score(best, weights, budgets),
        "feasible": is_feasible(best, budgets),
        "violation": 0.0,
    }
    for name, column in RAW_KEYS.items():
        row[f"best_{name}"] = float(best[column])
    from .reward import violation

    row["violation"] = violation(best, budgets)
    return row


def random_design(env: HLSDesignEnv, weights: RewardWeights, budgets: Mapping[str, float]) -> dict[str, Any]:
    index = int(env.rng.integers(len(env.designs)))
    return summarize([env.designs[index]], weights, budgets)


def _walk(
    env: HLSDesignEnv,
    weights: RewardWeights,
    budgets: Mapping[str, float],
    chooser: Callable[[HLSDesignEnv], int],
) -> dict[str, Any]:
    env.reset()
    visited = [env.current_design]
    while not env.done:
        action = chooser(env)
        env.step(action)
        visited.append(env.current_design)
    return summarize(visited, weights, budgets)


def random_walk(env: HLSDesignEnv, weights: RewardWeights, budgets: Mapping[str, float]) -> dict[str, Any]:
    def choose(current_env: HLSDesignEnv) -> int:
        valid = [a for a in current_env.valid_actions() if a != STOP_ACTION]
        return int(current_env.rng.choice(valid)) if valid else STOP_ACTION

    return _walk(env, weights, budgets, choose)


def greedy_walk(env: HLSDesignEnv, weights: RewardWeights, budgets: Mapping[str, float]) -> dict[str, Any]:
    def choose(current_env: HLSDesignEnv) -> int:
        candidates = current_env.candidates()
        options = [
            (score(current_env.designs[target], weights, budgets), action)
            for action, target in enumerate(candidates)
            if target is not None
        ]
        if not options:
            return STOP_ACTION
        best_score, best_action = max(options)
        if best_score <= score(current_env.current_design, weights, budgets):
            return STOP_ACTION
        return best_action

    return _walk(env, weights, budgets, choose)


def q_policy(
    agent: QLearningAgent,
    env: HLSDesignEnv,
    weights: RewardWeights,
    budgets: Mapping[str, float],
    temperature: float | None = None,
) -> dict[str, Any]:
    """Rollout of the trained agent (greedy, or Boltzmann if temperature is set)."""

    env.reset()
    visited = [env.current_design]
    while not env.done:
        action = agent.select_action(env.state, env, explore=False, temperature=temperature)
        env.step(action)
        visited.append(env.current_design)
    return summarize(visited, weights, budgets)


def oracle(env: HLSDesignEnv, weights: RewardWeights, budgets: Mapping[str, float]) -> dict[str, Any]:
    """Exhaustive best design: the upper bound any search method can reach."""

    return summarize(env.designs, weights, budgets)


@dataclass(frozen=True)
class BaselineName:
    value: str
