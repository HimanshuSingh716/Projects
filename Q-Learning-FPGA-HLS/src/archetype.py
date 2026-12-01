"""Alternative formulation: contextual Q-learning over configuration archetypes.

The knob-neighbour environment in :mod:`src.env` is faithful to the proposal
but tabular Q-learning over a shared bucket state struggles there: a random
walk is a strong baseline because simply visiting many designs often finds the
best one.  This module adds a complementary, strictly simpler RL formulation
that isolates the *selection* question:

    state  = coarse context of the benchmark (size + median resource profile)
    action = which configuration archetype to select
    reward = score of the design returned by that archetype

Archetypes are buckets of the encoded HLS knob vectors (a deterministic hash
of the most common loop directives), so this needs no extra dependencies and
transfers cleanly to held-out benchmarks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .data import RESOURCE_METRICS, PreparedData
from .qlearning import QLearningAgent
from .reward import RewardWeights, is_feasible, score

# The four most prevalent knob positions across the design space.
META_KNOBS = ((0, 0), (0, 1), (1, 0), (2, 0))  # (kind code: 0=PIPE,1=PARA,2=TILE; loop index)


@dataclass
class ArchetypeModel:
    n_archetypes: int

    def assign_one(self, vector: Sequence[float]) -> int:
        code = 0
        for kind, loop in META_KNOBS:
            position = kind * 8 + loop
            value = float(vector[position]) if position < len(vector) else -1.0
            if value < 0:
                bucket = 0
            else:
                bucket = int(np.clip(np.log2(max(1.0, value + 1.0)), 0, 7))
            code = (code * 8 + bucket) % (self.n_archetypes * 97)
        return code % self.n_archetypes

    def assign(self, vectors: Sequence[Sequence[float]]) -> np.ndarray:
        return np.array([self.assign_one(vector) for vector in vectors], dtype=int)


def build_archetypes(prepared: PreparedData, n_archetypes: int = 8, seed: int = 0) -> ArchetypeModel:
    """Archetype buckets are global; the seed is accepted for API symmetry."""

    return ArchetypeModel(n_archetypes=n_archetypes)


def _context(designs: Sequence[dict[str, Any]], model: ArchetypeModel) -> tuple[int, ...]:
    medians = {
        column: np.median([float(design[column]) for design in designs])
        for column in ["latency_average_cycles", *RESOURCE_METRICS]
    }
    context = []
    for column in ["latency_average_cycles", *RESOURCE_METRICS]:
        value = np.log1p(medians[column])
        context.append(int(np.clip(value // 2, 0, 7)))
    context.append(len(designs) // 50)
    return tuple(context)


def _designs_by_archetype(
    designs: Sequence[dict[str, Any]], model: ArchetypeModel
) -> dict[int, list[dict[str, Any]]]:
    grouped: dict[int, list[dict[str, Any]]] = {i: [] for i in range(model.n_archetypes)}
    for design in designs:
        grouped[model.assign_one(design["knob_vector"])].append(design)
    return grouped


def train(
    prepared: PreparedData,
    weights: RewardWeights,
    model: ArchetypeModel,
    episodes: int = 3000,
    alpha: float = 0.2,
    epsilon_start: float = 1.0,
    epsilon_min: float = 0.05,
    epsilon_decay: float = 0.999,
    seed: int = 0,
) -> QLearningAgent:
    """Train a contextual Q-table on the training benchmarks."""

    agent = QLearningAgent(
        weights=weights,
        budgets=prepared.budgets,
        alpha=alpha,
        gamma=0.0,
        epsilon_start=epsilon_start,
        epsilon_min=epsilon_min,
        epsilon_decay=epsilon_decay,
        seed=seed,
    )
    rng = np.random.default_rng(seed)
    contexts = {
        benchmark: _context(designs, model)
        for benchmark, designs in prepared.by_benchmark.items()
    }
    grouped = {
        benchmark: _designs_by_archetype(designs, model)
        for benchmark, designs in prepared.by_benchmark.items()
    }
    benchmarks = list(prepared.train_benchmarks)
    for _ in range(episodes):
        benchmark = str(rng.choice(benchmarks))
        state = contexts[benchmark]
        action = agent.select_action(state, _BanditEnv(grouped[benchmark], model.n_archetypes))
        pool = grouped[benchmark][action]
        if not pool:
            reward = -weights.invalid_action_penalty
        else:
            chosen = pool[int(rng.integers(len(pool)))]
            reward = score(chosen, weights, prepared.budgets)
        agent.update(state, action, reward, state, True, [])
        agent.epsilon = max(agent.epsilon_min, agent.epsilon * agent.epsilon_decay)
    return agent


class _BanditEnv:
    """Minimal interface expected by ``QLearningAgent.select_action``."""

    def __init__(self, grouped: Mapping[int, list[dict[str, Any]]], n_actions: int) -> None:
        self.grouped = grouped
        self.n_actions = n_actions

    def valid_actions(self) -> list[int]:
        return list(range(self.n_actions))


def evaluate(
    agent: QLearningAgent,
    prepared: PreparedData,
    weights: RewardWeights,
    model: ArchetypeModel,
    episodes: int = 20,
    seed: int = 0,
) -> pd.DataFrame:
    """Compare greedy Q policy, random archetype and exhaustive oracle."""

    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for benchmark in prepared.test_benchmarks:
        designs = prepared.by_benchmark[benchmark]
        grouped = _designs_by_archetype(designs, model)
        state = _context(designs, model)
        oracle_design = max(designs, key=lambda design: score(design, weights, prepared.budgets))
        oracle_score = score(oracle_design, weights, prepared.budgets)
        env = _BanditEnv(grouped, model.n_archetypes)
        for run in range(episodes):
            q_action = agent.select_action(state, env, explore=False)
            q_pool = grouped[q_action]
            q_design = q_pool[int(rng.integers(len(q_pool)))] if q_pool else oracle_design
            random_action = int(rng.choice(env.valid_actions()))
            random_pool = grouped[random_action]
            random_choice = (
                random_pool[int(rng.integers(len(random_pool)))] if random_pool else oracle_design
            )
            for method, design in (("q_learning", q_design), ("random_archetype", random_choice)):
                rows.append(
                    {
                        "benchmark": benchmark,
                        "method": method,
                        "run": run,
                        "best_score": score(design, weights, prepared.budgets),
                        "oracle_score": oracle_score,
                        "regret": oracle_score - score(design, weights, prepared.budgets),
                        "feasible": is_feasible(design, prepared.budgets),
                        "best_latency": float(design["latency_average_cycles"]),
                        "best_lut": float(design["resources_lut_used"]),
                    }
                )
    return pd.DataFrame(rows)
