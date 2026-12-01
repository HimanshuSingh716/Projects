"""Gym-style environment over valid HLS configurations from HLSDataset.

A state is a coarse bucket of (latency, LUT, FF, BRAM, DSP).  Actions have a
fixed meaning across benchmarks, which lets a single Q-table transfer to
held-out benchmarks:

    0..4  move to the neighbouring configuration that minimises
          latency / LUT / FF / BRAM / DSP respectively
    5     stop the episode

Neighbours are configurations whose knob vectors differ in exactly one knob.
Actions pointing at a non-existent configuration are invalid and penalised.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from .data import RAW_METRICS, Z_COLUMNS
from .reward import RewardWeights, is_feasible, score, transition_reward

STOP_ACTION = 5
ACTION_LABELS = ("latency", "lut", "ff", "bram", "dsp", "stop")
Z_FOR_ACTION = ["z_" + column for column in RAW_METRICS] + [None]


@dataclass
class StepResult:
    state: tuple[int, ...]
    reward: float
    done: bool
    info: dict[str, Any]


class HLSDesignEnv:
    """Episodic environment for one benchmark's measured design space."""

    def __init__(
        self,
        designs: list[dict[str, Any]],
        weights: RewardWeights,
        budgets: Mapping[str, float],
        max_steps: int = 12,
        seed: int = 0,
    ) -> None:
        if not designs:
            raise ValueError("An environment needs at least one design.")
        self.designs = designs
        self.weights = weights
        self.budgets = budgets
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.vectors = [tuple(float(v) for v in design["knob_vector"]) for design in designs]
        self._index = {vector: i for i, vector in enumerate(self.vectors)}
        self.neighbors: list[list[int]] = [self._find_neighbors(i) for i in range(len(designs))]
        self.current = 0
        self.steps = 0
        self.done = False
        self.visited: set[int] = {0}
        self.best_score = score(self.designs[0], self.weights, self.budgets)

    def _find_neighbors(self, index: int) -> list[int]:
        vector = self.vectors[index]
        return [
            other
            for other, candidate in enumerate(self.vectors)
            if other != index and sum(a != b for a, b in zip(vector, candidate)) == 1
        ]

    def reset(self, start_index: int | None = None) -> tuple[tuple[int, ...], dict[str, Any]]:
        self.current = int(self.rng.integers(len(self.designs))) if start_index is None else start_index
        self.steps = 0
        self.done = False
        self.visited = {self.current}
        self.best_score = score(self.current_design, self.weights, self.budgets)
        return self.state, {"start_index": self.current}

    @property
    def state(self) -> tuple[int, ...]:
        """Metric buckets plus a coarse 'episode phase' (early/mid/late)."""

        base = tuple(int(v) for v in self.designs[self.current]["state"])
        phase = min(2, (3 * self.steps) // max(1, self.max_steps))
        return base + (phase,)

    @property
    def current_design(self) -> dict[str, Any]:
        return self.designs[self.current]

    def candidates(self, index: int | None = None) -> list[int | None]:
        """For each action, the neighbour index it resolves to (None = invalid)."""

        index = self.current if index is None else index
        neighbors = self.neighbors[index]
        choices: list[int | None] = []
        for action in range(STOP_ACTION):
            z_column = Z_FOR_ACTION[action]
            choices.append(
                min(neighbors, key=lambda j: float(self.designs[j][z_column])) if neighbors else None
            )
        choices.append(None)  # stop resolves to no neighbour
        return choices

    def valid_actions(self, index: int | None = None) -> list[int]:
        return [a for a, target in enumerate(self.candidates(index)) if target is not None or a == STOP_ACTION]

    def step(self, action: int) -> StepResult:
        if self.done:
            raise RuntimeError("Episode is finished; call reset() first.")
        if not 0 <= action <= STOP_ACTION:
            raise ValueError(f"Unknown action {action}; expected 0..{STOP_ACTION}")

        previous = self.current_design
        target = self.candidates()[action]
        if action == STOP_ACTION:
            # Best-so-far has already been credited step by step.
            reward = 0.0
            self.done = True
        elif target is None:
            reward = -self.weights.invalid_action_penalty
        else:
            revisited = target in self.visited
            self.current = target
            self.visited.add(target)
            candidate_score = score(self.current_design, self.weights, self.budgets)
            # Potential-based shaping with potential = best score found so far.
            # This makes the return equal to the metric we actually report.
            reward = max(0.0, candidate_score - self.best_score) - self.weights.step_cost
            self.best_score = max(self.best_score, candidate_score)
            if revisited:
                reward -= self.weights.revisit_penalty
            else:
                reward += self.weights.novelty_bonus

        self.steps += 1
        if self.steps >= self.max_steps:
            self.done = True
        info = {
            "feasible": is_feasible(self.current_design, self.budgets),
            "design_id": self.current_design["design_id"],
            "action": ACTION_LABELS[action],
        }
        return StepResult(state=self.state, reward=float(reward), done=self.done, info=info)
