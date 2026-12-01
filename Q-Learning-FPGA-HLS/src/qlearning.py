"""Tabular Q-learning with a Q-table shared across benchmarks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .env import HLSDesignEnv
from .reward import RewardWeights


def _key(state: tuple[int, ...], action: int) -> str:
    return f"{'|'.join(map(str, state))}|{action}"


class QLearningAgent:
    def __init__(
        self,
        weights: RewardWeights,
        budgets: Mapping[str, float],
        alpha: float = 0.1,
        gamma: float = 0.9,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.997,
        max_steps: int = 12,
        seed: int = 0,
    ) -> None:
        self.weights = weights
        self.budgets = budgets
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.q: dict[str, float] = {}

    def value(self, state: tuple[int, ...], action: int) -> float:
        return self.q.get(_key(state, action), 0.0)

    def select_action(
        self,
        state: tuple[int, ...],
        env: HLSDesignEnv,
        explore: bool = True,
        temperature: float | None = None,
    ) -> int:
        valid = env.valid_actions()
        if temperature is not None and temperature > 0:
            values = np.array([self.value(state, action) for action in valid], dtype=float)
            probabilities = np.exp((values - values.max()) / temperature)
            probabilities /= probabilities.sum()
            return int(self.rng.choice(valid, p=probabilities))
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.choice(valid))
        values = {action: self.value(state, action) for action in valid}
        best = max(values.values())
        tied = [action for action, value in values.items() if value == best]
        return int(self.rng.choice(tied))

    def update(
        self,
        state: tuple[int, ...],
        action: int,
        reward: float,
        next_state: tuple[int, ...],
        done: bool,
        valid_next_actions: Sequence[int],
    ) -> float:
        future = 0.0 if done else max(self.value(next_state, a) for a in valid_next_actions)
        key = _key(state, action)
        current = self.q.get(key, 0.0)
        target = reward + self.gamma * future
        self.q[key] = current + self.alpha * (target - current)
        return self.q[key]

    def train(
        self,
        datasets: Mapping[str, list[dict[str, Any]]],
        train_benchmarks: Sequence[str],
        episodes: int = 2500,
    ) -> list[dict[str, Any]]:
        """Train on train-benchmark design spaces; return per-episode returns."""

        history: list[dict[str, Any]] = []
        benchmarks = [b for b in train_benchmarks if b in datasets]
        if not benchmarks:
            raise ValueError("No training benchmarks available.")
        # Neighbour graphs are expensive and fixed per benchmark: build once.
        envs = {
            benchmark: HLSDesignEnv(
                datasets[benchmark],
                self.weights,
                self.budgets,
                max_steps=self.max_steps,
                seed=int(self.rng.integers(0, 2**31)),
            )
            for benchmark in benchmarks
        }
        for episode in range(episodes):
            benchmark = str(self.rng.choice(benchmarks))
            env = envs[benchmark]
            state, _ = env.reset()
            total = 0.0
            while not env.done:
                action = self.select_action(state, env, explore=True)
                result = env.step(action)
                self.update(
                    state,
                    action,
                    result.reward,
                    result.state,
                    result.done,
                    env.valid_actions(),
                )
                total += result.reward
                state = result.state
            history.append({"episode": episode, "benchmark": benchmark, "return": total})
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        return history

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "q": self.q,
            "alpha": self.alpha,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
        }
        destination.write_text(json.dumps(payload, indent=2, sort_keys=True))

    def load(self, path: str | Path) -> "QLearningAgent":
        payload = json.loads(Path(path).read_text())
        self.q = payload["q"]
        self.alpha = payload.get("alpha", self.alpha)
        self.gamma = payload.get("gamma", self.gamma)
        self.epsilon = payload.get("epsilon", self.epsilon)
        return self
