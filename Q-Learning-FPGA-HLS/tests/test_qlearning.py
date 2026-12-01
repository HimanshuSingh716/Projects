from src.qlearning import QLearningAgent
from src.reward import RewardWeights


def test_update_increases_q_for_positive_reward():
    agent = QLearningAgent(weights=RewardWeights(), budgets={}, alpha=0.5, gamma=0.9, seed=0)
    state = (0, 0, 0, 0, 0)
    agent.update(state, 0, 1.0, state, True, list(range(6)))
    assert agent.value(state, 0) == 0.5


def test_save_and_load(tmp_path):
    agent = QLearningAgent(weights=RewardWeights(), budgets={}, seed=0)
    agent.q["1|2|3|4|5|0"] = 0.75
    path = tmp_path / "q.json"
    agent.save(path)
    loaded = QLearningAgent(weights=RewardWeights(), budgets={}).load(path)
    assert loaded.value((1, 2, 3, 4, 5), 0) == 0.75
