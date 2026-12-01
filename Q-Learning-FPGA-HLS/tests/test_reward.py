from src.reward import RewardWeights, is_feasible, score, transition_reward, violation


def _design(latency, lut, z_latency=0.0, z_lut=0.0):
    return {
        "latency_average_cycles": latency,
        "resources_lut_used": lut,
        "resources_ff_used": 10,
        "resources_bram_used": 1,
        "resources_dsp_used": 1,
        "z_latency_average_cycles": z_latency,
        "z_resources_lut_used": z_lut,
        "z_resources_ff_used": 0.0,
        "z_resources_bram_used": 0.0,
        "z_resources_dsp_used": 0.0,
    }


def test_violation_and_feasibility():
    budgets = {"resources_lut_used": 100, "resources_ff_used": 20, "resources_bram_used": 2, "resources_dsp_used": 2}
    assert violation(_design(10, 50), budgets) == 0.0
    assert is_feasible(_design(10, 50), budgets)
    assert violation(_design(10, 150), budgets) == 0.5
    assert not is_feasible(_design(10, 150), budgets)


def test_score_penalises_violations_and_rewards_improvement():
    weights = RewardWeights()
    budgets = {"resources_lut_used": 100, "resources_ff_used": 20, "resources_bram_used": 2, "resources_dsp_used": 2}
    fast = _design(100, 50, z_latency=-1.0)
    slow = _design(200, 50, z_latency=1.0)
    assert score(fast, weights, budgets) > score(slow, weights, budgets)
    assert transition_reward(slow, fast, weights, budgets) > 0
    over_budget = _design(100, 200, z_latency=-1.0)
    assert score(over_budget, weights, budgets) < score(fast, weights, budgets)
