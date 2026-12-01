import pytest

from src.env import HLSDesignEnv, STOP_ACTION
from src.reward import RewardWeights


def _design(index, knob, state=0, latency=100, lut=50):
    return {
        "design_id": f"bench.__PARA__L0-{knob}",
        "knob_vector": (float(knob),),
        "state": (state,) * 5,
        "latency_average_cycles": latency,
        "resources_lut_used": lut,
        "resources_ff_used": 10,
        "resources_bram_used": 1,
        "resources_dsp_used": 1,
        "z_latency_average_cycles": float(index),
        "z_resources_lut_used": 0.0,
        "z_resources_ff_used": 0.0,
        "z_resources_bram_used": 0.0,
        "z_resources_dsp_used": 0.0,
    }


def _env():
    budgets = {
        "resources_lut_used": 100,
        "resources_ff_used": 20,
        "resources_bram_used": 2,
        "resources_dsp_used": 2,
    }
    designs = [_design(0, 1), _design(1, 2), _design(2, 4)]
    return HLSDesignEnv(designs, RewardWeights(), budgets, max_steps=3, seed=0)


def test_neighbors_are_one_knob_changes():
    env = _env()
    # With a single knob, every design is a one-step neighbour of the others.
    assert env.neighbors[0] == [1, 2]
    assert env.neighbors[1] == [0, 2]
    assert env.neighbors[2] == [0, 1]


def test_stop_ends_episode():
    env = _env()
    env.reset(start_index=1)
    result = env.step(STOP_ACTION)
    assert result.done and result.reward == 0.0
    with pytest.raises(RuntimeError):
        env.step(0)


def test_max_steps_ends_episode():
    env = _env()
    env.reset(start_index=0)
    for _ in range(3):
        result = env.step(0)
    assert result.done
