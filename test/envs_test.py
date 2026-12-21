import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import panda_gym


def run_env(env):
    """Tests running panda gym envs."""
    env.reset()
    for _ in range(1000):
        action = env.action_space.sample()
        _, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            env.reset()
    env.close()
    # check that it allows to be closed multiple times
    env.close()


@pytest.mark.parametrize("env_id", panda_gym.ENV_IDS)
def test_env(env_id):
    """Tests running panda gym envs."""
    env = gym.make(env_id)
    run_env(env)


@pytest.mark.parametrize("env_id", panda_gym.ENV_IDS)
def test_check_env(env_id):
    """Check envs with the env checker."""
    check_env(gym.make(env_id).unwrapped, skip_render_check=True)


@pytest.mark.parametrize("env_id", ["PandaFlip-v3", "PandaFlipDense-v3"])
def test_flip_batched_goals(env_id):
    with gym.make(env_id) as env:
        achieved = np.eye(4)
        desired = achieved[[0, 2, 1, 3]]
        desired[3] *= -1
        rewards = env.unwrapped.compute_reward(achieved, desired, {})
        successes = env.unwrapped.task.is_success(achieved, desired)
        np.testing.assert_array_equal(rewards, [0, -1, -1, 0])
        np.testing.assert_array_equal(successes, [True, False, False, True])
