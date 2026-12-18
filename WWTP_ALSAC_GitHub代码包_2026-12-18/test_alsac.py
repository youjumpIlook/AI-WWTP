"""Unit tests for the E05 AL-SAC implementation."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch as th
from gymnasium import spaces

from alsac import (
    ALSAC,
    CostReplayBuffer,
    conservative_cost_target,
    lagrangian_actor_loss,
    projected_dual_update,
    soft_reward_target,
)

ROOT = Path(__file__).resolve().parent


class TinyCostEnv(gym.Env):
    def __init__(self):
        self.observation_space = spaces.Box(-10, 10, shape=(2,), dtype=np.float32)
        self.action_space = spaces.Box(-1, 1, shape=(1,), dtype=np.float32)
        self.count = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.count = 0
        return np.array([0.1, -0.2], dtype=np.float32), {}

    def step(self, action):
        self.count += 1
        obs = np.array([0.1 * self.count, float(action[0])], dtype=np.float32)
        truncated = self.count >= 5
        return obs, -0.1 * float(action[0] ** 2), False, truncated, {
            "cost": np.array([0.2 * self.count, 0.1 * self.count], dtype=np.float32)
        }


class TestCostReplayAndTargets(unittest.TestCase):
    def test_cost_order_and_timeout_done_semantics(self):
        observation_space = spaces.Box(-10, 10, shape=(2,), dtype=np.float32)
        action_space = spaces.Box(-1, 1, shape=(1,), dtype=np.float32)
        buffer = CostReplayBuffer(4, observation_space, action_space, n_costs=2, device="cpu")
        obs = np.array([[0.0, 0.0]], dtype=np.float32)
        next_obs = np.array([[1.0, 1.0]], dtype=np.float32)
        action = np.array([[0.25]], dtype=np.float32)
        buffer.add(obs, next_obs, action, np.array([-1.0]), np.array([True]), [{
            "cost": [2.0, 3.0], "TimeLimit.truncated": True,
        }])
        buffer.add(obs, next_obs, action, np.array([-2.0]), np.array([True]), [{
            "cost": [4.0, 5.0], "TimeLimit.truncated": False,
        }])
        np.testing.assert_array_equal(buffer.costs[:2, 0], [[2.0, 3.0], [4.0, 5.0]])
        sample = buffer._get_samples(np.array([0, 1]))
        np.testing.assert_array_equal(sample.costs.numpy(), [[2.0, 3.0], [4.0, 5.0]])
        np.testing.assert_array_equal(sample.dones.numpy(), [[0.0], [1.0]])
        np.testing.assert_array_equal(sample.rewards.numpy(), [[-1.0], [-2.0]])

    def test_reward_target_scale_and_timeout_semantics(self):
        reward = th.tensor([[-40.0], [-40.0]])
        next_q = th.tensor([[-100.0], [-100.0]])
        next_log_prob = th.tensor([[-2.0], [-2.0]])
        done = th.tensor([[0.0], [1.0]])
        target = soft_reward_target(reward, next_q, next_log_prob, th.tensor(0.5), done, 0.99, 0.01)
        th.testing.assert_close(target, th.tensor([[-0.4 + 0.99 * (-99.0)], [-0.4]]))

    def test_conservative_cost_target_max_and_terminal_mask(self):
        cost = th.tensor([[2.0], [2.0]])
        done = th.tensor([[0.0], [1.0]])
        target = conservative_cost_target(
            cost, th.tensor([[3.0], [8.0]]), th.tensor([[5.0], [4.0]]), done, 0.9,
        )
        th.testing.assert_close(target, th.tensor([[6.5], [2.0]]))

    def test_actor_lagrangian_sign_and_zero_dual_reduction(self):
        entropy = th.tensor(0.2)
        log_prob = th.tensor([[-1.0], [-2.0]])
        reward_q = th.tensor([[3.0], [4.0]])
        cost_q = th.tensor([[2.0, 5.0], [4.0, 7.0]])
        zero = lagrangian_actor_loss(entropy, log_prob, reward_q, cost_q, th.zeros(2))
        expected = (entropy * log_prob - reward_q).mean()
        th.testing.assert_close(zero, expected)
        positive = lagrangian_actor_loss(entropy, log_prob, reward_q, cost_q, th.tensor([2.0, 0.5]))
        th.testing.assert_close(positive, zero + th.tensor(((2 * 2.0 + 0.5 * 5.0) + (2 * 4.0 + 0.5 * 7.0)) / 2))

    def test_dual_batch_mean_budget_sign_and_projection(self):
        updated = projected_dual_update(
            [0.0, 0.2], np.array([[3.0, 1.0], [5.0, 1.0]]), [4.0, 2.0], 0.1,
        )
        np.testing.assert_allclose(updated, [0.0, 0.1])
        increased = projected_dual_update([0.1], np.array([[5.0], [7.0]]), [4.0], 0.1)
        np.testing.assert_allclose(increased, [0.3])


class TestALSACModel(unittest.TestCase):
    def make_model(self):
        return ALSAC(
            "MlpPolicy", TinyCostEnv(), n_costs=2, cost_budgets=[1.0, 2.0],
            cost_gamma=0.9, dual_learning_rate=0.01, dual_initial=[0.0, 0.1],
            policy_kwargs={"net_arch": [16, 16]}, learning_rate=1e-3,
            buffer_size=100, learning_starts=8, batch_size=4, train_freq=1,
            gradient_steps=1, seed=7, device="cpu",
        )

    def test_twin_cost_critics_targets_and_budget(self):
        model = self.make_model()
        self.assertEqual(len(model.cost_critics), 2)
        for online, target in zip(model.cost_critics, model.cost_critic_targets):
            self.assertEqual(len(online.q_networks), 2)
            self.assertEqual(len(target.q_networks), 2)
            for online_parameter, target_parameter in zip(online.parameters(), target.parameters()):
                th.testing.assert_close(online_parameter, target_parameter)
        self.assertFalse(model.cost_critic_targets.training)
        np.testing.assert_array_equal(model.cost_budgets, [1.0, 2.0])

    def test_initial_state_dual_estimator_learn_and_reload(self):
        initial_observation = np.array([[0.1, -0.2]], dtype=np.float32)
        model = ALSAC(
            "MlpPolicy", TinyCostEnv(), n_costs=2, cost_budgets=[1.0, 2.0],
            cost_gamma=0.9, dual_learning_rate=0.01, dual_initial=[0.0, 0.1],
            reward_scale=0.01, dual_estimator="initial_state",
            dual_initial_observation=initial_observation, dual_initial_action_samples=4,
            policy_kwargs={"net_arch": [16, 16]}, learning_rate=1e-3,
            buffer_size=100, learning_starts=8, batch_size=4, train_freq=1,
            gradient_steps=1, seed=11, device="cpu",
        )
        model.learn(total_timesteps=12)
        self.assertTrue(np.isfinite(model.dual_variables).all())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "initial_dual.zip"
            model.save(path)
            loaded = ALSAC.load(path, device="cpu")
            self.assertEqual(loaded.dual_estimator, "initial_state")
            self.assertEqual(loaded.dual_initial_action_samples, 4)
            self.assertEqual(loaded.reward_scale, 0.01)
            np.testing.assert_array_equal(loaded.dual_initial_observation, initial_observation)
            np.testing.assert_array_equal(loaded.dual_variables, model.dual_variables)

    def test_learn_save_reload_policy_cost_dual_and_replay(self):
        model = self.make_model()
        model.learn(total_timesteps=24)
        self.assertEqual(model.replay_buffer.size(), 24)
        self.assertTrue(np.isfinite(model.dual_variables).all())
        self.assertTrue((model.dual_variables >= 0).all())
        probe = np.array([[0.3, -0.4]], dtype=np.float32)
        expected_action, _ = model.predict(probe, deterministic=True)
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "alsac.zip"
            replay_path = Path(directory) / "replay.pkl"
            model.save(model_path)
            model.save_replay_buffer(replay_path)
            loaded = ALSAC.load(model_path, device="cpu")
            loaded.load_replay_buffer(replay_path)
            actual_action, _ = loaded.predict(probe, deterministic=True)
            np.testing.assert_array_equal(actual_action, expected_action)
            np.testing.assert_array_equal(loaded.dual_variables, model.dual_variables)
            np.testing.assert_array_equal(loaded.cost_budgets, model.cost_budgets)
            self.assertEqual(loaded.replay_buffer.size(), 24)
            np.testing.assert_array_equal(
                loaded.replay_buffer.costs[:24], model.replay_buffer.costs[:24],
            )
            for original_critic, loaded_critic in zip(model.cost_critics, loaded.cost_critics):
                for original_parameter, loaded_parameter in zip(original_critic.parameters(), loaded_critic.parameters()):
                    th.testing.assert_close(original_parameter, loaded_parameter)

    def test_frozen_protocol_budget_matches_pi_replay(self):
        protocol = json.loads((ROOT / "alsac_protocol.json").read_text(encoding="utf-8"))
        self.assertEqual(protocol["status"], "FROZEN_BEFORE_AL_SAC_TRAINING")
        self.assertEqual(protocol["constraint_budget"]["margin_multiplier"], 1.0)
        np.testing.assert_allclose(
            protocol["constraint_budget"]["values"], [2.5918188233005015, 24.108194314322777],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
