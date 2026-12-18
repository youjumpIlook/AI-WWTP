"""Tests for frozen water-quality reward shaping and physical reward auditing."""
from __future__ import annotations

import unittest

import numpy as np

from bsm1_gym_env import BSM1GymEnv
from reward_wrappers import LinearViolationRewardWrapper, linear_violation_reward


class RewardWrapperTests(unittest.TestCase):
    def test_below_limit_has_zero_water_quality_credit(self) -> None:
        reward, snh_penalty, tn_penalty = linear_violation_reward(-40.0, 2.0, 12.0, 100.0, 100.0)
        self.assertEqual(reward, -40.0)
        self.assertEqual(snh_penalty, 0.0)
        self.assertEqual(tn_penalty, 0.0)

    def test_positive_normalized_violation_formula(self) -> None:
        reward, snh_penalty, tn_penalty = linear_violation_reward(-40.0, 6.0, 27.0, 100.0, 100.0)
        self.assertEqual(snh_penalty, 50.0)
        self.assertEqual(tn_penalty, 50.0)
        self.assertEqual(reward, -140.0)

    def test_negative_weights_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            linear_violation_reward(-1.0, 0.0, 0.0, -1.0, 100.0)
        env = BSM1GymEnv(episode_days=1 / 96)
        with self.assertRaises(ValueError):
            LinearViolationRewardWrapper(env, tn_weight=-1.0)

    def test_wrapper_preserves_energy_audit_and_accumulates_shaped_return(self) -> None:
        base = BSM1GymEnv(episode_days=3 / 96)
        env = LinearViolationRewardWrapper(base, snh_weight=100.0, tn_weight=100.0)
        env.reset(seed=42)
        returns = []
        energy_returns = []
        for _ in range(2):
            _, reward, _, _, info = env.step(np.zeros(4))
            expected, snh_penalty, tn_penalty = linear_violation_reward(
                info["energy_reward"], info["effluent_snh"], info["effluent_tn"], 100.0, 100.0,
            )
            self.assertAlmostEqual(reward, expected, places=12)
            self.assertAlmostEqual(info["energy_reward"], -info["energy_kwh"], places=12)
            self.assertAlmostEqual(info["water_quality_penalty"], snh_penalty + tn_penalty, places=12)
            returns.append(reward)
            energy_returns.append(info["energy_reward"])
        self.assertAlmostEqual(info["shaped_episode_return"], sum(returns), places=10)
        self.assertAlmostEqual(info["episode_return"], sum(energy_returns), places=10)
        env.reset(seed=42)
        _, reward, _, _, info = env.step(np.zeros(4))
        self.assertEqual(info["shaped_episode_return"], reward)


if __name__ == "__main__":
    unittest.main()
