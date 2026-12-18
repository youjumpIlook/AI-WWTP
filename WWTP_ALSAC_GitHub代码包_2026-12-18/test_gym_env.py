"""Contract, determinism and equivalence tests for the BSM1 Gymnasium interface."""
from __future__ import annotations

import unittest

import gymnasium as gym
import numpy as np
from gymnasium.utils.env_checker import check_env

from bsm1_closed_loop import OfficialBSM1CL
from bsm1_gym_env import (
    ACTION_HIGH, ACTION_LOW, BSM1GymEnv, DEFAULT_INITIAL_STATE,
    FRAME_STACK, INTEGRATION_STEPS_PER_DECISION, OBSERVATION_NAMES,
    normalized_log_barrier,
)
from validate_bsm1 import MINUTE, QUARTER_HOUR


class GymEnvironmentTests(unittest.TestCase):
    def make_env(self, **kwargs) -> BSM1GymEnv:
        kwargs.setdefault("episode_days", 12 / 96)
        kwargs.setdefault("initial_state_path", DEFAULT_INITIAL_STATE)
        return BSM1GymEnv(**kwargs)

    @staticmethod
    def assert_observation_equal(test, actual, expected) -> None:
        if isinstance(expected, dict):
            test.assertEqual(actual.keys(), expected.keys())
            for key in expected:
                np.testing.assert_array_equal(actual[key], expected[key])
        else:
            np.testing.assert_array_equal(actual, expected)

    def test_action_mapping_boundaries_clipping_and_validation(self) -> None:
        np.testing.assert_array_equal(BSM1GymEnv.map_action(-np.ones(4)), ACTION_LOW)
        np.testing.assert_array_equal(BSM1GymEnv.map_action(np.ones(4)), ACTION_HIGH)
        np.testing.assert_allclose(
            BSM1GymEnv.map_action(np.zeros(4)), [175.0, 175.0, 175.0, 2.5],
        )
        np.testing.assert_array_equal(BSM1GymEnv.map_action(np.full(4, 2.0)), ACTION_HIGH)
        np.testing.assert_array_equal(BSM1GymEnv.map_action(np.full(4, -2.0)), ACTION_LOW)
        with self.assertRaises(ValueError):
            BSM1GymEnv.map_action([0.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            BSM1GymEnv.map_action([0.0, 0.0, 0.0, np.nan])

    def test_gymnasium_api_episode_and_frame_stack(self) -> None:
        env = self.make_env(episode_days=2 / 96)
        check_env(env, skip_render_check=True)
        initial, reset_info = env.reset(seed=123)
        self.assertEqual(initial.shape, (8, 8))
        self.assertEqual(reset_info["integration_steps"], 30)
        self.assertEqual(reset_info["true_observation"].shape, (8,))
        np.testing.assert_array_equal(initial, np.tile(initial[0], (8, 1)))
        self.assertTrue(env.observation_space.contains(initial))
        first, _, terminated, truncated, info = env.step(np.zeros(4, dtype=np.float32))
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        np.testing.assert_array_equal(first[:-1], initial[1:])
        np.testing.assert_array_equal(first[-1], info["true_observation"].astype(np.float32))
        self.assertEqual(info["integration_steps_per_action"], 15)
        second, _, terminated, truncated, _ = env.step(np.zeros(4, dtype=np.float32))
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertTrue(env.observation_space.contains(second))
        with self.assertRaises(RuntimeError):
            env.step(np.zeros(4))

    def test_external_environment_matches_direct_adapter_exactly(self) -> None:
        env = self.make_env(episode_days=2 / 96, control_mode="external")
        env.reset(seed=7)
        direct = env._make_model()
        direct.restore_state(env._initial_state)
        action = np.array([-0.25, 0.5, 0.75, -0.5])
        physical = env.map_action(action)
        for decision in range(2):
            env.step(action)
            for i in range(15 * decision, 15 * (decision + 1)):
                direct.step_external(i, physical[:3], physical[3])
        for name in (
            "ys_eff_all", "y_out3_all", "y_out5_all", "qintr_all", "klas_all",
            "sno2_signal_all", "so5_signal_all", "external_kla_targets_all",
            "qintr_target_all", "recycle_ratio_all", "perf_factors_all",
        ):
            np.testing.assert_array_equal(getattr(env.model, name), getattr(direct, name))
        np.testing.assert_array_equal(env.model.reactor3.y0, direct.reactor3.y0)
        np.testing.assert_array_equal(env.model.settler.ys0, direct.settler.ys0)

    def test_pi_mode_ignores_actions_and_matches_direct_adapter(self) -> None:
        env = self.make_env(episode_days=2 / 96, control_mode="pi")
        env.reset(seed=8)
        direct = env._make_model()
        direct.restore_state(env._initial_state)
        env.step(np.ones(4))
        env.step(-np.ones(4))
        for i in range(30):
            direct.step(i)
        for name in (
            "ys_eff_all", "y_out3_all", "qintr_all", "klas_all",
            "sno2_signal_all", "so5_signal_all", "perf_factors_all",
        ):
            np.testing.assert_array_equal(getattr(env.model, name), getattr(direct, name))
        self.assertIsNone(env._initial_state.get("output_history"))

    def test_explicit_consecutive_missing_mask_hold_age_and_recovery(self) -> None:
        env = self.make_env(
            episode_days=4 / 96,
            observation_mode="missing",
            missing_start_probability=0.0,
            missing_intervals={"influent_snh": [(1 / 96, 3 / 96)]},
        )
        initial, _ = env.reset(seed=11)
        channel = OBSERVATION_NAMES.index("influent_snh")
        held = float(initial["values"][-1, channel])
        first, _, _, _, first_info = env.step(np.zeros(4))
        self.assertEqual(first["valid_mask"][-1, channel], 0)
        self.assertAlmostEqual(float(first["missing_age_days"][-1, channel]), 1 / 96)
        self.assertAlmostEqual(float(first["values"][-1, channel]), held, places=6)
        self.assertNotAlmostEqual(
            float(first["values"][-1, channel]),
            float(first_info["true_observation"][channel]),
            places=6,
        )
        second, _, _, _, _ = env.step(np.zeros(4))
        self.assertEqual(second["valid_mask"][-1, channel], 0)
        self.assertAlmostEqual(float(second["missing_age_days"][-1, channel]), 2 / 96)
        recovered, _, _, _, recovered_info = env.step(np.zeros(4))
        self.assertEqual(recovered["valid_mask"][-1, channel], 1)
        self.assertEqual(float(recovered["missing_age_days"][-1, channel]), 0.0)
        np.testing.assert_array_equal(
            recovered["values"][-1], recovered_info["true_observation"].astype(np.float32),
        )
        self.assertTrue(env.observation_space.contains(recovered))

    def test_seeded_stochastic_missingness_and_reset_are_reproducible(self) -> None:
        kwargs = {
            "observation_mode": "missing",
            "missing_start_probability": 0.35,
            "missing_continue_probability": 0.75,
        }
        first = self.make_env(**kwargs)
        second = self.make_env(**kwargs)
        first.reset(seed=2026)
        second.reset(seed=2026)
        actions = np.linspace(-0.8, 0.8, 32).reshape(8, 4)
        trajectory = []
        for action in actions:
            a = first.step(action)
            b = second.step(action)
            self.assert_observation_equal(self, a[0], b[0])
            self.assertEqual(a[1], b[1])
            np.testing.assert_array_equal(a[4]["cost"], b[4]["cost"])
            trajectory.append((a[0], a[1]))
        first.reset(seed=2026)
        for action, (expected_obs, expected_reward) in zip(actions, trajectory):
            actual = first.step(action)
            self.assert_observation_equal(self, actual[0], expected_obs)
            self.assertEqual(actual[1], expected_reward)

    def test_environment_snapshot_restores_plant_history_and_rng(self) -> None:
        env = self.make_env(
            observation_mode="missing",
            missing_start_probability=0.3,
            missing_continue_probability=0.65,
        )
        env.reset(seed=99)
        actions = np.linspace(-1.0, 1.0, 32).reshape(8, 4)
        for action in actions[:3]:
            env.step(action)
        snapshot = env.snapshot_state()
        expected = [env.step(action) for action in actions[3:]]
        expected_reactor = env.model.reactor4.y0.copy()
        env.restore_state(snapshot)
        actual = [env.step(action) for action in actions[3:]]
        for a, b in zip(actual, expected):
            self.assert_observation_equal(self, a[0], b[0])
            self.assertEqual(a[1], b[1])
            self.assertEqual(a[2:4], b[2:4])
            np.testing.assert_array_equal(a[4]["cost"], b[4]["cost"])
            np.testing.assert_array_equal(a[4]["missing_mask"], b[4]["missing_mask"])
            np.testing.assert_array_equal(a[4]["true_observation"], b[4]["true_observation"])
        np.testing.assert_array_equal(env.model.reactor4.y0, expected_reactor)

    def test_reward_is_negative_interval_energy_and_cost_parameters_are_explicit(self) -> None:
        env = self.make_env(episode_days=1 / 96, cost_epsilon=1e-4, cost_overflow_slope=2.5)
        env.reset(seed=0)
        _, reward, terminated, truncated, info = env.step(np.zeros(4))
        expected = -float(np.sum(env.model.perf_factors_all[:15, :2]) * MINUTE)
        self.assertAlmostEqual(reward, expected, places=12)
        self.assertEqual(reward, -info["energy_kwh"])
        self.assertAlmostEqual(info["energy_kwh"], info["ae_kwh"] + info["pe_kwh"], places=12)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertIsNone(info["constraint_budget"])
        self.assertEqual(info["cost_parameter_status"], "PROJECT_PROVISIONAL_NOT_REPORTED_BY_PAPER")
        self.assertAlmostEqual(normalized_log_barrier(4.0, 4.0, 1e-4, 2.5), -np.log(1e-4))
        self.assertAlmostEqual(
            normalized_log_barrier(5.0, 4.0, 1e-4, 2.5), -np.log(1e-4) + 2.5 * 0.25,
        )

    def test_invalid_environment_configuration_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.make_env(episode_days=15.0)
        with self.assertRaises(ValueError):
            self.make_env(episode_days=0.01)
        with self.assertRaises(ValueError):
            self.make_env(control_mode="unknown")
        with self.assertRaises(ValueError):
            self.make_env(missing_start_probability=1.1)
        with self.assertRaises(ValueError):
            self.make_env(missing_intervals={"bad_channel": [(0.0, 0.01)]})


if __name__ == "__main__":
    unittest.main()
