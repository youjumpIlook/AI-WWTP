"""Regression tests for official noise routing and closed-loop state replay."""
from __future__ import annotations

import unittest

import numpy as np

from bsm1_closed_loop import OfficialBSM1CL
from validate_bsm1 import (
    DEFAULT_OFFICIAL, MINUTE, convert_compact_influent, linearize_influent,
    load_official, with_endpoint,
)


class ClosedLoopAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.official = DEFAULT_OFFICIAL
        cls.noise_file = cls.official / "influent_files" / "sensornoise.ascii"
        dry = convert_compact_influent(cls.official / "influent_files" / "dryinfluent.ascii")
        cls.dry = with_endpoint(linearize_influent(dry, MINUTE))
        cls.const = load_official(cls.official / "influent_files" / "constinfluent.ascii")

    def make_model(self, data: np.ndarray, endtime: float) -> OfficialBSM1CL:
        return OfficialBSM1CL(
            data_in=data,
            timestep=MINUTE,
            endtime=endtime,
            noise_file=self.noise_file,
            use_noise=True,
        )

    def test_official_noise_columns_and_sno2_range(self) -> None:
        model = self.make_model(self.dry, 4 * MINUTE)
        raw = np.loadtxt(self.noise_file)
        model.step(0)
        self.assertEqual(model.sno2_sensor.max_value, 20.0)
        self.assertEqual(model.noise_so5_used_all[0], raw[0, 1])
        self.assertEqual(model.noise_sno2_used_all[0], raw[0, 2])
        self.assertNotEqual(model.noise_so5_used_all[0], model.noise_sno2_used_all[0])
        self.assertEqual(model.kla3_a, 240.0)
        self.assertEqual(model.kla4_a, 240.0)

    def test_snapshot_restore_replays_identical_trajectory(self) -> None:
        model = self.make_model(self.dry, 12 * MINUTE)
        for i in range(5):
            model.step(i)
        snapshot = model.snapshot_state()
        for i in range(5, 10):
            model.step(i)
        expected_effluent = model.ys_eff_all[5:10].copy()
        expected_qintr = model.qintr_all[5:10].copy()
        expected_kla5 = model.klas_all[5:10, 4].copy()
        expected_sensor = model.so5_signal_all[5:10].copy()
        expected_reactor = model.reactor3.y0.copy()
        expected_settler = model.settler.ys0.copy()

        model.restore_state(snapshot)
        for i in range(5, 10):
            model.step(i)
        np.testing.assert_array_equal(model.ys_eff_all[5:10], expected_effluent)
        np.testing.assert_array_equal(model.qintr_all[5:10], expected_qintr)
        np.testing.assert_array_equal(model.klas_all[5:10, 4], expected_kla5)
        np.testing.assert_array_equal(model.so5_signal_all[5:10], expected_sensor)
        np.testing.assert_array_equal(model.reactor3.y0, expected_reactor)
        np.testing.assert_array_equal(model.settler.ys0, expected_settler)

    def test_transfer_state_is_independent_of_source(self) -> None:
        source = self.make_model(self.dry, 6 * MINUTE)
        target = self.make_model(self.dry, 6 * MINUTE)
        for i in range(4):
            source.step(i)
        source.transfer_state_to(target)
        expected = target.reactor1.y0.copy()
        source.reactor1.y0[:] = -999
        source.qintr_pid.integral = -999
        np.testing.assert_array_equal(target.reactor1.y0, expected)
        self.assertNotEqual(target.qintr_pid.integral, -999)

    def test_chunked_constant_run_matches_continuous(self) -> None:
        continuous = OfficialBSM1CL(
            data_in=self.const, timestep=MINUTE, endtime=7.5 * MINUTE, use_noise=False,
        )
        for i in range(len(continuous.simtime)):
            continuous.step(i)

        first = OfficialBSM1CL(
            data_in=self.const, timestep=MINUTE, endtime=3.5 * MINUTE, use_noise=False,
        )
        for i in range(len(first.simtime)):
            first.step(i)
        second = OfficialBSM1CL(
            data_in=self.const, timestep=MINUTE, endtime=3.5 * MINUTE, use_noise=False,
        )
        first.transfer_state_to(second)
        second.simtime = continuous.simtime[4:8].copy()
        second.data_time = second.data_time + 4 * MINUTE
        second.noise_timestep = second.noise_timestep + 4 * MINUTE
        for i in range(len(second.simtime)):
            second.step(i)

        self.assertEqual(len(continuous.simtime), 8)
        self.assertEqual(len(first.simtime), 4)
        self.assertEqual(len(second.simtime), 4)
        # The second chunk retains the continuous run's global time origin.
        np.testing.assert_array_equal(second.ys_eff, continuous.ys_eff)
        np.testing.assert_array_equal(second.reactor2.y0, continuous.reactor2.y0)
        np.testing.assert_array_equal(second.settler.ys0, continuous.settler.ys0)
        self.assertEqual(second.qintr, continuous.qintr)
        self.assertEqual(second.kla5_a, continuous.kla5_a)

    def test_zero_noise_mode_has_two_zero_channels(self) -> None:
        model = OfficialBSM1CL(
            data_in=self.const,
            timestep=MINUTE,
            endtime=3 * MINUTE,
            use_noise=False,
        )
        model.step(0)
        self.assertEqual(model.noise_so5_used_all[0], 0.0)
        self.assertEqual(model.noise_sno2_used_all[0], 0.0)

    def test_external_action_bounds_targets_and_pid_isolation(self) -> None:
        model = self.make_model(self.dry, 3 * MINUTE)
        qintr_integral = model.qintr_pid.integral
        kla5_integral = model.kla5_pid.integral
        model.step_external(0, [350.0, 0.0, 175.0], 5.0)
        self.assertEqual(model.kla3_a, 350.0)
        self.assertEqual(model.kla4_a, 0.0)
        self.assertEqual(model.kla5_pid_signal, 175.0)
        self.assertEqual(model.recycle_ratio_all[0], 5.0)
        self.assertEqual(model.qintr_target_all[0], 5.0 * model.y_in_all[0, 14])
        self.assertEqual(model.qintr_pid.integral, qintr_integral)
        self.assertEqual(model.kla5_pid.integral, kla5_integral)
        with self.assertRaises(ValueError):
            model.step_external(1, [351.0, 0.0, 0.0], 1.0)
        with self.assertRaises(ValueError):
            model.step_external(1, [0.0, 0.0, 0.0], -0.1)
        with self.assertRaises(ValueError):
            model.step_external(1, [0.0, 0.0], 1.0)


if __name__ == "__main__":
    unittest.main()
