"""Unit tests for project-local controller fixes."""
import unittest

from controllers import AccumulatingPID


class AccumulatingPIDTest(unittest.TestCase):
    def test_integral_accumulates_across_steps(self):
        pid = AccumulatingPID(
            k=1.0, t_i=1.0, t_d=0.0, t_t=1.0, offset=0.0,
            min_value=-100.0, max_value=100.0, setpoint=1.0,
            use_antiwindup=False,
        )
        first = pid.output(signal=0.0, dt=0.1)
        second = pid.output(signal=0.0, dt=0.1)
        self.assertAlmostEqual(first, 1.1)  # proportional 1.0 + accumulated integral 0.1
        self.assertAlmostEqual(second, 1.2)  # proportional 1.0 + accumulated integral 0.2
        self.assertAlmostEqual(pid.integral, 0.2)

    def test_antiwindup_state_accumulates(self):
        pid = AccumulatingPID(
            k=1.0, t_i=1.0, t_d=0.0, t_t=0.5, offset=0.0,
            min_value=0.0, max_value=0.15, setpoint=1.0,
            use_antiwindup=True,
        )
        pid.output(signal=0.0, dt=0.1)
        self.assertEqual(pid.aw, 0.0)  # no previous saturation error on the first call
        pid.output(signal=0.0, dt=0.1)
        self.assertLess(pid.aw, 0.0)
        previous = pid.aw
        pid.output(signal=0.0, dt=0.1)
        self.assertLess(pid.aw, previous)


if __name__ == "__main__":
    unittest.main()
