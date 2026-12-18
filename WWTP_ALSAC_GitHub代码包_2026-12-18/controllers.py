"""Project-local controllers used to validate and adapt BSM1.

The upstream bsm2-python 0.0.16 PID class calculates integral and anti-windup
increments but does not accumulate them across steps. AccumulatingPID preserves
the public parameter interface while maintaining both states. It is introduced
here rather than patching the installed third-party package.
"""
from __future__ import annotations

import numpy as np
from bsm2_python.bsm2.aerationcontrol import PID


class AccumulatingPID(PID):
    """Continuous-time PID discretized with forward Euler state accumulation."""

    def output(self, signal: float, dt: float, inject: float = 0):
        if dt <= 0:
            raise ValueError("dt must be positive")
        self.error = self.k * (self.setpoint - signal)
        self.integral += self.error / self.t_i * dt
        self.derivative = self.k * self.t_d * (self.error - self.prev_error) / dt
        self.prev_error = self.error
        if self.use_antiwindup:
            self.aw += (self.prev_lim - self.prev_signal) / self.t_t * dt
        else:
            self.aw = 0.0
        control_signal = self.error + self.integral + self.derivative + self.offset + self.aw + inject
        self.prev_signal = control_signal
        control_signal = float(np.clip(control_signal, self.min_value, self.max_value))
        self.prev_lim = control_signal
        return control_signal
