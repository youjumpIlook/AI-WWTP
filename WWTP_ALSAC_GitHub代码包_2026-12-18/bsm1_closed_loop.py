"""Project-level BSM1 closed-loop corrections and deterministic state snapshots.

The installed bsm2-python 0.0.16 BSM1CL is explicitly marked as unvalidated.
This adapter keeps third-party sources unchanged while correcting the official
BSM1 controller, fixed-aeration and two-channel sensor-noise protocol.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
from bsm2_python.bsm1_base import BSM1Base
from bsm2_python.bsm1_cl import BSM1CL
from bsm2_python.bsm2.init import aerationcontrolinit_bsm1 as ac_init
from bsm2_python.bsm2.init import asm1init_bsm1 as asm_init

from controllers import AccumulatingPID

SO = 7
SNO = 8
REACTORS = ("reactor1", "reactor2", "reactor3", "reactor4", "reactor5")
STREAMS = (
    "y_in1", "y_out1", "y_out2", "y_out3", "y_out4", "y_out5",
    "y_out5_r", "ys_in", "ys_out", "ys_eff",
)
SCALARS = (
    "qintr", "sludge_height", "kla3_a", "kla4_a", "kla5_a",
    "ae", "pe", "me", "sno2_signal", "so5_signal",
    "qintr_pid_signal", "kla5_pid_signal",
)
PID_STATES = (
    "integral", "derivative", "error", "prev_error", "prev_signal",
    "prev_lim", "aw", "setpoint",
)


class OfficialBSM1CL(BSM1CL):
    """BSM1 closed loop with official control and sensor-noise adaptations.

    Corrections relative to bsm2-python 0.0.16:
    - accumulate PI integral and anti-windup states across calls;
    - use official KLa3=KLa4=240 d^-1;
    - use sensornoise.ascii column 2 for SO5 and column 3 for SNO2;
    - use the official SNO2 measurement upper limit of 20 g N/m3.

    Extra per-step arrays retain controller and settler states needed for
    official performance/OCI evaluation. Snapshot methods capture dynamic
    state only, not output history, so long warm-ups remain memory-bounded.
    """

    def __init__(
        self,
        data_in: np.ndarray,
        timestep: float,
        endtime: float,
        *,
        noise_file: str | Path | None = None,
        use_noise: bool = True,
        tempmodel: bool = False,
        activate: bool = False,
    ) -> None:
        # Parent construction with zero noise avoids its CSV-only, one-channel
        # loader. Official ASCII noise is loaded below without altering sources.
        super().__init__(
            data_in=data_in,
            timestep=timestep,
            endtime=endtime,
            use_noise=0,
            tempmodel=tempmodel,
            activate=activate,
        )
        self.qintr_pid = AccumulatingPID(**ac_init.PID_QINTR_PARAMS)
        self.kla5_pid = AccumulatingPID(**ac_init.PID_KLA5_PARAMS)
        self.kla3_a = float(asm_init.KLA3)
        self.kla4_a = float(asm_init.KLA4)
        self.sno2_sensor.max_value = 20.0
        self.use_official_noise = bool(use_noise)

        if use_noise:
            if noise_file is None:
                raise ValueError("Official sensornoise.ascii path is required when use_noise=True")
            noise = np.loadtxt(noise_file)
            if noise.ndim != 2 or noise.shape[1] < 3:
                raise ValueError(f"Expected time plus at least two noise columns, got {noise.shape}")
            if noise[-1, 0] < self.endtime:
                raise ValueError("Noise file does not cover the simulation end time")
            self.noise_timestep = noise[:, 0].copy()
            self.noise_so5 = noise[:, 1].copy()
            self.noise_sno2 = noise[:, 2].copy()
        else:
            self.noise_timestep = self.simtime.copy()
            self.noise_so5 = np.zeros(len(self.simtime))
            self.noise_sno2 = np.zeros(len(self.simtime))

        n = len(self.simtime)
        self.qintr_all = np.zeros(n)
        self.qintr_pid_signal_all = np.zeros(n)
        self.kla5_pid_signal_all = np.zeros(n)
        self.klas_all = np.zeros((n, 5))
        self.sno2_signal_all = np.zeros(n)
        self.so5_signal_all = np.zeros(n)
        self.noise_sno2_used_all = np.zeros(n)
        self.noise_so5_used_all = np.zeros(n)
        self.ys_tss_internal_all = np.zeros((n, 10))
        # Command logs are shared by PI and external control. The historical
        # *_pid_signal names remain for compatibility with the validated PI
        # exporter; under external control they contain the external targets.
        self.external_kla_targets_all = np.zeros((n, 3))
        self.qintr_target_all = np.zeros(n)
        self.recycle_ratio_all = np.zeros(n)

    def noise_index(self, step: float) -> int:
        """Return the latest noise sample at or before the integration time."""
        idx = int(np.searchsorted(self.noise_timestep, step + 1e-7, side="right") - 1)
        return int(np.clip(idx, 0, len(self.noise_timestep) - 1))

    def _record_step(
        self,
        i: int,
        noise_sno2: float,
        noise_so5: float,
        kla_targets: np.ndarray,
        qintr_target: float,
        recycle_ratio: float,
    ) -> None:
        """Record one advanced plant step identically for PI and external control."""
        self.qintr_all[i] = self.qintr
        self.qintr_pid_signal_all[i] = self.qintr_pid_signal
        self.kla5_pid_signal_all[i] = self.kla5_pid_signal
        self.klas_all[i] = self.klas
        self.sno2_signal_all[i] = self.sno2_signal
        self.so5_signal_all[i] = self.so5_signal
        self.noise_sno2_used_all[i] = noise_sno2
        self.noise_so5_used_all[i] = noise_so5
        self.ys_tss_internal_all[i] = self.ys_tss_internal
        self.external_kla_targets_all[i] = kla_targets
        self.qintr_target_all[i] = qintr_target
        self.recycle_ratio_all[i] = recycle_ratio

    def step(self, i: int, so4ref: float | None = None, sno2ref: float | None = None):
        """Advance one step with independent official SO5 and SNO2 noise."""
        self.kla5_pid.setpoint = ac_init.SO4REF if so4ref is None else so4ref
        sno2ref = ac_init.SNO2REF if sno2ref is None else sno2ref
        self.qintr_pid.setpoint = sno2ref

        step = float(self.simtime[i])
        stepsize = float(self.timesteps[i])
        idx_noise = self.noise_index(step)
        noise_sno2 = float(self.noise_sno2[idx_noise])
        noise_so5 = float(self.noise_so5[idx_noise])

        self.sno2_signal = self.sno2_sensor.output(
            self.y_out2[SNO], stepsize, noise_sno2,
        )
        inject = ac_init.KFEEDFORWARD * (sno2ref / (sno2ref + 1)) * (
            asm_init.QIN * ac_init.QFFREF - self.qintr
        )
        self.qintr_pid_signal = self.qintr_pid.output(
            self.sno2_signal, stepsize, inject,
        )
        self.qintr = self.qintr_actuator.output(self.qintr_pid_signal, stepsize)

        self.so5_signal = self.so5_sensor.output(
            self.y_out5[SO], stepsize, noise_so5,
        )
        self.kla5_pid_signal = self.kla5_pid.output(self.so5_signal, stepsize)
        self.kla5_a = self.kla5_actuator.output(self.kla5_pid_signal, stepsize)
        self.klas = np.array([0, 0, self.kla3_a, self.kla4_a, self.kla5_a])

        BSM1Base.step(self, i)
        qin = float(self.y_in_all[i, 14])
        kla_targets = np.array([self.kla3_a, self.kla4_a, self.kla5_pid_signal])
        self._record_step(
            i, noise_sno2, noise_so5, kla_targets,
            float(self.qintr_pid_signal), float(self.qintr / qin),
        )

    def step_external(self, i: int, kla_targets, recycle_ratio: float):
        """Advance one step using external aerobic KLa and recycle-ratio commands.

        ``kla_targets`` contains KLa3/KLa4/KLa5 targets in d^-1. KLa3 and
        KLa4 are applied directly because BSM1 has no actuator models for them;
        KLa5 and internal recycle retain their official first-order actuators.
        The recycle ratio is held by the caller, while its flow target is
        recomputed as ratio * current influent Q at every one-minute step.
        Sensor states and official two-channel noise continue to advance, but
        the PI states are deliberately left untouched.
        """
        targets = np.asarray(kla_targets, dtype=float)
        if targets.shape != (3,) or not np.isfinite(targets).all():
            raise ValueError("kla_targets must be three finite values")
        if np.any(targets < 0.0) or np.any(targets > 350.0):
            raise ValueError("External KLa targets must lie in [0, 350] d^-1")
        ratio = float(recycle_ratio)
        if not np.isfinite(ratio) or not 0.0 <= ratio <= 5.0:
            raise ValueError("External recycle ratio must lie in [0, 5]")

        step = float(self.simtime[i])
        stepsize = float(self.timesteps[i])
        idx_noise = self.noise_index(step)
        noise_sno2 = float(self.noise_sno2[idx_noise])
        noise_so5 = float(self.noise_so5[idx_noise])

        # Advance the same sensor/noise path as the validated PI controller.
        self.sno2_signal = self.sno2_sensor.output(
            self.y_out2[SNO], stepsize, noise_sno2,
        )
        self.so5_signal = self.so5_sensor.output(
            self.y_out5[SO], stepsize, noise_so5,
        )

        y_in_timestep = self.y_in[np.where(self.data_time <= step)[0][-1], :]
        qintr_target = ratio * float(y_in_timestep[14])
        self.qintr_pid_signal = qintr_target
        self.qintr = self.qintr_actuator.output(qintr_target, stepsize)
        self.kla3_a, self.kla4_a = float(targets[0]), float(targets[1])
        self.kla5_pid_signal = float(targets[2])
        self.kla5_a = self.kla5_actuator.output(self.kla5_pid_signal, stepsize)
        self.klas = np.array([0, 0, self.kla3_a, self.kla4_a, self.kla5_a])

        BSM1Base.step(self, i)
        self._record_step(
            i, noise_sno2, noise_so5, targets, qintr_target, ratio,
        )

    def snapshot_state(self) -> dict[str, Any]:
        """Deep-copy every dynamic plant/controller state needed for replay."""
        state: dict[str, Any] = {
            "arrays": {name: getattr(self, name).copy() for name in STREAMS},
            "scalars": {
                name: copy.deepcopy(getattr(self, name))
                for name in SCALARS if hasattr(self, name)
            },
            "klas": self.klas.copy(),
            "reactors": {
                name: {
                    "y0": getattr(self, name).y0.copy(),
                    "kla": copy.deepcopy(getattr(self, name).kla),
                }
                for name in REACTORS
            },
            "settler_ys0": self.settler.ys0.copy(),
            "sensor_states": {
                "sno2_sensor": self.sno2_sensor.state.copy(),
                "so5_sensor": self.so5_sensor.state.copy(),
            },
            "actuator_states": {
                "qintr_actuator": self.qintr_actuator.state.copy(),
                "kla5_actuator": self.kla5_actuator.state.copy(),
            },
            "pid_states": {
                "qintr_pid": {
                    name: copy.deepcopy(getattr(self.qintr_pid, name))
                    for name in PID_STATES
                },
                "kla5_pid": {
                    name: copy.deepcopy(getattr(self.kla5_pid, name))
                    for name in PID_STATES
                },
            },
        }
        if hasattr(self, "ys_tss_internal"):
            state["ys_tss_internal"] = self.ys_tss_internal.copy()
        return state

    def restore_state(self, state: dict[str, Any]) -> None:
        """Restore a snapshot; later source-model changes cannot alias into it."""
        for name, value in state["arrays"].items():
            getattr(self, name)[:] = value
        for name, value in state["scalars"].items():
            setattr(self, name, copy.deepcopy(value))
        self.klas = state["klas"].copy()
        for name in REACTORS:
            getattr(self, name).y0 = state["reactors"][name]["y0"].copy()
            getattr(self, name).kla = copy.deepcopy(state["reactors"][name]["kla"])
        self.settler.ys0 = state["settler_ys0"].copy()
        for name, value in state["sensor_states"].items():
            getattr(self, name).state = value.copy()
        for name, value in state["actuator_states"].items():
            getattr(self, name).state = value.copy()
        for pid_name, values in state["pid_states"].items():
            pid = getattr(self, pid_name)
            for name, value in values.items():
                setattr(pid, name, copy.deepcopy(value))
        if "ys_tss_internal" in state:
            self.ys_tss_internal = state["ys_tss_internal"].copy()

    def transfer_state_to(self, target: "OfficialBSM1CL") -> None:
        """Transfer a deep-copied dynamic state to another model instance."""
        target.restore_state(self.snapshot_state())
