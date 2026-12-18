"""Gymnasium interface for the validated project-level BSM1 closed loop.

The four-dimensional action, eight-dimensional observation, 15-minute control
interval, 14-day episode and eight-frame stack follow Sobhani et al. (2026).
The physical kWh reward, explicit missingness contract and configurable cost
parameters are project choices; the paper does not fully specify them.
No training is started by this module.
"""
from __future__ import annotations

import copy
import pickle
from collections import deque
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from bsm1_closed_loop import OfficialBSM1CL
from validate_bsm1 import (
    DEFAULT_OFFICIAL, MINUTE, QUARTER_HOUR, convert_compact_influent,
    linearize_influent, with_endpoint,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_INITIAL_STATE = ROOT / "pi_dynamic_validation_results" / "constant_warmup_state.pkl"
OBSERVATION_NAMES = (
    "time_sin", "time_cos", "influent_snh", "reactor3_snh",
    "reactor4_snh", "reactor5_snh", "effluent_snh_excess",
    "effluent_tn_excess",
)
PHYSICAL_ACTION_NAMES = ("KLa3_d^-1", "KLa4_d^-1", "KLa5_d^-1", "Qintr_Qin")
ACTION_LOW = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64)
ACTION_HIGH = np.array([350.0, 350.0, 350.0, 5.0], dtype=np.float64)
SNH_LIMIT = 4.0
TN_LIMIT = 18.0
FRAME_STACK = 8
INTEGRATION_STEPS_PER_DECISION = 15


def normalized_log_barrier(value: float, threshold: float, epsilon: float, overflow_slope: float) -> float:
    """Normalized log-barrier form from AL-SAC Eq. (7), with explicit project parameters."""
    if not 0.0 < epsilon < 1.0:
        raise ValueError("epsilon must lie in (0, 1)")
    if not np.isfinite(overflow_slope) or overflow_slope <= 0.0:
        raise ValueError("overflow_slope must be positive and finite")
    x = float(value)
    if not np.isfinite(x):
        raise ValueError("Constraint value must be finite")
    if x < threshold:
        return float(-np.log(max(epsilon, (threshold - x) / threshold)))
    return float(-np.log(epsilon) + overflow_slope * (x - threshold) / threshold)


class BSM1GymEnv(gym.Env):
    """BSM1 control environment with frame stacking, missingness and replay.

    ``control_mode='pi'`` ignores actions and calls the validated PI path.
    ``control_mode='external'`` maps normalized actions to KLa3/KLa4/KLa5 and
    Qintr/Qin. In missing mode all observation arrays have shape (8, 8),
    ordered oldest to newest. True current observations appear only in info.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        official_dir: str | Path = DEFAULT_OFFICIAL,
        initial_state_path: str | Path = DEFAULT_INITIAL_STATE,
        weather: str = "dry",
        control_mode: str = "external",
        observation_mode: str = "paper",
        episode_days: float = 14.0,
        use_noise: bool = True,
        missing_intervals: Mapping[int | str, Iterable[tuple[float, float]]] | None = None,
        missing_channels: Sequence[int | str] | None = None,
        missing_start_probability: float = 0.0,
        missing_continue_probability: float = 0.0,
        cost_epsilon: float = 1e-3,
        cost_overflow_slope: float = 1.0,
    ) -> None:
        super().__init__()
        if weather not in {"dry", "rain", "storm"}:
            raise ValueError("weather must be dry, rain or storm")
        if control_mode not in {"pi", "external"}:
            raise ValueError("control_mode must be 'pi' or 'external'")
        if observation_mode not in {"paper", "missing"}:
            raise ValueError("observation_mode must be 'paper' or 'missing'")
        decisions = episode_days / QUARTER_HOUR
        if not 0.0 < episode_days <= 14.0 or not np.isclose(decisions, round(decisions)):
            raise ValueError("episode_days must be in (0, 14] and a multiple of 15 minutes")
        for name, value in {
            "missing_start_probability": missing_start_probability,
            "missing_continue_probability": missing_continue_probability,
        }.items():
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1]")
        normalized_log_barrier(0.0, SNH_LIMIT, cost_epsilon, cost_overflow_slope)

        self.official_dir = Path(official_dir).resolve()
        self.initial_state_path = Path(initial_state_path).resolve()
        self.weather = weather
        self.control_mode = control_mode
        self.observation_mode = observation_mode
        self.episode_days = float(episode_days)
        self.episode_steps = int(round(decisions))
        self.use_noise = bool(use_noise)
        self.cost_epsilon = float(cost_epsilon)
        self.cost_overflow_slope = float(cost_overflow_slope)
        self.constraint_budget = None
        self.missing_start_probability = float(missing_start_probability)
        self.missing_continue_probability = float(missing_continue_probability)
        self.missing_intervals = self._normalize_intervals(missing_intervals or {})
        channels = range(len(OBSERVATION_NAMES)) if missing_channels is None else missing_channels
        self.random_missing_channels = frozenset(self._channel_index(c) for c in channels)

        self.action_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        raw_low = np.array([-1.0, -1.0, 0.0, 0.0, 0.0, 0.0, -SNH_LIMIT, -TN_LIMIT], dtype=np.float32)
        raw_high = np.array([1.0, 1.0, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf], dtype=np.float32)
        stack_low = np.tile(raw_low, (FRAME_STACK, 1))
        stack_high = np.tile(raw_high, (FRAME_STACK, 1))
        self._paper_observation_space = spaces.Box(
            stack_low, stack_high, shape=(FRAME_STACK, 8), dtype=np.float32,
        )
        if observation_mode == "paper":
            self.observation_space = self._paper_observation_space
        else:
            self.observation_space = spaces.Dict({
                "values": self._paper_observation_space,
                "valid_mask": spaces.MultiBinary((FRAME_STACK, 8)),
                "missing_age_days": spaces.Box(
                    0.0, self.episode_days, shape=(FRAME_STACK, 8), dtype=np.float32,
                ),
            })

        data = convert_compact_influent(
            self.official_dir / "influent_files" / f"{weather}influent.ascii"
        )
        self._data_in = with_endpoint(linearize_influent(data, MINUTE))
        # Only load snapshots produced by this project's own validation scripts.
        with self.initial_state_path.open("rb") as handle:
            self._initial_state = pickle.load(handle)
        self.model: OfficialBSM1CL
        self._decision_index = 0
        self._episode_return = 0.0
        self._last_valid = np.zeros(8, dtype=np.float64)
        self._missing_age = np.zeros(8, dtype=np.float64)
        self._random_missing = np.zeros(8, dtype=bool)
        self._value_history: deque[np.ndarray] = deque(maxlen=FRAME_STACK)
        self._mask_history: deque[np.ndarray] = deque(maxlen=FRAME_STACK)
        self._age_history: deque[np.ndarray] = deque(maxlen=FRAME_STACK)
        self.reset(seed=0)

    @staticmethod
    def _channel_index(channel: int | str) -> int:
        if isinstance(channel, str):
            try:
                return OBSERVATION_NAMES.index(channel)
            except ValueError as exc:
                raise ValueError(f"Unknown observation channel: {channel}") from exc
        index = int(channel)
        if not 0 <= index < len(OBSERVATION_NAMES):
            raise ValueError(f"Observation channel index out of range: {channel}")
        return index

    def _normalize_intervals(self, intervals) -> dict[int, tuple[tuple[float, float], ...]]:
        normalized = {}
        for channel, spans in intervals.items():
            index = self._channel_index(channel)
            checked = []
            for start, end in spans:
                start, end = float(start), float(end)
                if not 0.0 <= start < end <= self.episode_days + 1e-12:
                    raise ValueError("Missing intervals must satisfy 0 <= start < end <= episode_days")
                checked.append((start, end))
            normalized[index] = tuple(checked)
        return normalized

    def _make_model(self) -> OfficialBSM1CL:
        # Keep every one-minute left endpoint, including the final interval.
        return OfficialBSM1CL(
            data_in=self._data_in,
            timestep=MINUTE,
            endtime=self.episode_days - 0.5 * MINUTE,
            noise_file=self.official_dir / "influent_files" / "sensornoise.ascii",
            use_noise=self.use_noise,
            tempmodel=False,
            activate=False,
        )

    @property
    def time_day(self) -> float:
        return self._decision_index * QUARTER_HOUR

    def _influent_at(self, time_day: float) -> np.ndarray:
        index = np.where(self.model.data_time <= time_day + 1e-12)[0][-1]
        return self.model.y_in[index]

    def _raw_observation(self) -> np.ndarray:
        t = self.time_day
        influent = self._influent_at(t)
        tn_array = np.asarray(self.model.performance.advanced_quantities(
            self.model.ys_eff[None, :], components=("totalN",),
        ))
        tn = float(tn_array[0, 0])
        return np.array([
            np.sin(2 * np.pi * t), np.cos(2 * np.pi * t), influent[9],
            self.model.y_out3[9], self.model.y_out4[9], self.model.y_out5[9],
            self.model.ys_eff[9] - SNH_LIMIT, tn - TN_LIMIT,
        ], dtype=np.float64)

    @staticmethod
    def _validate_action(action) -> np.ndarray:
        value = np.asarray(action, dtype=np.float64)
        if value.shape != (4,) or not np.isfinite(value).all():
            raise ValueError("action must contain four finite values")
        return np.clip(value, -1.0, 1.0)

    @classmethod
    def map_action(cls, action) -> np.ndarray:
        """Map clipped [-1,1]^4 to KLa3/KLa4/KLa5 [0,350] and ratio [0,5]."""
        normalized = cls._validate_action(action)
        return ACTION_LOW + 0.5 * (normalized + 1.0) * (ACTION_HIGH - ACTION_LOW)

    def _missing_flags(self) -> np.ndarray:
        t = self.time_day
        explicit = np.zeros(8, dtype=bool)
        for channel, spans in self.missing_intervals.items():
            explicit[channel] = any(start <= t < end for start, end in spans)
        for channel in self.random_missing_channels:
            if self._random_missing[channel]:
                self._random_missing[channel] = bool(
                    self.np_random.random() < self.missing_continue_probability
                )
            else:
                self._random_missing[channel] = bool(
                    self.np_random.random() < self.missing_start_probability
                )
        return explicit | self._random_missing

    def _process_observation(self, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        missing = self._missing_flags()
        self._last_valid[~missing] = raw[~missing]
        self._missing_age[missing] += QUARTER_HOUR
        self._missing_age[~missing] = 0.0
        values = np.where(missing, self._last_valid, raw).copy()
        valid = (~missing).astype(np.int8)
        return values, valid, self._missing_age.copy()

    def _append_history(self, values: np.ndarray, valid: np.ndarray, ages: np.ndarray) -> None:
        self._value_history.append(values.copy())
        self._mask_history.append(valid.copy())
        self._age_history.append(ages.copy())

    def _observation(self):
        values = np.asarray(self._value_history, dtype=np.float32)
        if self.observation_mode == "paper":
            return values
        return {
            "values": values,
            "valid_mask": np.asarray(self._mask_history, dtype=np.int8),
            "missing_age_days": np.asarray(self._age_history, dtype=np.float32),
        }

    def _constraint_info(self, raw: np.ndarray) -> dict[str, Any]:
        snh = float(raw[6] + SNH_LIMIT)
        tn = float(raw[7] + TN_LIMIT)
        values = np.array([snh, tn], dtype=np.float64)
        limits = np.array([SNH_LIMIT, TN_LIMIT], dtype=np.float64)
        costs = np.array([
            normalized_log_barrier(snh, SNH_LIMIT, self.cost_epsilon, self.cost_overflow_slope),
            normalized_log_barrier(tn, TN_LIMIT, self.cost_epsilon, self.cost_overflow_slope),
        ])
        return {
            "effluent_snh": snh,
            "effluent_tn": tn,
            "constraint_limits": limits,
            "constraint_excess_normalized": (values - limits) / limits,
            "cost": costs,
            "cost_parameter_status": "PROJECT_PROVISIONAL_NOT_REPORTED_BY_PAPER",
            "constraint_budget": self.constraint_budget,
        }

    def _info(self, raw: np.ndarray, **extra) -> dict[str, Any]:
        return {
            "time_day": self.time_day,
            "decision_index": self._decision_index,
            "true_observation": raw.copy(),
            "observation_frame_order": "oldest_to_newest",
            "control_mode": self.control_mode,
            "weather": self.weather,
            **self._constraint_info(raw),
            **extra,
        }

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.model = self._make_model()
        self.model.restore_state(self._initial_state)
        self._decision_index = 0
        self._episode_return = 0.0
        self._random_missing = np.zeros(8, dtype=bool)
        self._missing_age = np.zeros(8, dtype=np.float64)
        self._value_history.clear()
        self._mask_history.clear()
        self._age_history.clear()

        # A valid initial measurement defines last-observation carry-forward.
        raw = self._raw_observation()
        self._last_valid = raw.copy()
        initial_valid = np.ones(8, dtype=np.int8)
        initial_ages = np.zeros(8, dtype=np.float64)
        for _ in range(FRAME_STACK):
            self._append_history(raw, initial_valid, initial_ages)
        info = self._info(
            raw, reset=True, episode_return=0.0,
            integration_steps=len(self.model.simtime),
            missing_mask=np.zeros(8, dtype=bool),
        )
        return self._observation(), info

    def step(self, action):
        if self._decision_index >= self.episode_steps:
            raise RuntimeError("Episode is over; call reset() before step()")
        normalized = self._validate_action(action)
        physical = self.map_action(normalized)
        start = self._decision_index * INTEGRATION_STEPS_PER_DECISION
        stop = start + INTEGRATION_STEPS_PER_DECISION
        for i in range(start, stop):
            if self.control_mode == "pi":
                self.model.step(i)
            else:
                self.model.step_external(i, physical[:3], float(physical[3]))

        if not np.isfinite(self.model.ys_eff_all[start:stop]).all():
            raise FloatingPointError("Non-finite effluent state during control interval")
        performance = self.model.perf_factors_all[start:stop]
        pe_kwh = float(np.sum(performance[:, 0]) * MINUTE)
        ae_kwh = float(np.sum(performance[:, 1]) * MINUTE)
        me_kwh = float(np.sum(performance[:, 2]) * MINUTE)
        energy_kwh = ae_kwh + pe_kwh
        reward = -energy_kwh
        self._episode_return += reward
        self._decision_index += 1

        raw = self._raw_observation()
        values, valid, ages = self._process_observation(raw)
        self._append_history(values, valid, ages)
        truncated = self._decision_index >= self.episode_steps
        applied = np.concatenate([
            np.mean(self.model.external_kla_targets_all[start:stop], axis=0),
            [np.mean(self.model.recycle_ratio_all[start:stop])],
        ])
        info = self._info(
            raw,
            normalized_action=normalized.copy(),
            physical_action=physical.copy() if self.control_mode == "external" else None,
            applied_action=applied,
            action_hold_minutes=15,
            integration_steps_per_action=INTEGRATION_STEPS_PER_DECISION,
            ae_kwh=ae_kwh, pe_kwh=pe_kwh, me_kwh=me_kwh, energy_kwh=energy_kwh,
            reward_definition="PROJECT_PHYSICAL_NEGATIVE_AE_PLUS_PE_KWH_PER_15_MINUTES",
            episode_return=self._episode_return,
            missing_mask=(valid == 0), missing_age_days=ages.copy(),
        )
        return self._observation(), float(reward), False, truncated, info

    def snapshot_state(self) -> dict[str, Any]:
        """Capture plant, observation history, missingness and RNG for exact replay."""
        return {
            "model": self.model.snapshot_state(),
            "decision_index": self._decision_index,
            "episode_return": self._episode_return,
            "last_valid": self._last_valid.copy(),
            "missing_age": self._missing_age.copy(),
            "random_missing": self._random_missing.copy(),
            "value_history": copy.deepcopy(tuple(self._value_history)),
            "mask_history": copy.deepcopy(tuple(self._mask_history)),
            "age_history": copy.deepcopy(tuple(self._age_history)),
            "rng_state": copy.deepcopy(self.np_random.bit_generator.state),
        }

    def restore_state(self, state: Mapping[str, Any]) -> None:
        """Restore a previously captured environment state at a decision boundary."""
        self.model.restore_state(state["model"])
        self._decision_index = int(state["decision_index"])
        self._episode_return = float(state["episode_return"])
        self._last_valid = state["last_valid"].copy()
        self._missing_age = state["missing_age"].copy()
        self._random_missing = state["random_missing"].copy()
        self._value_history = deque(copy.deepcopy(state["value_history"]), maxlen=FRAME_STACK)
        self._mask_history = deque(copy.deepcopy(state["mask_history"]), maxlen=FRAME_STACK)
        self._age_history = deque(copy.deepcopy(state["age_history"]), maxlen=FRAME_STACK)
        self.np_random.bit_generator.state = copy.deepcopy(state["rng_state"])

    def close(self) -> None:
        return None
