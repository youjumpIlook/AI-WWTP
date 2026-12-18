"""Project-specific reward shaping wrappers; base BSM1 reward remains unchanged."""
from __future__ import annotations

import gymnasium as gym


def linear_violation_reward(
    energy_reward: float,
    snh: float,
    tn: float,
    snh_weight: float = 100.0,
    tn_weight: float = 100.0,
) -> tuple[float, float, float]:
    """Return shaped reward and SNH/TN penalties in reward units per decision.

    Only positive normalized exceedance is penalized. Below-limit water quality
    receives no additional reward. The weights are project experimental
    parameters, not settings reported by Sobhani et al. (2026).
    """
    if snh_weight < 0.0 or tn_weight < 0.0:
        raise ValueError("Water-quality weights must be nonnegative")
    snh_excess = max(0.0, float(snh) / 4.0 - 1.0)
    tn_excess = max(0.0, float(tn) / 18.0 - 1.0)
    snh_penalty = float(snh_weight) * snh_excess
    tn_penalty = float(tn_weight) * tn_excess
    shaped = float(energy_reward) - snh_penalty - tn_penalty
    return shaped, snh_penalty, tn_penalty


class LinearViolationRewardWrapper(gym.Wrapper):
    """Apply frozen SAC reward shaping while retaining full physical auditing."""

    def __init__(self, env: gym.Env, snh_weight: float = 100.0, tn_weight: float = 100.0) -> None:
        super().__init__(env)
        if snh_weight < 0.0 or tn_weight < 0.0:
            raise ValueError("Water-quality weights must be nonnegative")
        self.snh_weight = float(snh_weight)
        self.tn_weight = float(tn_weight)
        self._shaped_episode_return = 0.0

    def reset(self, **kwargs):
        self._shaped_episode_return = 0.0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, energy_reward, terminated, truncated, info = self.env.step(action)
        reward, snh_penalty, tn_penalty = linear_violation_reward(
            energy_reward,
            info["effluent_snh"],
            info["effluent_tn"],
            self.snh_weight,
            self.tn_weight,
        )
        info["energy_reward"] = float(energy_reward)
        info["snh_violation_penalty"] = snh_penalty
        info["tn_violation_penalty"] = tn_penalty
        info["water_quality_penalty"] = snh_penalty + tn_penalty
        info["shaped_reward"] = reward
        info["reward_mode"] = "linear_positive_normalized_violation"
        info["reward_weights"] = {"SNH": self.snh_weight, "TN": self.tn_weight}
        # The base env tracks energy-only return. Keep a separate shaped total
        # instead of overwriting that physical audit field.
        self._shaped_episode_return += reward
        info["shaped_episode_return"] = self._shaped_episode_return
        return obs, float(reward), terminated, truncated, info
