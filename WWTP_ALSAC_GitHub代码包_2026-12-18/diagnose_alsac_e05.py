"""E05-F0: diagnose reward/cost critics and dual-state distribution mismatch on full BSM1."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch as th

from alsac import ALSAC
from bsm1_gym_env import BSM1GymEnv
from validate_bsm1 import DEFAULT_OFFICIAL, sha256, write_json

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "alsac_smoke_results"
OUT = ROOT / "alsac_f_repair_results" / "F0_diagnostics"


def remaining_returns(costs: np.ndarray, gamma: float) -> np.ndarray:
    result = np.zeros_like(costs, dtype=np.float64)
    running = np.zeros(costs.shape[1], dtype=np.float64)
    for index in range(len(costs) - 1, -1, -1):
        running = costs[index] + gamma * running
        result[index] = running
    return result


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    agent = ALSAC.load(RUN / "alsac_short.zip", device="cpu")
    env = BSM1GymEnv(
        official_dir=DEFAULT_OFFICIAL,
        initial_state_path=ROOT / "pi_dynamic_validation_results" / "dry_initial_state.pkl",
        weather="dry", control_mode="external", observation_mode="paper",
        episode_days=14.0, use_noise=True, cost_epsilon=0.001, cost_overflow_slope=1.0,
    )
    obs, _ = env.reset(seed=202605)
    rows = []
    with th.no_grad():
        for decision in range(env.episode_steps):
            action, _ = agent.predict(obs, deterministic=True)
            obs_tensor = agent.policy.obs_to_tensor(obs[None, ...])[0]
            action_tensor = th.as_tensor(action[None, ...], dtype=th.float32, device=agent.device)
            reward_q = th.cat(agent.critic(obs_tensor, action_tensor), dim=1).min(dim=1).values.item()
            cost_q = np.array([
                critic(obs_tensor, action_tensor)[0].item() for critic in agent.cost_critics
            ])
            obs, reward, terminated, truncated, info = env.step(action)
            rows.append({
                "decision": decision, "time_day": info["time_day"], "reward_negative_kWh": reward,
                "reward_q_min_deterministic_action": reward_q,
                "cost_q_SNH_first_online": cost_q[0], "cost_q_TN_first_online": cost_q[1],
                "dual_SNH": agent.dual_variables[0], "dual_TN": agent.dual_variables[1],
                "lagrangian_cost_penalty": float(np.dot(agent.dual_variables, cost_q)),
                "SNH": info["effluent_snh"], "TN": info["effluent_tn"],
                "cost_SNH": info["cost"][0], "cost_TN": info["cost"][1],
                **{f"normalized_action_{i}": float(value) for i, value in enumerate(action)},
                **{f"physical_action_{i}": float(value) for i, value in enumerate(info["physical_action"])},
            })
    frame = pd.DataFrame(rows)
    costs = frame[["cost_SNH", "cost_TN"]].to_numpy()
    remaining = remaining_returns(costs, 0.90)
    frame["actual_remaining_return_SNH"] = remaining[:, 0]
    frame["actual_remaining_return_TN"] = remaining[:, 1]
    frame["cost_q_error_SNH"] = frame["cost_q_SNH_first_online"] - remaining[:, 0]
    frame["cost_q_error_TN"] = frame["cost_q_TN_first_online"] - remaining[:, 1]
    frame.to_csv(OUT / "e05_short_dry_critic_trajectory.csv", index=False)

    pi = pd.read_csv(ROOT / "gym_validation_results" / "pi_equivalence_decisions.csv")
    pi_remaining = remaining_returns(pi[["cost_SNH", "cost_TN"]].to_numpy(), 0.90)
    segments = {}
    for name, part in {
        "first_20": frame.iloc[:20], "first_256": frame.iloc[:256],
        "evaluation_window": frame.iloc[672:], "full_episode": frame,
    }.items():
        segments[name] = {
            key: float(part[key].mean()) for key in [
                "reward_negative_kWh", "reward_q_min_deterministic_action",
                "cost_q_SNH_first_online", "cost_q_TN_first_online", "lagrangian_cost_penalty",
                "SNH", "TN", "actual_remaining_return_SNH", "actual_remaining_return_TN",
                "cost_q_error_SNH", "cost_q_error_TN", "physical_action_0", "physical_action_1",
                "physical_action_2", "physical_action_3",
            ]
        }
    progress = json.loads((RUN / "training_progress.json").read_text())
    dual = np.asarray([row["dual_variables"] for row in progress])
    timesteps = np.asarray([row["timesteps"] for row in progress])
    slopes = np.polyfit(timesteps, dual, 1)[0].tolist() if len(timesteps) > 1 else [None, None]
    result = {
        "experiment": "E05_F0_full_BSM1_critic_and_dual_diagnostic",
        "evidence_scope": "FULL_BSM1__existing_E05_model_replayed_on_dry_initialization__NO_NEW_TRAINING",
        "source_protocol_sha256": sha256(RUN.parent / "alsac_protocol.json"),
        "source_training_summary_sha256": sha256(RUN / "training_summary.json"),
        "reward_scale": {
            "mean_absolute_interval_reward_full_episode": float(np.abs(frame.reward_negative_kWh).mean()),
            "mean_episode_return_last_three_training_episodes": progress[-1]["mean_episode_return_negative_kWh"],
            "note": "Reward uses physical negative AE+PE kWh per 15 minutes. Reward Q is compared directly with cost Q and lambda-weighted cost in the segment table; no scale conversion is hidden.",
        },
        "segments": segments,
        "dual_estimator_distribution_mismatch": {
            "budget_definition": "Discounted cost return from the episode-initial state",
            "E05_dual_estimator": "Mean cost Q over randomly sampled replay states and replay actions",
            "PI_initial_discounted_return": pi_remaining[0].tolist(),
            "PI_mean_remaining_return_over_all_decision_states": pi_remaining.mean(axis=0).tolist(),
            "PI_median_remaining_return": np.median(pi_remaining, axis=0).tolist(),
            "E05_final_replay_cost_q_mean": progress[-1]["logger"]["train/cost_q_mean"],
            "frozen_budget": agent.cost_budgets.tolist(),
            "diagnosis": "The compared state distributions differ. A low initial-state budget can coexist with much larger replay-state Q estimates, causing persistent positive dual increments even when the policy later collapses.",
        },
        "dual_convergence": {
            "progress_timesteps": timesteps.tolist(), "dual_variables": dual.tolist(),
            "least_squares_dual_slope_per_environment_step": slopes,
            "final_dual_variables": agent.dual_variables.tolist(),
            "plateau_observed": False,
        },
        "training_convergence": {
            "completed_full_episodes": 3,
            "final_logged_actor_loss": progress[-1]["logger"].get("train/actor_loss"),
            "final_logged_reward_critic_loss": progress[-1]["logger"].get("train/critic_loss"),
            "final_logged_cost_critic_loss": progress[-1]["logger"].get("train/cost_critic_loss"),
            "note": "Three episodes and increasing actor/critic losses do not establish convergence. The large multiplier is not evidence of constraint satisfaction.",
        },
        "interpretation_limits": [
            "Critic Q values use the deterministic evaluation action while realized remaining returns are one deterministic trajectory; their difference is diagnostic, not a standalone Bellman-error estimator.",
            "The replay-state/initial-state mismatch is measured on PI and E05 diagnostics and motivates a prespecified repair; it is not a claim that the original paper's estimator is universally invalid.",
            "All trajectories in this diagnostic come from the full BSM1 simulator, not a simplified virtual model.",
        ],
    }
    write_json(OUT / "e05_failure_mechanism_detailed.json", result)
    print(json.dumps({"status": "COMPLETE", "segments": segments, "dual_mismatch": result["dual_estimator_distribution_mismatch"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
