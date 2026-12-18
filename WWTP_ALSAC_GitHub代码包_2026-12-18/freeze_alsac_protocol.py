"""Freeze the E05 AL-SAC protocol from the pre-existing dry PI calibration replay."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from validate_bsm1 import sha256, write_json

ROOT = Path(__file__).resolve().parent
DEFAULT_CALIBRATION = ROOT / "gym_validation_results" / "pi_equivalence_decisions.csv"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--output", type=Path, default=ROOT / "alsac_protocol.json")
    parser.add_argument("--calibration-output", type=Path, default=ROOT / "alsac_budget_calibration.csv")
    args = parser.parse_args()
    calibration = args.calibration.resolve()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite frozen protocol: {args.output}")
    with calibration.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1344:
        raise ValueError(f"Expected 1344 PI decisions, got {len(rows)}")
    costs = np.asarray([[float(row["cost_SNH"]), float(row["cost_TN"])] for row in rows])
    if not np.isfinite(costs).all() or (costs < 0).any():
        raise ValueError("Calibration costs must be finite and non-negative")
    gamma_c = 0.90
    discounts = gamma_c ** np.arange(len(rows), dtype=np.float64)
    budgets = np.sum(costs * discounts[:, None], axis=0)
    with args.calibration_output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "decision", "time_day", "discount", "cost_SNH", "cost_TN",
            "discounted_cost_SNH", "discounted_cost_TN",
        ])
        for index, row in enumerate(rows):
            writer.writerow([
                index, row["time_day"], discounts[index], costs[index, 0], costs[index, 1],
                discounts[index] * costs[index, 0], discounts[index] * costs[index, 1],
            ])
    protocol = {
        "protocol": "E05_AL_SAC_smoke_v1",
        "status": "FROZEN_BEFORE_AL_SAC_TRAINING",
        "frozen_date": "2026-12-16",
        "purpose": "Single-seed algorithm and feasibility smoke experiment; not a formal multiseed baseline",
        "paper_source": {
            "citation": "Sobhani et al. (2026), Constraint-aware reinforcement learning for energy-efficient and regulation-compliant wastewater treatment",
            "doi": "10.1016/j.eswa.2026.132705",
            "verified": ["twin cost critics", "max target cost Q", "Lagrangian actor", "nonnegative dual projection", "actor/critic/dual learning rate 0.001", "batch size 128", "hidden [256,256] ReLU", "cost discount 0.90"],
            "not_reported": ["numerical constraint budgets", "epsilon and overflow slope", "total training steps", "exact reward scaling", "initial dual values", "twin-online-critic reduction in actor and dual updates"],
        },
        "cost": {
            "variables": ["SNH", "TN"],
            "limits_g_per_m3": [4.0, 18.0],
            "formula": "c=-log(max(epsilon,(L-x)/L)) if x<L; otherwise c=-log(epsilon)+overflow_slope*(x-L)/L",
            "epsilon": 0.001,
            "overflow_slope": 1.0,
            "gamma_c": gamma_c,
            "status": "PROJECT_FROZEN_CHOICES_NOT_PAPER_REPORTED_VALUES",
        },
        "constraint_budget": {
            "names": ["d_SNH", "d_TN"],
            "values": budgets.tolist(),
            "calibration_file": str(calibration),
            "calibration_sha256": sha256(calibration),
            "calibration_policy": "Official dynamic PI, complete 14-day dry episode replayed through Gymnasium",
            "calibration_rows": len(rows),
            "formula": "d_i=sum_{t=0}^{1343} gamma_c^t*c_{i,t}",
            "discount_origin": "decision 0 at day 0",
            "normalization": "none; raw discounted return, not divided by (1-gamma_c)",
            "margin_multiplier": 1.0,
            "change_rule": "No changes after AL-SAC results are observed. A different budget requires a new named experiment.",
        },
        "algorithm": {
            "implementation": "Project ALSAC extending Stable-Baselines3 SAC 2.3.0",
            "n_costs": 2,
            "reward_critics": 2,
            "cost_critics_per_constraint": 2,
            "cost_target": "c_i+(1-done)*gamma_c*max_j Qc_target_ij(next_obs,next_action)",
            "actor_loss": "mean(alpha*log_prob-min_j Qr_j+sum_i lambda_i*Qc_i_first_online)",
            "dual_update": "lambda_i=max(0,lambda_i+dual_lr*(mean_batch(Qc_i_first_online(obs,replay_action))-d_i))",
            "online_cost_critic_reduction": "first online critic; project-explicit choice because paper notation does not disambiguate actor/dual twin reduction",
            "dual_initial": [0.0, 0.0],
            "dual_upper_bound": None,
            "timeout_semantics": "Time-limit truncation does not bootstrap-mask reward or cost targets",
        },
        "training": {
            "seed": 42,
            "timesteps": 4096,
            "weather": "dry",
            "initialization": "pi_dynamic_validation_results/constant_warmup_state.pkl",
            "learning_rate": 0.001,
            "dual_learning_rate": 0.001,
            "batch_size": 128,
            "network": [256, 256],
            "activation": "ReLU",
            "gamma": 0.99,
            "gamma_c": gamma_c,
            "buffer_size": 50000,
            "learning_starts": 256,
            "train_freq": 1,
            "gradient_steps": 1,
            "tau": 0.005,
            "ent_coef": "auto",
            "target_entropy": "auto",
            "device": "cpu",
            "formal_multiseed": False,
        },
        "evaluation": {
            "policies": ["initial", "short"],
            "weather": ["dry", "rain", "storm"],
            "initialization": "pi_dynamic_validation_results/dry_initial_state.pkl",
            "episode_days": 14,
            "decision_interval_minutes": 15,
            "evaluation_window_days": [7, 14],
            "evaluation_samples_per_case": 672,
            "policy_action": "deterministic",
            "selection_rule": "Rain and storm are held out from training and cannot alter this protocol after results are seen",
        },
        "workflow_requirements": {
            "pretraining_regression_tests": 21,
            "algorithm_unit_tests_minimum": 6,
            "training_steps": 4096,
            "gradient_updates": 3840,
            "completed_full_episodes": 3,
            "model_save_and_deterministic_reload": True,
            "cost_critic_and_dual_reload": True,
            "replay_save_and_reload_transitions": 4096,
            "completed_evaluation_cases": 6,
            "all_reported_metrics_finite": True,
        },
        "short_policy_smoke_performance_gate": {
            "scope": "Every short-policy dry/rain/storm case must pass all physical criteria; dry also must satisfy both calibrated discounted-cost budgets",
            "criteria": {
                "SNH_mean_max_g_per_m3": 4.0,
                "TN_mean_max_g_per_m3": 18.0,
                "SNH_violation_days_max": 2.0,
                "TN_violation_days_max": 2.0,
                "dry_discounted_cost_SNH_max": float(budgets[0]),
                "dry_discounted_cost_TN_max": float(budgets[1]),
            },
            "wet_weather_budget_role": "Diagnostic only because budgets are calibrated on dry PI, not separately on rain/storm",
            "energy_gate": "No energy improvement requirement at this smoke stage; AE+PE and OCI are reported against PI without hiding regressions",
            "pass_meaning": "Eligible for a separately frozen expanded pilot; not automatic baseline acceptance or multiseed authorization",
            "fail_meaning": "Report failure and do not retune budgets, barrier parameters, or dual settings in place",
        },
        "historical_results_immutable": {
            "energy_only_SAC": "Rejected for full-window water-quality collapse",
            "linear_violation_SAC_v1": "Workflow passed but TN feasibility failed in all weather; not a qualified baseline",
        },
    }
    write_json(args.output, protocol)
    print(json.dumps({
        "status": protocol["status"], "protocol": str(args.output),
        "protocol_sha256": sha256(args.output), "d_SNH": budgets[0], "d_TN": budgets[1],
        "calibration_sha256": sha256(calibration),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
