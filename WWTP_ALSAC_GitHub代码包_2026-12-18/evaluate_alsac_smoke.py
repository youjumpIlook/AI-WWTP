"""Evaluate initial and short-trained E05 AL-SAC on all official weather cases."""
from __future__ import annotations

import argparse
import csv
import importlib.metadata as md
import json
import os
import time
from pathlib import Path

import gymnasium
import numpy as np
import torch

from alsac import ALSAC
from bsm1_gym_env import BSM1GymEnv
from validate_bsm1 import DEFAULT_OFFICIAL, sha256, write_json
from validate_pi_dynamic import closed_loop_metrics, export_series

ROOT = Path(__file__).resolve().parent
EVAL_INITIAL = ROOT / "pi_dynamic_validation_results" / "dry_initial_state.pkl"
KEY_METRICS = ["SNH", "TN", "SNH95", "TN95", "SNH_violation_days", "TN_violation_days", "EQI", "AE", "PE", "OCI"]


def evaluate(agent: ALSAC, label: str, weather: str, official: Path, out: Path, protocol: dict) -> dict:
    started = time.perf_counter()
    cost = protocol["cost"]
    budgets = np.asarray(protocol["constraint_budget"]["values"], dtype=np.float64)
    env = BSM1GymEnv(
        official_dir=official, initial_state_path=EVAL_INITIAL, weather=weather,
        control_mode="external", observation_mode="paper", episode_days=14.0,
        use_noise=True, cost_epsilon=cost["epsilon"], cost_overflow_slope=cost["overflow_slope"],
    )
    env.constraint_budget = budgets.copy()
    obs, _ = env.reset(seed=202600 + len(label) + len(weather))
    decision_rows, costs = [], []
    for decision in range(env.episode_steps):
        action, _ = agent.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        current_cost = np.asarray(info["cost"], dtype=np.float64)
        costs.append(current_cost)
        decision_rows.append([
            decision, info["time_day"], *np.asarray(action), *info["physical_action"],
            reward, info["effluent_snh"], info["effluent_tn"], *current_cost,
        ])
    if terminated or not truncated:
        raise AssertionError("Evaluation episode did not finish at the 14-day time limit")
    costs = np.asarray(costs)
    discounts = cost["gamma_c"] ** np.arange(len(costs), dtype=np.float64)
    discounted_returns = np.sum(costs * discounts[:, None], axis=0)
    metrics, diagnostics, indices, series = closed_loop_metrics(env.model, 7.0)
    export_series(out / f"{label}_{weather}_evaluation_timeseries.csv", env.model, indices, series)
    with (out / f"{label}_{weather}_decisions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "decision", "time_day", "normalized_KLa3", "normalized_KLa4", "normalized_KLa5",
            "normalized_recycle", "KLa3_target", "KLa4_target", "KLa5_target", "recycle_ratio",
            "energy_reward_negative_kWh", "SNH", "TN", "cost_SNH", "cost_TN",
        ])
        writer.writerows(decision_rows)
    reference = json.loads((ROOT / "pi_dynamic_validation_results" / f"{weather}_summary.json").read_text())["metrics"]
    return {
        "case": f"{label}_{weather}", "policy": label, "weather": weather,
        "status": "COMPLETE__FROZEN_ACCEPTANCE_APPLIED_SEPARATELY",
        "decisions": env._decision_index, "integration_steps": len(env.model.simtime),
        "evaluation_samples": len(indices),
        "initialization": "shared 14-day dry-weather noisy initialization",
        "metrics": metrics, "controller_and_inventory_diagnostics": diagnostics,
        "commanded_action_means_full_episode": {
            "KLa3": float(np.mean(env.model.external_kla_targets_all[:, 0])),
            "KLa4": float(np.mean(env.model.external_kla_targets_all[:, 1])),
            "KLa5": float(np.mean(env.model.external_kla_targets_all[:, 2])),
            "recycle_ratio": float(np.mean(env.model.recycle_ratio_all)),
        },
        "episode_return_negative_kWh": float(info["episode_return"]),
        "discounted_cost_return": {"SNH": float(discounted_returns[0]), "TN": float(discounted_returns[1])},
        "constraint_budget": {"SNH": float(budgets[0]), "TN": float(budgets[1])},
        "discounted_budget_satisfied": {
            "SNH": bool(discounted_returns[0] <= budgets[0]),
            "TN": bool(discounted_returns[1] <= budgets[1]),
        },
        "delta_vs_PI": {name: float(metrics[name] - reference[name]) for name in KEY_METRICS},
        "PI_metrics": {name: float(reference[name]) for name in KEY_METRICS},
        "runtime_seconds": time.perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=ROOT / "alsac_protocol.json")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "alsac_smoke_results")
    parser.add_argument("--official-dir", type=Path, default=DEFAULT_OFFICIAL)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    protocol_hash = sha256(args.protocol)
    training = json.loads((args.run_dir / "training_summary.json").read_text())
    if training["protocol_sha256"] != protocol_hash:
        raise ValueError("Training and evaluation protocol hashes differ")
    out = (args.output_dir or args.run_dir / "evaluation").resolve()
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    started = time.perf_counter()
    models = {
        "initial": ALSAC.load(args.run_dir / "alsac_initial.zip", device="cpu"),
        "short": ALSAC.load(args.run_dir / "alsac_short.zip", device="cpu"),
    }
    summaries = []
    for label, agent in models.items():
        for weather in protocol["evaluation"]["weather"]:
            print(json.dumps({"status": "RUN", "policy": label, "weather": weather}), flush=True)
            summary = evaluate(agent, label, weather, args.official_dir.resolve(), out, protocol)
            summaries.append(summary)
            write_json(out / f"{label}_{weather}_summary.json", summary)
            print(json.dumps({
                "status": "COMPLETE", "policy": label, "weather": weather,
                "AE_plus_PE": summary["metrics"]["AE"] + summary["metrics"]["PE"],
                "SNH": summary["metrics"]["SNH"], "TN": summary["metrics"]["TN"],
                "SNH_violation_days": summary["metrics"]["SNH_violation_days"],
                "TN_violation_days": summary["metrics"]["TN_violation_days"],
                "discounted_cost": summary["discounted_cost_return"],
            }), flush=True)
    rows = []
    by_case = {item["case"]: item for item in summaries}
    for weather in protocol["evaluation"]["weather"]:
        initial, short = by_case[f"initial_{weather}"], by_case[f"short_{weather}"]
        for metric in KEY_METRICS + ["episode_return_negative_kWh"]:
            initial_value = initial["metrics"].get(metric, initial.get(metric))
            short_value = short["metrics"].get(metric, short.get(metric))
            rows.append({
                "weather": weather, "metric": metric, "initial": initial_value, "short": short_value,
                "short_minus_initial": short_value - initial_value,
                "PI": initial["PI_metrics"].get(metric),
                "short_minus_PI": short_value - initial["PI_metrics"][metric] if metric in initial["PI_metrics"] else None,
            })
    with (out / "initial_short_comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(out / "evaluation_summary.json", {
        "experiment": "E05_AL_SAC_smoke_v1_independent_weather_evaluation",
        "protocol": str(args.protocol.resolve()), "protocol_sha256": protocol_hash,
        "status": "COMPLETE__NOT_BASELINE_ACCEPTED",
        "policies": ["initial", "short"], "weather": protocol["evaluation"]["weather"],
        "cases_completed": len(summaries), "decisions_per_case": 1344,
        "evaluation_samples_per_case": 672, "training_steps": training["timesteps"],
        "comparison": "Same saved models, shared dry initialization and deterministic actions per weather",
        "quality_acceptance": "TO_BE_APPLIED_FROM_FROZEN_PROTOCOL_BY_validate_alsac_smoke.py",
        "cases": summaries,
        "package_versions": {
            **{name: md.version(name) for name in ["stable_baselines3", "bsm2-python", "scipy", "numba"]},
            "gymnasium": gymnasium.__version__, "numpy": np.__version__,
        },
        "torch": torch.__version__, "runtime_seconds": time.perf_counter() - started,
        "code_sha256": sha256(ROOT / "evaluate_alsac_smoke.py"),
        "formal_multiseed_training": False,
    })
    print(json.dumps({"status": "COMPLETE", "cases": len(summaries)}), flush=True)


if __name__ == "__main__":
    main()
