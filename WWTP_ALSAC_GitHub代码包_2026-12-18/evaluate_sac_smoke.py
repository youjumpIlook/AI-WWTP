"""Evaluate initial and short-trained SAC on all official dynamic weather cases."""
from __future__ import annotations

import argparse
import csv
import importlib.metadata as md
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import gymnasium
from stable_baselines3 import SAC

from bsm1_gym_env import BSM1GymEnv
from reward_wrappers import LinearViolationRewardWrapper
from validate_bsm1 import DEFAULT_OFFICIAL, sha256, write_json
from validate_pi_dynamic import closed_loop_metrics, export_series

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "sac_smoke_results" / "evaluation"
EVAL_INITIAL = ROOT / "pi_dynamic_validation_results" / "dry_initial_state.pkl"
KEY_METRICS = [
    "SNH", "TN", "SNH95", "TN95", "SNH_violation_days", "TN_violation_days",
    "EQI", "AE", "PE", "OCI",
]


def evaluate(
    agent: SAC,
    label: str,
    weather: str,
    official: Path,
    out: Path,
    reward_mode: str = "energy",
    snh_weight: float = 100.0,
    tn_weight: float = 100.0,
) -> dict:
    started = time.perf_counter()
    env = BSM1GymEnv(
        official_dir=official,
        initial_state_path=EVAL_INITIAL,
        weather=weather,
        control_mode="external",
        observation_mode="paper",
        episode_days=14.0,
        use_noise=True,
    )
    if reward_mode == "linear_violation":
        env = LinearViolationRewardWrapper(env, snh_weight, tn_weight)
    obs, _ = env.reset(seed=202600 + len(label) + len(weather))
    decision_rows = []
    for decision in range(env.unwrapped.episode_steps):
        action, _ = agent.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        decision_rows.append([
            decision, info["time_day"], *np.asarray(action), *info["physical_action"],
            info.get("energy_reward", reward), info.get("water_quality_penalty", 0.0),
            reward, info["effluent_snh"], info["effluent_tn"],
        ])
    if terminated or not truncated:
        raise AssertionError("Evaluation episode did not finish at the 14-day time limit")
    metrics, diagnostics, indices, series = closed_loop_metrics(env.unwrapped.model, 7.0)
    export_series(out / f"{label}_{weather}_evaluation_timeseries.csv", env.unwrapped.model, indices, series)
    with (out / f"{label}_{weather}_decisions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "decision", "time_day", "normalized_KLa3", "normalized_KLa4",
            "normalized_KLa5", "normalized_recycle", "KLa3_target", "KLa4_target",
            "KLa5_target", "recycle_ratio", "energy_reward_negative_kWh",
            "water_quality_penalty", "returned_reward", "SNH", "TN",
        ])
        writer.writerows(decision_rows)

    reference = json.loads(
        (ROOT / "pi_dynamic_validation_results" / f"{weather}_summary.json").read_text(encoding="utf-8")
    )["metrics"]
    return {
        "case": f"{label}_{weather}",
        "policy": label,
        "weather": weather,
        "reward_mode": reward_mode,
        "status": "COMPLETE__NOT_BASELINE_ACCEPTANCE",
        "decisions": env.unwrapped._decision_index,
        "integration_steps": len(env.unwrapped.model.simtime),
        "evaluation_samples": len(indices),
        "initialization": "shared 14-day dry-weather noisy initialization",
        "metrics": metrics,
        "controller_and_inventory_diagnostics": diagnostics,
        "commanded_action_means_full_episode": {
            "KLa3": float(np.mean(env.unwrapped.model.external_kla_targets_all[:, 0])),
            "KLa4": float(np.mean(env.unwrapped.model.external_kla_targets_all[:, 1])),
            "KLa5": float(np.mean(env.unwrapped.model.external_kla_targets_all[:, 2])),
            "recycle_ratio": float(np.mean(env.unwrapped.model.recycle_ratio_all)),
        },
        "episode_return_negative_kWh": float(info["episode_return"]),
        "episode_shaped_return": float(info.get("shaped_episode_return", info["episode_return"])),
        "delta_vs_PI": {name: float(metrics[name] - reference[name]) for name in KEY_METRICS},
        "PI_metrics": {name: float(reference[name]) for name in KEY_METRICS},
        "quality_acceptance": (
            "TO_BE_APPLIED_FROM_FROZEN_PROTOCOL_BY_validate_shaped_sac_smoke.py"
            if reward_mode == "linear_violation" else
            "NOT_ASSESSED__thresholds_for_a_trained_baseline_are_not_yet_frozen"
        ),
        "runtime_seconds": time.perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=ROOT / "sac_smoke_results")
    parser.add_argument("--official-dir", type=Path, default=DEFAULT_OFFICIAL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--reward-mode", choices=["energy", "linear_violation"], default="energy")
    parser.add_argument("--snh-weight", type=float, default=100.0)
    parser.add_argument("--tn-weight", type=float, default=100.0)
    parser.add_argument("--baseline-protocol", type=Path)
    args = parser.parse_args()
    protocol = None
    if args.reward_mode == "linear_violation":
        if args.baseline_protocol is None:
            raise ValueError("Shaped evaluation requires the frozen --baseline-protocol")
        protocol = json.loads(args.baseline_protocol.read_text(encoding="utf-8"))
        if protocol["reward"]["SNH_weight"] != args.snh_weight or protocol["reward"]["TN_weight"] != args.tn_weight:
            raise ValueError("Evaluation weights differ from the frozen protocol")
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    started = time.perf_counter()
    models = {
        "initial": SAC.load(args.run_dir / "sac_initial.zip", device="cpu"),
        "short": SAC.load(args.run_dir / "sac_short.zip", device="cpu"),
    }
    summaries = []
    for label, agent in models.items():
        for weather in ["dry", "rain", "storm"]:
            print(json.dumps({"status": "RUN", "policy": label, "weather": weather}), flush=True)
            summary = evaluate(
                agent, label, weather, args.official_dir.resolve(), out,
                args.reward_mode, args.snh_weight, args.tn_weight,
            )
            summaries.append(summary)
            write_json(out / f"{label}_{weather}_summary.json", summary)
            print(json.dumps({
                "status": "COMPLETE", "policy": label, "weather": weather,
                "AE_plus_PE": summary["metrics"]["AE"] + summary["metrics"]["PE"],
                "SNH": summary["metrics"]["SNH"], "TN": summary["metrics"]["TN"],
                "SNH_violation_days": summary["metrics"]["SNH_violation_days"],
                "TN_violation_days": summary["metrics"]["TN_violation_days"],
            }), flush=True)

    rows = []
    by_case = {item["case"]: item for item in summaries}
    for weather in ["dry", "rain", "storm"]:
        initial = by_case[f"initial_{weather}"]
        short = by_case[f"short_{weather}"]
        for metric in KEY_METRICS + ["episode_return_negative_kWh"]:
            initial_value = initial["metrics"].get(metric, initial.get(metric))
            short_value = short["metrics"].get(metric, short.get(metric))
            rows.append({
                "weather": weather, "metric": metric,
                "initial": initial_value, "short": short_value,
                "short_minus_initial": short_value - initial_value,
                "PI": initial["PI_metrics"].get(metric),
                "short_minus_PI": short_value - initial["PI_metrics"][metric] if metric in initial["PI_metrics"] else None,
            })
    with (out / "initial_short_comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(out / "evaluation_summary.json", {
        "experiment": "E04_SAC_smoke_independent_weather_evaluation" if args.reward_mode == "energy" else "E04_SAC_linear_violation_smoke_v1_evaluation",
        "reward_mode": args.reward_mode,
        "baseline_protocol": str(args.baseline_protocol.resolve()) if args.baseline_protocol else None,
        "baseline_protocol_sha256": sha256(args.baseline_protocol) if args.baseline_protocol else None,
        "status": "COMPLETE__NOT_BASELINE_ACCEPTED",
        "policies": ["initial", "short"],
        "weather": ["dry", "rain", "storm"],
        "cases_completed": len(summaries),
        "decisions_per_case": 1344,
        "evaluation_samples_per_case": 672,
        "training_steps": json.loads((args.run_dir / "training_summary.json").read_text())["timesteps"],
        "comparison": "Same saved models, same dry initialization and deterministic actions for each weather",
        "quality_acceptance": (
            "TO_BE_APPLIED_FROM_FROZEN_PROTOCOL_BY_validate_shaped_sac_smoke.py"
            if args.reward_mode == "linear_violation" else
            "NOT_ASSESSED__smoke workflow only; do not claim a qualified SAC baseline"
        ),
        "cases": summaries,
        "package_versions": {
            **{
                name: md.version(name)
                for name in ["stable_baselines3", "bsm2-python", "scipy", "numba"]
            },
            "gymnasium": gymnasium.__version__,
            "numpy": np.__version__,
        },
        "torch": torch.__version__,
        "runtime_seconds": time.perf_counter() - started,
        "code_sha256": sha256(ROOT / "evaluate_sac_smoke.py"),
        "formal_multiseed_training": False,
    })
    print(json.dumps({"status": "COMPLETE", "cases": len(summaries), "quality_acceptance": "NOT_ASSESSED"}), flush=True)


if __name__ == "__main__":
    main()
