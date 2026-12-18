"""Independently apply frozen E05-F sensitivity and multiseed acceptance gates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from validate_bsm1 import sha256, write_json

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "alsac_f_repair_results"


def assess_run(run_dir: Path, protocol: dict, protocol_hash: str) -> dict:
    training = json.loads((run_dir / "training_summary.json").read_text())
    evaluation = json.loads((run_dir / "evaluation" / "evaluation_summary.json").read_text())
    criteria = protocol["performance_gate_unchanged"]
    workflow = {
        "protocol_hash": training["protocol_sha256"] == protocol_hash == evaluation["protocol_sha256"],
        "training_status": training["status"] == "PASS_WORKFLOW__AWAITING_INDEPENDENT_EVALUATION",
        "training_steps": training["timesteps"] == 4096,
        "gradient_updates": training["gradient_updates"] == 3840,
        "completed_episodes": training["completed_episodes"] == 3,
        "model_replay_cost_dual_reload": all([
            training["saved_model_reload_deterministic"], training["replay_buffer_reload_verified"],
            training["cost_critic_and_dual_reload_verified"],
        ]),
        "evaluation_cases": evaluation["cases_completed"] == 3,
        "full_BSM1_scope": training["evidence_scope"] == evaluation["cases"][0]["evidence_scope"] == "FULL_BSM1_NOT_SIMPLIFIED_MODEL",
    }
    case_results = []
    for case in evaluation["cases"]:
        metrics = case["metrics"]
        checks = {
            "SNH_mean": metrics["SNH"] <= criteria["SNH_mean_max_g_per_m3"],
            "TN_mean": metrics["TN"] <= criteria["TN_mean_max_g_per_m3"],
            "SNH_violation_days": metrics["SNH_violation_days"] <= criteria["SNH_violation_days_max"],
            "TN_violation_days": metrics["TN_violation_days"] <= criteria["TN_violation_days_max"],
        }
        if case["weather"] == "dry":
            checks["discounted_cost_SNH_budget"] = case["discounted_cost_return"]["SNH"] <= criteria["dry_discounted_cost_SNH_max"]
            checks["discounted_cost_TN_budget"] = case["discounted_cost_return"]["TN"] <= criteria["dry_discounted_cost_TN_max"]
        case_results.append({
            "weather": case["weather"], "checks": checks, "pass": all(checks.values()),
            "observed": {
                "AE_plus_PE_kWh_d": metrics["AE"] + metrics["PE"], "SNH": metrics["SNH"], "TN": metrics["TN"],
                "SNH_violation_days": metrics["SNH_violation_days"], "TN_violation_days": metrics["TN_violation_days"],
                "EQI": metrics["EQI"], "OCI": metrics["OCI"], "discounted_cost_return": case["discounted_cost_return"],
            },
        })
    dry = next(case for case in case_results if case["weather"] == "dry")
    return {
        "run_dir": str(run_dir), "candidate_id": training["candidate_id"], "seed": training["seed"],
        "reward_scale": training["reward_scale"], "dual_estimator": training["dual_estimator"],
        "final_dual_variables": training["final_dual_variables"], "workflow_checks": workflow,
        "workflow_pass": all(workflow.values()), "cases": case_results,
        "dry_eligible": all(workflow.values()) and dry["pass"],
        "all_weather_pass": all(workflow.values()) and all(case["pass"] for case in case_results),
        "training_runtime_seconds": training["runtime_seconds"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=ROOT / "alsac_f_repair_protocol.json")
    parser.add_argument("--stage", choices=["sensitivity", "multiseed"], required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    protocol_hash = sha256(args.protocol)
    if args.stage == "sensitivity":
        runs = [assess_run(BASE / "F1_sensitivity" / item["id"] / "seed_42", protocol, protocol_hash) for item in protocol["candidates"]]
        eligible = [run for run in runs if run["dry_eligible"]]
        eligible.sort(key=lambda run: (
            next(case for case in run["cases"] if case["weather"] == "dry")["observed"]["AE_plus_PE_kWh_d"],
            next(case for case in run["cases"] if case["weather"] == "dry")["observed"]["TN_violation_days"],
            run["candidate_id"],
        ))
        selected = eligible[0]["candidate_id"] if eligible else None
        status = "PASS_SENSITIVITY__MULTISEED_AUTHORIZED" if selected else "FAIL_SENSITIVITY__NO_MULTISEED_NO_E06"
        write_json(BASE / "sensitivity_summary.json", {
            "experiment": "E05_F_sensitivity_independent_acceptance", "status": status,
            "protocol_sha256": protocol_hash, "selection_uses_only": "dry",
            "runs": runs, "eligible_candidates": [run["candidate_id"] for run in eligible],
            "selected_candidate": selected, "acceptance_thresholds_changed": False,
            "multiseed_authorized": bool(selected), "E06_started": False,
        })
        write_json(BASE / "selected_candidate.json", {"candidate_id": selected, "status": status})
        print(json.dumps({"status": status, "selected": selected, "eligible": [run["candidate_id"] for run in eligible]}, indent=2))
        return

    selected_info = json.loads((BASE / "selected_candidate.json").read_text())
    candidate = selected_info["candidate_id"]
    if not candidate:
        raise ValueError("No eligible candidate; multiseed is forbidden")
    runs = []
    for seed in protocol["multiseed_verification"]["seeds"]:
        path = BASE / "F1_sensitivity" / candidate / "seed_42" if seed == 42 else BASE / "F2_multiseed" / candidate / f"seed_{seed}"
        runs.append(assess_run(path, protocol, protocol_hash))
    quality_pass = len(runs) == 3 and all(run["all_weather_pass"] for run in runs)
    statistics = []
    for weather in ["dry", "rain", "storm"]:
        for metric in ["AE_plus_PE_kWh_d", "SNH", "TN", "SNH_violation_days", "TN_violation_days", "EQI", "OCI"]:
            values = np.array([next(case for case in run["cases"] if case["weather"] == weather)["observed"][metric] for run in runs])
            statistics.append({
                "weather": weather, "metric": metric, "values": values.tolist(),
                "mean": float(values.mean()), "sample_std": float(values.std(ddof=1)),
                "max": float(values.max()),
            })
    status = "PASS_MULTISEED__BASELINE_ACCEPTED__E06_AUTHORIZED" if quality_pass else "FAIL_MULTISEED__BASELINE_REJECTED__NO_E06"
    write_json(BASE / "multiseed_acceptance.json", {
        "experiment": "E05_F_multiseed_independent_acceptance", "status": status,
        "protocol_sha256": protocol_hash, "selected_candidate": candidate,
        "selection_was_dry_only": True, "seeds": [42, 43, 44], "runs": runs,
        "statistics": statistics, "all_individual_runs_pass": quality_pass,
        "baseline_accepted": quality_pass, "acceptance_thresholds_changed": False,
        "E06_authorized": quality_pass, "E06_started": False,
        "scope_limit": "Qualified only for the frozen short-run full-BSM1 protocol and seeds; not a real-plant safety certificate or convergence proof",
    })
    print(json.dumps({"status": status, "candidate": candidate, "all_runs_pass": quality_pass}, indent=2))


if __name__ == "__main__":
    main()
