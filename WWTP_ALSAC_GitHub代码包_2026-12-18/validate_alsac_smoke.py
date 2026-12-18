"""Apply the frozen E05 workflow and performance gates without retuning."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from validate_bsm1 import sha256, write_json

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=ROOT / "alsac_protocol.json")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "alsac_smoke_results")
    parser.add_argument("--evaluation-dir", type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    eval_dir = (args.evaluation_dir or run_dir / "evaluation").resolve()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    training = json.loads((run_dir / "training_summary.json").read_text())
    config = json.loads((run_dir / "training_config.json").read_text())
    evaluation = json.loads((eval_dir / "evaluation_summary.json").read_text())
    protocol_hash = sha256(args.protocol)
    expected = protocol["workflow_requirements"]
    algorithm_test_log = (ROOT / "alsac_algorithm_tests.txt").read_text(encoding="utf-8")
    regression_test_log = (ROOT / "alsac_pretraining_regression_tests.txt").read_text(encoding="utf-8")
    workflow_checks = {
        "protocol_remains_frozen": protocol["status"] == "FROZEN_BEFORE_AL_SAC_TRAINING",
        "protocol_hash_matches_training": config["protocol_sha256"] == protocol_hash,
        "protocol_hash_matches_evaluation": evaluation["protocol_sha256"] == protocol_hash,
        "algorithm_tests_pass": "Ran 7 tests" in algorithm_test_log and "OK" in algorithm_test_log,
        "existing_21_regressions_pass": "Ran 21 tests" in regression_test_log and "OK" in regression_test_log,
        "training_steps": training["timesteps"] == expected["training_steps"],
        "gradient_updates": training["gradient_updates"] == expected["gradient_updates"],
        "completed_full_episodes": training["completed_episodes"] == expected["completed_full_episodes"],
        "model_save_and_deterministic_reload": training["saved_model_reload_deterministic"],
        "cost_critic_and_dual_reload": training["cost_critic_and_dual_reload_verified"],
        "replay_save_and_reload": training["replay_buffer_reload_verified"] and training["replay_buffer_size"] == expected["replay_save_and_reload_transitions"],
        "completed_evaluation_cases": evaluation["cases_completed"] == expected["completed_evaluation_cases"],
    }
    cases = evaluation["cases"]
    workflow_checks["all_reported_metrics_finite"] = all(
        np.isfinite(np.asarray(list(case["metrics"].values()), dtype=float)).all()
        and np.isfinite(np.asarray(list(case["discounted_cost_return"].values()), dtype=float)).all()
        for case in cases
    )
    workflow_pass = all(workflow_checks.values())
    criteria = protocol["short_policy_smoke_performance_gate"]["criteria"]
    case_results = []
    for case in cases:
        if case["policy"] != "short":
            continue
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
                "SNH_mean": metrics["SNH"], "TN_mean": metrics["TN"],
                "SNH_violation_days": metrics["SNH_violation_days"],
                "TN_violation_days": metrics["TN_violation_days"],
                "AE_plus_PE_kWh_d": metrics["AE"] + metrics["PE"],
                "EQI": metrics["EQI"], "OCI": metrics["OCI"],
                "discounted_cost_return": case["discounted_cost_return"],
                "discounted_budget_satisfied_diagnostic": case["discounted_budget_satisfied"],
            },
            "delta_vs_PI": case["delta_vs_PI"],
        })
    quality_pass = len(case_results) == 3 and all(case["pass"] for case in case_results)
    if not workflow_pass:
        status = "FAIL_WORKFLOW__FORMAL_TRAINING_FROZEN"
    elif quality_pass:
        status = "PASS_SMOKE_PERFORMANCE__ELIGIBLE_FOR_SEPARATE_EXPANDED_PILOT__NOT_BASELINE_ACCEPTED"
    else:
        status = "FAIL_SMOKE_PERFORMANCE__FORMAL_TRAINING_FROZEN"

    comparison_rows = []
    for weather in ["dry", "rain", "storm"]:
        pi = json.loads((ROOT / "pi_dynamic_validation_results" / f"{weather}_summary.json").read_text())["metrics"]
        sources = {
            "PI": pi,
            "SAC_energy_only_short": json.loads((ROOT / "sac_smoke_results" / "evaluation" / f"short_{weather}_summary.json").read_text())["metrics"],
            "SAC_linear_violation_v1_short": json.loads((ROOT / "sac_shaped_smoke_results" / "evaluation" / f"short_{weather}_summary.json").read_text())["metrics"],
            "AL_SAC_smoke_v1_short": next(case["metrics"] for case in cases if case["policy"] == "short" and case["weather"] == weather),
        }
        for controller, metrics in sources.items():
            comparison_rows.append({
                "weather": weather, "controller": controller,
                "AE_plus_PE_kWh_d": metrics["AE"] + metrics["PE"], "OCI": metrics["OCI"],
                "EQI": metrics["EQI"], "SNH": metrics["SNH"], "TN": metrics["TN"],
                "SNH_violation_days": metrics["SNH_violation_days"],
                "TN_violation_days": metrics["TN_violation_days"],
            })
    with (run_dir / "controller_comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparison_rows[0]))
        writer.writeheader()
        writer.writerows(comparison_rows)

    summary = {
        "experiment": "E05_AL_SAC_smoke_v1_acceptance", "status": status,
        "protocol": str(args.protocol.resolve()), "protocol_sha256": protocol_hash,
        "protocol_remains_frozen": protocol["status"] == "FROZEN_BEFORE_AL_SAC_TRAINING",
        "workflow_checks": workflow_checks, "workflow_pass": workflow_pass,
        "quality_criteria": criteria, "short_policy_cases": case_results,
        "quality_pass": quality_pass, "short_policy_baseline_accepted": False,
        "final_dual_variables": training["final_dual_variables"],
        "comparison_file": "controller_comparison.csv",
        "comparison_note": "PI, energy-only SAC, shaped SAC v1 and AL-SAC remain separate controllers; shaped SAC v1 and energy-only SAC are not qualified baselines",
        "next_step": (
            "Freeze a separate expanded pilot; do not automatically start multiseed training"
            if quality_pass else
            "Report the failed gate; do not retune budgets or dual settings in place"
        ),
        "formal_multiseed_training": False,
    }
    write_json(run_dir / "acceptance_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if not workflow_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
