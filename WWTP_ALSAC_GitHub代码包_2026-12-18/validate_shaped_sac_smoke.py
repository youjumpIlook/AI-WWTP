"""Apply the pre-frozen SAC smoke gate without modifying experimental parameters."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from validate_bsm1 import sha256, write_json

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=ROOT / "sac_baseline_protocol.json")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "sac_shaped_smoke_results")
    parser.add_argument("--evaluation-dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    eval_dir = (args.evaluation_dir or run_dir / "evaluation").resolve()
    output = args.output or run_dir / "acceptance_summary.json"
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    training = json.loads((run_dir / "training_summary.json").read_text(encoding="utf-8"))
    config = json.loads((run_dir / "training_config.json").read_text(encoding="utf-8"))
    evaluation = json.loads((eval_dir / "evaluation_summary.json").read_text(encoding="utf-8"))
    protocol_hash = sha256(args.protocol)

    expected = protocol["workflow_requirements"]
    workflow_checks = {
        "protocol_hash_matches_training": config["baseline_protocol_sha256"] == protocol_hash,
        "protocol_hash_matches_evaluation": evaluation["baseline_protocol_sha256"] == protocol_hash,
        "training_steps": training["timesteps"] == expected["training_steps"],
        "gradient_updates": training["gradient_updates"] == expected["gradient_updates"],
        "completed_full_episodes": training["completed_episodes"] == expected["completed_full_episodes"],
        "model_save_and_deterministic_reload": training["saved_model_reload_deterministic"],
        "replay_save_and_reload": training.get("replay_buffer_reload_verified", False)
            and training["replay_buffer_size"] == expected["replay_save_and_reload_transitions"],
        "completed_evaluation_cases": evaluation["cases_completed"] == expected["completed_evaluation_cases"],
    }
    cases = evaluation["cases"]
    workflow_checks["all_reported_metrics_finite"] = all(
        np.isfinite(np.asarray(list(case["metrics"].values()), dtype=float)).all()
        for case in cases
    )
    workflow_pass = all(workflow_checks.values())

    criteria = protocol["short_policy_smoke_feasibility_gate"]["criteria"]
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
        case_results.append({
            "weather": case["weather"],
            "checks": checks,
            "pass": all(checks.values()),
            "observed": {
                "SNH_mean": metrics["SNH"],
                "TN_mean": metrics["TN"],
                "SNH_violation_days": metrics["SNH_violation_days"],
                "TN_violation_days": metrics["TN_violation_days"],
                "AE_plus_PE_kWh_d": metrics["AE"] + metrics["PE"],
                "EQI": metrics["EQI"],
                "OCI": metrics["OCI"],
            },
        })
    quality_pass = len(case_results) == 3 and all(case["pass"] for case in case_results)
    if not workflow_pass:
        status = "FAIL_WORKFLOW__FORMAL_TRAINING_FROZEN"
    elif quality_pass:
        status = "PASS_SMOKE_FEASIBILITY__ELIGIBLE_FOR_SEPARATE_EXPANDED_PILOT__NOT_BASELINE_ACCEPTED"
    else:
        status = "FAIL_SMOKE_FEASIBILITY__FORMAL_TRAINING_FROZEN"
    summary = {
        "experiment": "E04_SAC_linear_violation_smoke_v1_acceptance",
        "status": status,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": protocol_hash,
        "protocol_remains_frozen": protocol["status"] == "FROZEN_BEFORE_SHAPED_TRAINING",
        "workflow_checks": workflow_checks,
        "workflow_pass": workflow_pass,
        "quality_criteria": criteria,
        "short_policy_cases": case_results,
        "quality_pass": quality_pass,
        "short_policy_baseline_accepted": False,
        "next_step": (
            "Freeze a separate expanded pilot protocol; do not automatically start multiseed training"
            if quality_pass else
            "Stop this line and document failure; no in-place weight retuning and no formal training"
        ),
        "formal_multiseed_training": False,
        "al_sac_training_started": False,
    }
    write_json(output, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if not workflow_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
