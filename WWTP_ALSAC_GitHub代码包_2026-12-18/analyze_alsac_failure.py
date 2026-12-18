"""Document the frozen E05 failure mechanism without changing the protocol."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from validate_bsm1 import write_json

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "alsac_smoke_results"
EVAL = RUN / "evaluation"


def main() -> None:
    cases = []
    for weather in ["dry", "rain", "storm"]:
        summary = json.loads((EVAL / f"short_{weather}_summary.json").read_text())
        decisions = pd.read_csv(EVAL / f"short_{weather}_decisions.csv")
        early = decisions.iloc[:20]
        late = decisions.iloc[672:]
        cases.append({
            "weather": weather,
            "metrics": {
                "AE_plus_PE_kWh_d": summary["metrics"]["AE"] + summary["metrics"]["PE"],
                "SNH": summary["metrics"]["SNH"], "TN": summary["metrics"]["TN"],
                "SNH_violation_days": summary["metrics"]["SNH_violation_days"],
                "TN_violation_days": summary["metrics"]["TN_violation_days"],
            },
            "discounted_cost_return": summary["discounted_cost_return"],
            "discounted_budget_satisfied": summary["discounted_budget_satisfied"],
            "mean_actions_full_episode": summary["commanded_action_means_full_episode"],
            "first_20_decisions_mean": {
                key: float(early[key].mean()) for key in ["KLa3_target", "KLa4_target", "KLa5_target", "recycle_ratio", "SNH", "TN"]
            },
            "evaluation_window_decisions_mean": {
                key: float(late[key].mean()) for key in ["KLa3_target", "KLa4_target", "KLa5_target", "recycle_ratio", "SNH", "TN"]
            },
        })
    training = json.loads((RUN / "training_summary.json").read_text())
    acceptance = json.loads((RUN / "acceptance_summary.json").read_text())
    monitor = pd.read_csv(RUN / "monitor.csv", skiprows=1)
    result = {
        "experiment": "E05_AL_SAC_smoke_v1_failure_analysis",
        "status": "FAIL_SMOKE_PERFORMANCE__FORMAL_TRAINING_FROZEN",
        "protocol_sha256": training["protocol_sha256"],
        "protocol_changed_after_results": False,
        "workflow_pass": acceptance["workflow_pass"],
        "physical_quality_pass": acceptance["quality_pass"],
        "final_dual_variables": training["final_dual_variables"],
        "training_episode_terminal_records": monitor.to_dict(orient="records"),
        "cases": cases,
        "observed_mechanism": [
            "Dry first 20 decisions have near-maximum mean KLa commands, whereas evaluation-window decisions have low KLa and high SNH/TN.",
            "The dry SNH discounted cost from decision zero passes its budget while mean SNH and violation duration fail severely; gamma_c=0.90 front-loads the early low-cost transient and is not a seven-day compliance certificate.",
            "Large final dual variables did not produce a feasible deterministic policy within this short run. This is an observed outcome, not proof that the primal-dual formula is universally ineffective.",
            "Low later aeration is consistent with the observed low-energy/high-SNH behavior; low recycle relative to PI coexists with high TN. These trajectory associations are not standalone causal identification.",
        ],
        "decision": "Preserve this negative result. Do not retune budgets, epsilon, overflow slope, dual learning rate or reward in place. Do not start formal multiseed training.",
        "qualified_AL_SAC_baseline": False,
    }
    write_json(RUN / "failure_analysis.json", result)
    print(json.dumps({"status": result["status"], "output": str(RUN / "failure_analysis.json")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
