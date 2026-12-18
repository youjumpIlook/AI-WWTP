"""Evaluate one E05-F run on dry/rain/storm using the unchanged full-BSM1 gate data."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from alsac import ALSAC
from evaluate_alsac_smoke import evaluate
from validate_bsm1 import DEFAULT_OFFICIAL, sha256, write_json

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=ROOT / "alsac_f_repair_protocol.json")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--official-dir", type=Path, default=DEFAULT_OFFICIAL)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    training = json.loads((run_dir / "training_summary.json").read_text())
    protocol_hash = sha256(args.protocol)
    if training["protocol_sha256"] != protocol_hash:
        raise ValueError("Training/evaluation protocol mismatch")
    fixed = protocol["immutable_from_E05"]
    legacy_view = {
        "cost": {"epsilon": fixed["cost_epsilon"], "overflow_slope": fixed["cost_overflow_slope"], "gamma_c": fixed["gamma_c"]},
        "constraint_budget": {"values": fixed["constraint_budget"]},
    }
    out = run_dir / "evaluation"
    out.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    started = time.perf_counter()
    agent = ALSAC.load(run_dir / "alsac_short.zip", device="cpu")
    cases = []
    for weather in ["dry", "rain", "storm"]:
        print(json.dumps({"status": "RUN", "candidate": training["candidate_id"], "seed": training["seed"], "weather": weather}), flush=True)
        case = evaluate(agent, "short", weather, args.official_dir.resolve(), out, legacy_view)
        case.update({
            "candidate_id": training["candidate_id"], "seed": training["seed"],
            "reward_scale": training["reward_scale"], "dual_estimator": training["dual_estimator"],
            "evidence_scope": "FULL_BSM1_NOT_SIMPLIFIED_MODEL",
        })
        cases.append(case)
        write_json(out / f"short_{weather}_summary.json", case)
        print(json.dumps({
            "status": "COMPLETE", "weather": weather, "AE_plus_PE": case["metrics"]["AE"] + case["metrics"]["PE"],
            "SNH": case["metrics"]["SNH"], "TN": case["metrics"]["TN"],
            "SNH_days": case["metrics"]["SNH_violation_days"], "TN_days": case["metrics"]["TN_violation_days"],
            "cost": case["discounted_cost_return"],
        }), flush=True)
    write_json(out / "evaluation_summary.json", {
        "experiment": "E05_F_AL_SAC_repair_v1_evaluation", "status": "COMPLETE_FULL_BSM1",
        "candidate_id": training["candidate_id"], "seed": training["seed"],
        "reward_scale": training["reward_scale"], "dual_estimator": training["dual_estimator"],
        "protocol_sha256": protocol_hash, "cases_completed": len(cases),
        "decisions_per_case": 1344, "evaluation_samples_per_case": 672,
        "cases": cases, "runtime_seconds": time.perf_counter() - started,
        "code_sha256": sha256(ROOT / "evaluate_alsac_f.py"),
    })


if __name__ == "__main__":
    main()
