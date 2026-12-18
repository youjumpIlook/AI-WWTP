"""Full 14-day dry-weather PI equivalence replay through the Gymnasium API."""
from __future__ import annotations

import argparse
import csv
import importlib.metadata as md
import json
import time
from pathlib import Path

import numpy as np

from bsm1_gym_env import BSM1GymEnv
from validate_bsm1 import DEFAULT_OFFICIAL, sha256, write_json
from validate_pi_dynamic import closed_loop_metrics

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "gym_validation_results"
DEFAULT_EVAL_INITIAL_STATE = ROOT / "pi_dynamic_validation_results" / "dry_initial_state.pkl"
DEFAULT_REFERENCE = ROOT / "pi_dynamic_validation_results" / "dry_summary.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--official-dir", type=Path, default=DEFAULT_OFFICIAL)
    parser.add_argument("--initial-state", type=Path, default=DEFAULT_EVAL_INITIAL_STATE)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    env = BSM1GymEnv(
        official_dir=args.official_dir,
        initial_state_path=args.initial_state,
        weather="dry",
        control_mode="pi",
        observation_mode="paper",
        episode_days=14.0,
        use_noise=True,
    )
    _, reset_info = env.reset(seed=42)
    if reset_info["integration_steps"] != 20160:
        raise AssertionError("Full environment must contain 20160 one-minute integration steps")

    rows = []
    reward_sum = 0.0
    for decision in range(env.episode_steps):
        # Nonzero, varying actions demonstrate that PI mode ignores external actions.
        action = np.array([
            (-1) ** decision, (-1) ** (decision + 1), 0.25, -0.75,
        ], dtype=np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or not info["physical_action"] is None:
            raise AssertionError("PI episode semantics changed unexpectedly")
        reward_sum += reward
        rows.append([
            decision, info["time_day"], *action, reward, info["ae_kwh"],
            info["pe_kwh"], info["effluent_snh"], info["effluent_tn"], *info["cost"],
        ])
        if (decision + 1) % 192 == 0:
            print(json.dumps({
                "completed_days": (decision + 1) / 96,
                "decisions": decision + 1,
                "reward_sum": reward_sum,
            }), flush=True)
    if not truncated or env._decision_index != 1344:
        raise AssertionError("Expected time-limit truncation after exactly 1344 decisions")
    if not np.isclose(reward_sum, info["episode_return"], rtol=0.0, atol=1e-9):
        raise AssertionError("Episode return does not equal the sum of interval rewards")

    actual, diagnostics, indices, _ = closed_loop_metrics(env.model, 7.0)
    reference_summary = json.loads(args.reference.read_text(encoding="utf-8"))
    reference = reference_summary["metrics"]
    names = sorted(reference)
    differences = {name: float(actual[name] - reference[name]) for name in names}
    max_absolute_difference = max(abs(value) for value in differences.values())
    exact = all(value == 0.0 for value in differences.values())
    if len(indices) != 672:
        raise AssertionError(f"Expected 672 evaluation samples, got {len(indices)}")

    with (out / "pi_equivalence_decisions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "decision", "time_day", "ignored_action_1", "ignored_action_2",
            "ignored_action_3", "ignored_action_4", "reward_negative_kWh",
            "AE_kWh", "PE_kWh", "effluent_SNH", "effluent_TN", "cost_SNH", "cost_TN",
        ])
        writer.writerows(rows)

    test_text = (out / "test_results.txt").read_text(encoding="utf-8")
    tests_pass = "Ran 17 tests" in test_text and test_text.rstrip().endswith("OK")
    status = "PASS_PROVISIONAL" if exact and tests_pass else "FAIL"
    summary = {
        "case": "E04_Gymnasium_full_14_day_dry_PI_equivalence",
        "status": status,
        "decisions": env._decision_index,
        "integration_steps": len(env.model.simtime),
        "evaluation_samples": len(indices),
        "external_actions_in_pi_mode": "nonzero and varying; ignored by control_mode='pi'",
        "reference": str(args.reference.resolve()),
        "reference_case": reference_summary["case"],
        "metrics_compared": len(names),
        "all_35_metrics_bitwise_equal": exact,
        "max_absolute_metric_difference": max_absolute_difference,
        "metric_differences": differences,
        "actual_metrics": actual,
        "controller_and_inventory_diagnostics": diagnostics,
        "episode_return_negative_kWh": info["episode_return"],
        "unit_tests": {"count": 17, "pass": tests_pass},
        "package_versions": {
            package: md.version(package)
            for package in ["bsm2-python", "gymnasium", "numpy", "scipy", "numba"]
        },
        "code_sha256": {
            name: sha256(ROOT / name)
            for name in ["bsm1_closed_loop.py", "bsm1_gym_env.py", "test_gym_env.py"]
        },
        "runtime_seconds": time.perf_counter() - started,
        "training_started": False,
        "note": "Exact equivalence to the project's provisionally accepted E03 dry run; not an official full-trajectory certificate.",
    }
    write_json(out / "pi_equivalence_summary.json", summary)
    print(json.dumps({
        "status": status,
        "decisions": env._decision_index,
        "integration_steps": len(env.model.simtime),
        "metrics_compared": len(names),
        "all_35_metrics_bitwise_equal": exact,
        "max_absolute_metric_difference": max_absolute_difference,
        "runtime_seconds": summary["runtime_seconds"],
    }), flush=True)
    if status != "PASS_PROVISIONAL":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
