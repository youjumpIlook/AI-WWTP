"""Run one frozen E05-F full-BSM1 AL-SAC sensitivity or multiseed training run."""
from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import os
import platform
import time
from pathlib import Path

import gymnasium
import numpy as np
import torch
from stable_baselines3.common.monitor import Monitor
from torch import nn

from alsac import ALSAC
from bsm1_gym_env import BSM1GymEnv
from train_alsac_smoke import ALSACAuditCallback, state_dicts_equal
from validate_bsm1 import DEFAULT_OFFICIAL, sha256, write_json

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=ROOT / "alsac_f_repair_protocol.json")
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--official-dir", type=Path, default=DEFAULT_OFFICIAL)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    if protocol["status"] != "FROZEN_BEFORE_E05_F_TRAINING":
        raise ValueError("E05-F protocol is not frozen")
    candidate = next((item for item in protocol["candidates"] if item["id"] == args.candidate_id), None)
    if candidate is None:
        raise ValueError(f"Unknown candidate {args.candidate_id}")
    if args.seed not in protocol["multiseed_verification"]["seeds"]:
        raise ValueError("Seed is not authorized by the frozen protocol")
    out = args.output_dir.resolve()
    if (out / "training_summary.json").exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    started = time.perf_counter()
    fixed = protocol["immutable_from_E05"]
    budget = np.asarray(fixed["constraint_budget"], dtype=np.float64)
    protocol_hash = sha256(args.protocol)
    code_names = ["alsac.py", "run_alsac_f.py", "bsm1_gym_env.py", "bsm1_closed_loop.py", "alsac_f_repair_protocol.json"]
    hashes = {name: sha256(ROOT / name) for name in code_names}
    write_json(out / "PRE_TRAINING_SHA256SUMS.json", hashes)
    write_json(out / "training_config.json", {
        "experiment": "E05_F_AL_SAC_repair_v1", "status": "RUNNING_FULL_BSM1",
        "candidate": candidate, "seed": args.seed, "protocol_sha256": protocol_hash,
        "immutable_from_E05": fixed, "evidence_scope": "FULL_BSM1_NOT_SIMPLIFIED_MODEL",
        "code_sha256": hashes, "torch_threads": torch.get_num_threads(),
    })
    env = BSM1GymEnv(
        official_dir=args.official_dir,
        initial_state_path=ROOT / fixed["training_initialization"], weather="dry",
        control_mode="external", observation_mode="paper", episode_days=14.0,
        use_noise=True, cost_epsilon=fixed["cost_epsilon"],
        cost_overflow_slope=fixed["cost_overflow_slope"],
    )
    env.constraint_budget = budget.copy()
    initial_obs, _ = env.reset(seed=args.seed)
    monitor = Monitor(env, filename=str(out / "monitor.csv"), info_keywords=("energy_kwh", "effluent_snh", "effluent_tn"))
    model = ALSAC(
        "MlpPolicy", monitor, n_costs=2, cost_budgets=budget, cost_gamma=fixed["gamma_c"],
        dual_learning_rate=fixed["dual_learning_rate"], dual_initial=fixed["dual_initial"],
        reward_scale=candidate["reward_scale"], dual_estimator=candidate["dual_estimator"],
        dual_initial_observation=initial_obs,
        dual_initial_action_samples=protocol["repair_factors"]["dual_estimator"]["initial_state_action_samples"],
        policy_kwargs={"net_arch": fixed["network"], "activation_fn": nn.ReLU},
        learning_rate=fixed["actor_critic_learning_rate"], buffer_size=fixed["buffer_size"],
        learning_starts=fixed["learning_starts"], batch_size=fixed["batch_size"], tau=fixed["tau"],
        gamma=fixed["reward_gamma"], train_freq=fixed["train_freq"],
        gradient_steps=fixed["gradient_steps"], ent_coef="auto", target_entropy="auto",
        seed=args.seed, verbose=1, device="cpu",
    )
    model.save(out / "alsac_initial.zip")
    callback = ALSACAuditCallback(out / "training_progress.json")
    model.learn(total_timesteps=fixed["timesteps_per_candidate"], callback=callback, log_interval=1)
    model.save(out / "alsac_short.zip")
    model.save_replay_buffer(out / "alsac_short_replay.pkl")

    probe_obs, _ = env.reset(seed=12345)
    reloaded = ALSAC.load(out / "alsac_short.zip", device="cpu")
    reloaded.load_replay_buffer(out / "alsac_short_replay.pkl")
    original_action, _ = model.predict(probe_obs, deterministic=True)
    reloaded_action, _ = reloaded.predict(probe_obs, deterministic=True)
    np.testing.assert_array_equal(original_action, reloaded_action)
    replay_ok = (
        reloaded.replay_buffer.size() == fixed["timesteps_per_candidate"]
        and np.array_equal(reloaded.replay_buffer.costs[:fixed["timesteps_per_candidate"]], model.replay_buffer.costs[:fixed["timesteps_per_candidate"]])
    )
    cost_ok = (
        np.array_equal(reloaded.dual_variables, model.dual_variables)
        and np.array_equal(reloaded.cost_budgets, budget)
        and reloaded.reward_scale == candidate["reward_scale"]
        and reloaded.dual_estimator == candidate["dual_estimator"]
        and all(state_dicts_equal(a, b) for a, b in zip(model.cost_critics, reloaded.cost_critics))
        and all(state_dicts_equal(a, b) for a, b in zip(model.cost_critic_targets, reloaded.cost_critic_targets))
    )
    updates = int(model._n_updates)
    expected_updates = fixed["timesteps_per_candidate"] - fixed["learning_starts"]
    passed = (
        model.num_timesteps == fixed["timesteps_per_candidate"] and updates == expected_updates
        and len(model.ep_info_buffer) == 3 and replay_ok and cost_ok
        and np.isfinite(model.dual_variables).all() and (model.dual_variables >= 0).all()
    )
    summary = {
        "experiment": "E05_F_AL_SAC_repair_v1", "evidence_scope": "FULL_BSM1_NOT_SIMPLIFIED_MODEL",
        "status": "PASS_WORKFLOW__AWAITING_INDEPENDENT_EVALUATION" if passed else "FAIL_WORKFLOW",
        "candidate_id": candidate["id"], "reward_scale": candidate["reward_scale"],
        "dual_estimator": candidate["dual_estimator"], "seed": args.seed,
        "protocol_sha256": protocol_hash, "timesteps": int(model.num_timesteps),
        "gradient_updates": updates, "expected_gradient_updates": expected_updates,
        "completed_episodes": len(model.ep_info_buffer), "replay_buffer_size": model.replay_buffer.size(),
        "replay_buffer_reload_verified": replay_ok, "cost_critic_and_dual_reload_verified": cost_ok,
        "saved_model_reload_deterministic": True, "final_dual_variables": model.dual_variables.tolist(),
        "constraint_budgets": budget.tolist(), "probe_trained_action": np.asarray(reloaded_action).tolist(),
        "runtime_seconds": time.perf_counter() - started,
        "runtime": {
            "python": platform.python_version(), "torch": torch.__version__,
            "stable_baselines3": md.version("stable_baselines3"), "gymnasium": gymnasium.__version__,
            "bsm2_python": md.version("bsm2-python"), "numpy": np.__version__, "device": "cpu",
        },
        "code_sha256": hashes,
    }
    write_json(out / "training_summary.json", summary)
    config = json.loads((out / "training_config.json").read_text())
    config["status"] = summary["status"]
    config["runtime_seconds"] = summary["runtime_seconds"]
    write_json(out / "training_config.json", config)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
