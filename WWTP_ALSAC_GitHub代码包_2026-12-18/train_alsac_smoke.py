"""Train the single-seed E05 AL-SAC smoke policy under its frozen protocol."""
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
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from torch import nn

from alsac import ALSAC
from bsm1_gym_env import BSM1GymEnv
from validate_bsm1 import DEFAULT_OFFICIAL, sha256, write_json

ROOT = Path(__file__).resolve().parent


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    return value


class ALSACAuditCallback(BaseCallback):
    def __init__(self, path: Path, interval: int = 256) -> None:
        super().__init__()
        self.path = path
        self.interval = interval
        self.rows = []

    def _on_step(self) -> bool:
        if self.num_timesteps % self.interval == 0:
            rewards = [float(item["r"]) for item in self.model.ep_info_buffer]
            lengths = [int(item["l"]) for item in self.model.ep_info_buffer]
            self.rows.append({
                "timesteps": self.num_timesteps,
                "completed_episodes": len(rewards),
                "mean_episode_return_negative_kWh": float(np.mean(rewards)) if rewards else None,
                "mean_episode_length": float(np.mean(lengths)) if lengths else None,
                "n_updates": int(getattr(self.model, "_n_updates", 0)),
                "dual_variables": self.model.dual_variables.tolist(),
                "cost_budgets": self.model.cost_budgets.tolist(),
                "logger": json_value(dict(self.model.logger.name_to_value)),
            })
            write_json(self.path, self.rows)
        return True


def state_dicts_equal(first, second) -> bool:
    left = first.state_dict()
    right = second.state_dict()
    return left.keys() == right.keys() and all(torch.equal(left[key], right[key]) for key in left)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=ROOT / "alsac_protocol.json")
    parser.add_argument("--official-dir", type=Path, default=DEFAULT_OFFICIAL)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "alsac_smoke_results")
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    if protocol["status"] != "FROZEN_BEFORE_AL_SAC_TRAINING":
        raise ValueError("E05 requires the frozen pre-training AL-SAC protocol")
    out = args.output_dir.resolve()
    if (out / "training_summary.json").exists():
        raise FileExistsError("Refusing to overwrite a completed E05 training run")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    started = time.perf_counter()
    train = protocol["training"]
    cost = protocol["cost"]
    budget = np.asarray(protocol["constraint_budget"]["values"], dtype=np.float64)
    protocol_hash = sha256(args.protocol)
    code_files = [
        "alsac.py", "bsm1_gym_env.py", "bsm1_closed_loop.py", "train_alsac_smoke.py",
        "alsac_protocol.json", "alsac_budget_calibration.csv",
    ]
    pretraining_hashes = {name: sha256(ROOT / name) for name in code_files}
    write_json(out / "PRE_TRAINING_SHA256SUMS.json", pretraining_hashes)

    config = {
        "experiment": "E05_AL_SAC_smoke_v1",
        "status": "RUNNING__NOT_A_BASELINE",
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": protocol_hash,
        "paper_verified_settings": protocol["paper_source"]["verified"],
        "paper_unreported_settings": protocol["paper_source"]["not_reported"],
        "project_frozen_cost": cost,
        "constraint_budget": protocol["constraint_budget"],
        "algorithm": protocol["algorithm"],
        "training": train,
        "formal_multiseed_training": False,
        "environment_contract_sha256": sha256(ROOT / "environment_contract.json"),
        "torch_threads": torch.get_num_threads(),
    }
    write_json(out / "training_config.json", config)
    env = BSM1GymEnv(
        official_dir=args.official_dir,
        initial_state_path=ROOT / train["initialization"],
        weather=train["weather"], control_mode="external", observation_mode="paper",
        episode_days=14.0, use_noise=True,
        cost_epsilon=cost["epsilon"], cost_overflow_slope=cost["overflow_slope"],
    )
    env.constraint_budget = budget.copy()
    env.reset(seed=train["seed"])
    monitor = Monitor(
        env, filename=str(out / "monitor.csv"),
        info_keywords=("energy_kwh", "effluent_snh", "effluent_tn"),
    )
    model = ALSAC(
        "MlpPolicy", monitor,
        n_costs=2, cost_budgets=budget, cost_gamma=train["gamma_c"],
        dual_learning_rate=train["dual_learning_rate"],
        dual_initial=protocol["algorithm"]["dual_initial"],
        policy_kwargs={"net_arch": train["network"], "activation_fn": nn.ReLU},
        learning_rate=train["learning_rate"], buffer_size=train["buffer_size"],
        learning_starts=train["learning_starts"], batch_size=train["batch_size"],
        tau=train["tau"], gamma=train["gamma"], train_freq=train["train_freq"],
        gradient_steps=train["gradient_steps"], ent_coef=train["ent_coef"],
        target_entropy=train["target_entropy"], seed=train["seed"], verbose=1,
        device=train["device"],
    )
    model.save(out / "alsac_initial.zip")
    callback = ALSACAuditCallback(out / "training_progress.json")
    model.learn(total_timesteps=train["timesteps"], callback=callback, log_interval=1)
    model.save(out / "alsac_short.zip")
    model.save_replay_buffer(out / "alsac_short_replay.pkl")

    probe_obs, _ = env.reset(seed=12345)
    initial = ALSAC.load(out / "alsac_initial.zip", device="cpu")
    reloaded = ALSAC.load(out / "alsac_short.zip", device="cpu")
    reloaded.load_replay_buffer(out / "alsac_short_replay.pkl")
    replay_reload_verified = (
        reloaded.replay_buffer.size() == train["timesteps"]
        and np.array_equal(
            reloaded.replay_buffer.costs[:train["timesteps"]],
            model.replay_buffer.costs[:train["timesteps"]],
        )
    )
    initial_action, _ = initial.predict(probe_obs, deterministic=True)
    original_action, _ = model.predict(probe_obs, deterministic=True)
    reloaded_action, _ = reloaded.predict(probe_obs, deterministic=True)
    np.testing.assert_array_equal(original_action, reloaded_action)
    cost_reload_verified = (
        np.array_equal(reloaded.dual_variables, model.dual_variables)
        and np.array_equal(reloaded.cost_budgets, budget)
        and all(
            state_dicts_equal(original_critic, loaded_critic)
            for original_critic, loaded_critic in zip(model.cost_critics, reloaded.cost_critics)
        )
        and all(
            state_dicts_equal(original_critic, loaded_critic)
            for original_critic, loaded_critic in zip(model.cost_critic_targets, reloaded.cost_critic_targets)
        )
    )
    updates = int(getattr(model, "_n_updates", 0))
    expected_updates = train["timesteps"] - train["learning_starts"]
    passed = (
        model.num_timesteps == train["timesteps"]
        and updates == expected_updates
        and len(model.ep_info_buffer) == protocol["workflow_requirements"]["completed_full_episodes"]
        and np.isfinite(reloaded_action).all()
        and np.isfinite(model.dual_variables).all()
        and (model.dual_variables >= 0).all()
        and replay_reload_verified and cost_reload_verified
    )
    summary = {
        "experiment": "E05_AL_SAC_smoke_v1",
        "status": "PASS_WORKFLOW_SMOKE__NOT_BASELINE_ACCEPTED" if passed else "FAIL_WORKFLOW_SMOKE",
        "protocol_sha256": protocol_hash,
        "seed": train["seed"], "timesteps": int(model.num_timesteps),
        "gradient_updates": updates, "expected_gradient_updates": expected_updates,
        "completed_episodes": len(model.ep_info_buffer),
        "replay_buffer_size": model.replay_buffer.size(),
        "replay_buffer_reload_verified": replay_reload_verified,
        "cost_critic_and_dual_reload_verified": cost_reload_verified,
        "saved_model_reload_deterministic": True,
        "initial_dual_variables": protocol["algorithm"]["dual_initial"],
        "final_dual_variables": model.dual_variables.tolist(),
        "constraint_budgets": budget.tolist(),
        "probe_initial_action": np.asarray(initial_action).tolist(),
        "probe_trained_action": np.asarray(reloaded_action).tolist(),
        "probe_max_absolute_action_change": float(np.max(np.abs(reloaded_action - initial_action))),
        "policy_quality_acceptance": "NOT_RUN_HERE__separate full-weather evaluation and frozen acceptance",
        "formal_multiseed_training": False,
        "training_started_and_completed": True,
        "runtime_seconds": time.perf_counter() - started,
        "runtime": {
            "python": platform.python_version(), "torch": torch.__version__,
            "stable_baselines3": md.version("stable_baselines3"),
            "gymnasium": gymnasium.__version__, "bsm2_python": md.version("bsm2-python"),
            "numpy": np.__version__, "device": "cpu",
        },
        "code_sha256": {name: sha256(ROOT / name) for name in code_files},
    }
    write_json(out / "training_summary.json", summary)
    config["status"] = summary["status"]
    config["runtime_seconds"] = summary["runtime_seconds"]
    write_json(out / "training_config.json", config)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
