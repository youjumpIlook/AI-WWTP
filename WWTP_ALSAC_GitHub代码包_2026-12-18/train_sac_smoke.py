"""Run a small, single-seed SAC workflow smoke test; not a baseline experiment."""
from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
import gymnasium
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from torch import nn

from bsm1_gym_env import BSM1GymEnv, DEFAULT_INITIAL_STATE
from reward_wrappers import LinearViolationRewardWrapper
from validate_bsm1 import DEFAULT_OFFICIAL, sha256, write_json

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "sac_smoke_results"


class AuditCallback(BaseCallback):
    """Record lightweight update/reward diagnostics without evaluating policies."""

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
                "mean_episode_return": float(np.mean(rewards)) if rewards else None,
                "mean_episode_length": float(np.mean(lengths)) if lengths else None,
                "n_updates": int(getattr(self.model, "_n_updates", 0)),
                "logger": dict(self.model.logger.name_to_value),
            })
            write_json(self.path, self.rows)
        return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--official-dir", type=Path, default=DEFAULT_OFFICIAL)
    parser.add_argument("--initial-state", type=Path, default=DEFAULT_INITIAL_STATE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--reward-mode", choices=["energy", "linear_violation"], default="energy")
    parser.add_argument("--snh-weight", type=float, default=100.0)
    parser.add_argument("--tn-weight", type=float, default=100.0)
    parser.add_argument("--baseline-protocol", type=Path)
    args = parser.parse_args()
    if args.timesteps < 512:
        raise ValueError("Smoke run needs at least 512 steps to exercise replay updates")
    protocol = None
    if args.reward_mode == "linear_violation":
        if args.baseline_protocol is None:
            raise ValueError("Shaped training requires --baseline-protocol frozen before training")
        protocol = json.loads(args.baseline_protocol.read_text(encoding="utf-8"))
        if protocol["status"] != "FROZEN_BEFORE_SHAPED_TRAINING":
            raise ValueError("Baseline protocol is not in its frozen pre-training state")
        reward = protocol["reward"]
        training = protocol["training"]
        if reward["SNH_weight"] != args.snh_weight or reward["TN_weight"] != args.tn_weight:
            raise ValueError("Reward weights differ from the frozen baseline protocol")
        if training["seed"] != args.seed or training["timesteps"] != args.timesteps:
            raise ValueError("Seed or timestep budget differs from the frozen baseline protocol")
    experiment = "E04_SAC_workflow_smoke" if args.reward_mode == "energy" else "E04_SAC_linear_violation_smoke_v1"
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    started = time.perf_counter()

    config = {
        "experiment": experiment,
        "status": "RUNNING__NOT_A_BASELINE",
        "seed": args.seed,
        "total_timesteps": args.timesteps,
        "episodes_note": "Full 14-day episodes; a final partial episode is allowed when the step budget ends",
        "training_weather": "dry",
        "training_initialization": str(args.initial_state.resolve()),
        "evaluation_initialization_planned": "pi_dynamic_validation_results/dry_initial_state.pkl",
        "algorithm": "Stable-Baselines3 SAC",
        "paper_verified_settings": {
            "learning_rate": 0.001,
            "batch_size": 128,
            "net_arch": [256, 256],
            "activation": "ReLU",
            "gamma": 0.99,
            "optimizer_and_entropy": "SB3 v2.3 defaults"
        },
        "project_smoke_settings": {
            "buffer_size": 50000,
            "learning_starts": 256,
            "train_freq": 1,
            "gradient_steps": 1,
            "tau": 0.005,
            "device": "cpu",
            "torch_threads": torch.get_num_threads()
        },
        "reward": {
            "mode": args.reward_mode,
            "SNH_weight": args.snh_weight if args.reward_mode == "linear_violation" else 0.0,
            "TN_weight": args.tn_weight if args.reward_mode == "linear_violation" else 0.0,
            "formula": protocol["reward"]["formula"] if protocol else "negative AE+PE kWh per 15-minute decision interval"
        },
        "baseline_protocol": str(args.baseline_protocol.resolve()) if args.baseline_protocol else None,
        "baseline_protocol_sha256": sha256(args.baseline_protocol) if args.baseline_protocol else None,
        "constraint_budget": None,
        "formal_multiseed_training": False,
        "environment_contract_sha256": sha256(ROOT / "environment_contract.json"),
    }
    write_json(out / "training_config.json", config)

    env = BSM1GymEnv(
        official_dir=args.official_dir,
        initial_state_path=args.initial_state,
        weather="dry",
        control_mode="external",
        observation_mode="paper",
        episode_days=14.0,
        use_noise=True,
    )
    if args.reward_mode == "linear_violation":
        env = LinearViolationRewardWrapper(env, args.snh_weight, args.tn_weight)
    env.reset(seed=args.seed)
    monitor_info = ("energy_kwh", "effluent_snh", "effluent_tn")
    if args.reward_mode == "linear_violation":
        monitor_info += ("water_quality_penalty",)
    monitor = Monitor(
        env, filename=str(out / "monitor.csv"),
        info_keywords=monitor_info,
    )
    model = SAC(
        "MlpPolicy",
        monitor,
        policy_kwargs={"net_arch": [256, 256], "activation_fn": nn.ReLU},
        learning_rate=0.001,
        buffer_size=50000,
        learning_starts=256,
        batch_size=128,
        tau=0.005,
        gamma=0.99,
        train_freq=1,
        gradient_steps=1,
        ent_coef="auto",
        target_entropy="auto",
        seed=args.seed,
        verbose=1,
        device="cpu",
    )
    model.save(out / "sac_initial.zip")
    callback = AuditCallback(out / "training_progress.json")
    model.learn(total_timesteps=args.timesteps, callback=callback, log_interval=1)
    model.save(out / "sac_short.zip")
    model.save_replay_buffer(out / "sac_short_replay.pkl")

    # Saved/reloaded policies must produce identical deterministic actions.
    probe_obs, _ = env.reset(seed=12345)
    initial = SAC.load(out / "sac_initial.zip", device="cpu")
    reloaded = SAC.load(out / "sac_short.zip", device="cpu")
    reloaded.load_replay_buffer(out / "sac_short_replay.pkl")
    replay_reload_verified = reloaded.replay_buffer.size() == args.timesteps
    initial_action, _ = initial.predict(probe_obs, deterministic=True)
    reloaded_action, _ = reloaded.predict(probe_obs, deterministic=True)
    repeat_action, _ = reloaded.predict(probe_obs, deterministic=True)
    np.testing.assert_array_equal(reloaded_action, repeat_action)
    updates = int(getattr(model, "_n_updates", 0))
    # With train_freq=1 and learning_starts=256, the final count is
    # total_timesteps-learning_starts. AuditCallback fires before the current
    # step's update, so its intermediate n_updates can be one behind.
    expected_updates = max(0, args.timesteps - 256)
    passed = (
        model.num_timesteps == args.timesteps
        and updates == expected_updates
        and np.isfinite(reloaded_action).all()
        and replay_reload_verified
        and (out / "sac_short.zip").is_file()
        and (out / "sac_short_replay.pkl").is_file()
    )
    summary = {
        "experiment": experiment,
        "reward_mode": args.reward_mode,
        "status": "PASS_WORKFLOW_SMOKE__NOT_BASELINE_ACCEPTED" if passed else "FAIL_WORKFLOW_SMOKE",
        "seed": args.seed,
        "timesteps": int(model.num_timesteps),
        "gradient_updates": updates,
        "expected_gradient_updates": expected_updates,
        "completed_episodes": len(model.ep_info_buffer),
        "replay_buffer_size": model.replay_buffer.size(),
        "replay_buffer_reload_verified": replay_reload_verified,
        "saved_model_reload_deterministic": True,
        "probe_initial_action": np.asarray(initial_action).tolist(),
        "probe_trained_action": np.asarray(reloaded_action).tolist(),
        "probe_max_absolute_action_change": float(np.max(np.abs(reloaded_action - initial_action))),
        "policy_quality_acceptance": "NOT_RUN_HERE__independent full-weather evaluation is separate",
        "formal_multiseed_training": False,
        "training_started_and_completed": True,
        "runtime_seconds": time.perf_counter() - started,
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "stable_baselines3": md.version("stable_baselines3"),
            "gymnasium": gymnasium.__version__,
            "bsm2_python": md.version("bsm2-python"),
            "numpy": np.__version__,
            "device": "cpu",
            "note": "Gymnasium 0.29.1 is used only for SB3 2.3.0 compatibility; all 17 interface tests were rerun under this runtime"
        },
        "code_sha256": {
            name: sha256(ROOT / name)
            for name in ["bsm1_gym_env.py", "bsm1_closed_loop.py", "reward_wrappers.py", "train_sac_smoke.py"]
        },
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
