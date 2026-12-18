"""Probe E05 reward/cost Q action sensitivity at full-BSM1 trajectory states."""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch as th

from alsac import ALSAC
from bsm1_gym_env import BSM1GymEnv
from validate_bsm1 import DEFAULT_OFFICIAL, write_json

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "alsac_f_repair_results" / "F0_diagnostics"


def main() -> None:
    agent = ALSAC.load(ROOT / "alsac_smoke_results" / "alsac_short.zip", device="cpu")
    env = BSM1GymEnv(
        official_dir=DEFAULT_OFFICIAL,
        initial_state_path=ROOT / "pi_dynamic_validation_results" / "dry_initial_state.pkl",
        weather="dry", control_mode="external", observation_mode="paper", episode_days=14.0,
        use_noise=True, cost_epsilon=0.001, cost_overflow_slope=1.0,
    )
    obs, _ = env.reset(seed=202605)
    targets = {0, 100, 672, 1000}
    rows = []
    with th.no_grad():
        for decision in range(env.episode_steps):
            action, _ = agent.predict(obs, deterministic=True)
            if decision in targets:
                combinations = list(itertools.product([0.0, 175.0, 350.0], [0.0, 175.0, 350.0], [0.0, 175.0, 350.0], [0.0, 2.5, 5.0]))
                physical = np.asarray(combinations, dtype=np.float32)
                normalized = 2.0 * physical / np.array([350.0, 350.0, 350.0, 5.0], dtype=np.float32) - 1.0
                obs_batch = th.as_tensor(np.repeat(obs[None, ...], len(normalized), axis=0), dtype=th.float32, device=agent.device)
                action_batch = th.as_tensor(normalized, dtype=th.float32, device=agent.device)
                reward_q = th.cat(agent.critic(obs_batch, action_batch), dim=1).min(dim=1).values.cpu().numpy()
                cost_q = np.column_stack([critic(obs_batch, action_batch)[0].cpu().numpy() for critic in agent.cost_critics])
                score = -reward_q + (cost_q * agent.dual_variables[None, :]).sum(axis=1)
                for index, combo in enumerate(combinations):
                    rows.append({
                        "decision": decision, "KLa3": combo[0], "KLa4": combo[1], "KLa5": combo[2], "recycle": combo[3],
                        "reward_q_min": reward_q[index], "cost_q_SNH": cost_q[index, 0], "cost_q_TN": cost_q[index, 1],
                        "actor_deterministic_score_without_entropy": score[index],
                    })
            obs, reward, terminated, truncated, info = env.step(action)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "e05_cost_critic_action_grid.csv", index=False)
    summaries = []
    for decision, part in frame.groupby("decision"):
        best = part.loc[part.actor_deterministic_score_without_entropy.idxmin()]
        uniform = part[(part.KLa3 == part.KLa4) & (part.KLa4 == part.KLa5)]
        kla_summary = []
        for kla, group in uniform.groupby("KLa3"):
            kla_summary.append({
                "uniform_KLa": float(kla),
                "mean_cost_q_SNH_over_recycle": float(group.cost_q_SNH.mean()),
                "mean_cost_q_TN_over_recycle": float(group.cost_q_TN.mean()),
                "mean_actor_score_over_recycle": float(group.actor_deterministic_score_without_entropy.mean()),
            })
        summaries.append({
            "decision": int(decision),
            "critic_preferred_grid_action": {key: float(best[key]) for key in ["KLa3", "KLa4", "KLa5", "recycle"]},
            "preferred_action_cost_q": [float(best.cost_q_SNH), float(best.cost_q_TN)],
            "uniform_KLa_sensitivity": kla_summary,
        })
    write_json(OUT / "e05_cost_critic_action_sensitivity.json", {
        "experiment": "E05_F0_full_BSM1_action_value_sensitivity",
        "evidence_scope": "FULL_BSM1_states_with_critic_counterfactual_action_grid__NOT_COUNTERFACTUAL_PLANT_SIMULATIONS",
        "grid": "KLa3/KLa4/KLa5 each {0,175,350}; recycle {0,2.5,5}; 81 critic evaluations per selected real state",
        "interpretation": "These are learned Q estimates, not physical counterfactual rollouts. If high-aeration actions receive higher predicted cost or worse Lagrangian score, the critic can reinforce collapse despite high dual variables.",
        "summaries": summaries,
    })
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
