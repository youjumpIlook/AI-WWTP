"""Adaptive Lagrangian SAC with explicit cost replay and twin cost critics.

The primal-dual structure follows Sobhani et al. (2026), Algorithm 1. The use
of the first online cost critic in the actor and dual updates is an explicit
project implementation choice because the paper does not specify a twin-
online-critic reduction for those two updates.
"""
from __future__ import annotations

from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Type

import numpy as np
import torch as th
import torch.nn.functional as F
from gymnasium import spaces
from stable_baselines3 import SAC
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.type_aliases import ReplayBufferSamples
from stable_baselines3.common.utils import polyak_update
from torch import nn


class CostReplayBufferSamples(NamedTuple):
    observations: th.Tensor
    actions: th.Tensor
    next_observations: th.Tensor
    dones: th.Tensor
    rewards: th.Tensor
    costs: th.Tensor


class CostReplayBuffer(ReplayBuffer):
    """Replay buffer that stores ``info['cost']`` aligned with each transition."""

    def __init__(self, *args, n_costs: int = 2, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if n_costs < 1:
            raise ValueError("n_costs must be positive")
        self.n_costs = int(n_costs)
        self.costs = np.zeros((self.buffer_size, self.n_envs, self.n_costs), dtype=np.float32)

    def add(
        self,
        obs: np.ndarray,
        next_obs: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        done: np.ndarray,
        infos: List[Dict[str, Any]],
    ) -> None:
        if len(infos) != self.n_envs:
            raise ValueError("Expected one info dictionary per environment")
        cost_rows = []
        for info in infos:
            if "cost" not in info:
                raise KeyError("CostReplayBuffer requires info['cost']")
            cost = np.asarray(info["cost"], dtype=np.float32).reshape(-1)
            if cost.shape != (self.n_costs,) or not np.isfinite(cost).all():
                raise ValueError(f"Each cost must be finite with shape ({self.n_costs},)")
            cost_rows.append(cost)
        position = self.pos
        super().add(obs, next_obs, action, reward, done, infos)
        self.costs[position] = np.asarray(cost_rows, dtype=np.float32).reshape(self.n_envs, self.n_costs)

    def _get_samples(self, batch_inds: np.ndarray, env: Optional[Any] = None) -> CostReplayBufferSamples:
        # Draw environment indices once so observations, actions and costs stay aligned.
        env_indices = np.random.randint(0, high=self.n_envs, size=(len(batch_inds),))
        if self.optimize_memory_usage:
            next_obs = self._normalize_obs(
                self.observations[(batch_inds + 1) % self.buffer_size, env_indices, :], env,
            )
        else:
            next_obs = self._normalize_obs(self.next_observations[batch_inds, env_indices, :], env)
        data = (
            self._normalize_obs(self.observations[batch_inds, env_indices, :], env),
            self.actions[batch_inds, env_indices, :],
            next_obs,
            (self.dones[batch_inds, env_indices] * (1 - self.timeouts[batch_inds, env_indices])).reshape(-1, 1),
            self._normalize_reward(self.rewards[batch_inds, env_indices].reshape(-1, 1), env),
            self.costs[batch_inds, env_indices, :],
        )
        return CostReplayBufferSamples(*tuple(map(self.to_torch, data)))


def soft_reward_target(
    reward: th.Tensor,
    next_q_min: th.Tensor,
    next_log_prob: th.Tensor,
    ent_coef: th.Tensor,
    done: th.Tensor,
    gamma: float,
    reward_scale: float,
) -> th.Tensor:
    """Maximum-entropy reward target with an explicit algorithm-input scale."""
    next_soft_q = next_q_min - ent_coef * next_log_prob.reshape(-1, 1)
    return float(reward_scale) * reward + (1.0 - done) * float(gamma) * next_soft_q


def conservative_cost_target(
    cost: th.Tensor,
    next_q1: th.Tensor,
    next_q2: th.Tensor,
    done: th.Tensor,
    gamma_c: float,
) -> th.Tensor:
    """Cost Bellman target using the larger target cost Q and timeout-aware done."""
    return cost + (1.0 - done) * float(gamma_c) * th.maximum(next_q1, next_q2)


def lagrangian_actor_loss(
    ent_coef: th.Tensor,
    log_prob: th.Tensor,
    min_reward_q: th.Tensor,
    online_cost_q: th.Tensor,
    dual_variables: th.Tensor,
) -> th.Tensor:
    """SAC actor minimization loss plus ``sum_i lambda_i Q_ci``."""
    penalty = (online_cost_q * dual_variables.reshape(1, -1)).sum(dim=1, keepdim=True)
    return (ent_coef * log_prob - min_reward_q + penalty).mean()


def projected_dual_update(
    dual_variables: Sequence[float] | np.ndarray,
    predicted_costs: np.ndarray,
    budgets: Sequence[float] | np.ndarray,
    learning_rate: float,
) -> np.ndarray:
    """Projected ascent using the replay minibatch mean predicted cost."""
    current = np.asarray(dual_variables, dtype=np.float64).reshape(-1)
    budget = np.asarray(budgets, dtype=np.float64).reshape(-1)
    predicted = np.asarray(predicted_costs, dtype=np.float64)
    if predicted.ndim != 2 or predicted.shape[1] != current.size:
        raise ValueError("predicted_costs must have shape (batch,n_costs)")
    if current.shape != budget.shape or not np.isfinite(predicted).all():
        raise ValueError("Dual variables, budgets and predicted costs are inconsistent")
    mean_cost = predicted.mean(axis=0)
    return np.maximum(0.0, current + float(learning_rate) * (mean_cost - budget))


class ALSAC(SAC):
    """SAC with one twin cost-critic pair and one nonnegative dual per constraint."""

    def __init__(
        self,
        policy: Any,
        env: Any,
        *,
        n_costs: int = 2,
        cost_budgets: Optional[Sequence[float]] = None,
        cost_gamma: float = 0.90,
        dual_learning_rate: float = 0.001,
        dual_initial: Sequence[float] | float = 0.0,
        reward_scale: float = 1.0,
        dual_estimator: str = "replay_batch",
        dual_initial_observation: Optional[np.ndarray] = None,
        dual_initial_action_samples: int = 32,
        replay_buffer_class: Type[ReplayBuffer] = CostReplayBuffer,
        replay_buffer_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        self.n_costs = int(n_costs)
        # SB3.load constructs with only policy/env and restores custom data before
        # _setup_model; None is therefore a load-only placeholder, not a budget.
        self.cost_budgets = (
            np.zeros(self.n_costs, dtype=np.float64) if cost_budgets is None
            else np.asarray(cost_budgets, dtype=np.float64).reshape(-1)
        )
        if self.cost_budgets.shape != (self.n_costs,) or not np.isfinite(self.cost_budgets).all():
            raise ValueError("cost_budgets must contain one finite value per constraint")
        if not 0.0 <= cost_gamma <= 1.0 or dual_learning_rate <= 0.0:
            raise ValueError("Invalid cost discount or dual learning rate")
        self.cost_gamma = float(cost_gamma)
        self.dual_learning_rate = float(dual_learning_rate)
        if not np.isfinite(reward_scale) or reward_scale <= 0:
            raise ValueError("reward_scale must be positive and finite")
        if dual_estimator not in {"replay_batch", "initial_state"}:
            raise ValueError("dual_estimator must be 'replay_batch' or 'initial_state'")
        if dual_initial_action_samples < 1:
            raise ValueError("dual_initial_action_samples must be positive")
        self.reward_scale = float(reward_scale)
        self.dual_estimator = str(dual_estimator)
        self.dual_initial_observation = (
            None if dual_initial_observation is None else np.asarray(dual_initial_observation, dtype=np.float32).copy()
        )
        self.dual_initial_action_samples = int(dual_initial_action_samples)
        if np.isscalar(dual_initial):
            self.dual_variables = np.full(self.n_costs, float(dual_initial), dtype=np.float64)
        else:
            self.dual_variables = np.asarray(dual_initial, dtype=np.float64).reshape(-1)
        if self.dual_variables.shape != (self.n_costs,) or (self.dual_variables < 0).any():
            raise ValueError("Initial dual variables must be nonnegative with one value per cost")
        replay_kwargs = dict(replay_buffer_kwargs or {})
        replay_kwargs["n_costs"] = self.n_costs
        super().__init__(
            policy,
            env,
            replay_buffer_class=replay_buffer_class,
            replay_buffer_kwargs=replay_kwargs,
            **kwargs,
        )

    def _setup_model(self) -> None:
        super()._setup_model()
        if not isinstance(self.replay_buffer, CostReplayBuffer):
            raise TypeError("ALSAC requires CostReplayBuffer")
        if self.replay_buffer.n_costs != self.n_costs:
            raise ValueError("Replay and model cost counts differ")
        self.cost_critics = nn.ModuleList([
            self.policy.make_critic(features_extractor=None) for _ in range(self.n_costs)
        ])
        self.cost_critic_targets = nn.ModuleList([
            self.policy.make_critic(features_extractor=None) for _ in range(self.n_costs)
        ])
        for online, target in zip(self.cost_critics, self.cost_critic_targets):
            if len(online.q_networks) != 2 or len(target.q_networks) != 2:
                raise AssertionError("Each constraint must have exactly two cost critics")
            target.load_state_dict(online.state_dict())
        self.cost_critic_targets.train(False)
        parameters = [parameter for critic in self.cost_critics for parameter in critic.parameters()]
        self.cost_critic_optimizer = self.policy.optimizer_class(
            parameters,
            lr=self.lr_schedule(1),
            **self.policy.optimizer_kwargs,
        )

    def _get_torch_save_params(self):
        state_dicts, torch_variables = super()._get_torch_save_params()
        return state_dicts + ["cost_critics", "cost_critic_targets", "cost_critic_optimizer"], torch_variables

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        self.policy.set_training_mode(True)
        self.cost_critics.train(True)
        self.cost_critic_targets.train(False)
        optimizers = [self.actor.optimizer, self.critic.optimizer, self.cost_critic_optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers.append(self.ent_coef_optimizer)
        self._update_learning_rate(optimizers)

        ent_coef_losses, ent_coefs, actor_losses, critic_losses = [], [], [], []
        cost_critic_losses, dual_means, cost_q_means = [], [], []
        for gradient_step in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            if self.use_sde:
                self.actor.reset_noise()
            actions_pi, log_prob = self.actor.action_log_prob(replay_data.observations)
            log_prob = log_prob.reshape(-1, 1)

            ent_coef_loss = None
            if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                ent_coef = th.exp(self.log_ent_coef.detach())
                ent_coef_loss = -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean()
                ent_coef_losses.append(ent_coef_loss.item())
            else:
                ent_coef = self.ent_coef_tensor
            ent_coefs.append(ent_coef.item())
            if ent_coef_loss is not None:
                self.ent_coef_optimizer.zero_grad()
                ent_coef_loss.backward()
                self.ent_coef_optimizer.step()

            with th.no_grad():
                next_actions, next_log_prob = self.actor.action_log_prob(replay_data.next_observations)
                next_q_values = th.cat(self.critic_target(replay_data.next_observations, next_actions), dim=1)
                next_q_values, _ = th.min(next_q_values, dim=1, keepdim=True)
                target_q_values = soft_reward_target(
                    replay_data.rewards, next_q_values, next_log_prob, ent_coef,
                    replay_data.dones, self.gamma, self.reward_scale,
                )
                cost_targets = []
                for index, target_critic in enumerate(self.cost_critic_targets):
                    next_costs = target_critic(replay_data.next_observations, next_actions)
                    cost_targets.append(conservative_cost_target(
                        replay_data.costs[:, index:index + 1], next_costs[0], next_costs[1],
                        replay_data.dones, self.cost_gamma,
                    ))

            current_q_values = self.critic(replay_data.observations, replay_data.actions)
            critic_loss = 0.5 * sum(F.mse_loss(current_q, target_q_values) for current_q in current_q_values)
            critic_losses.append(critic_loss.item())
            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()

            cost_losses = []
            for index, cost_critic in enumerate(self.cost_critics):
                current_costs = cost_critic(replay_data.observations, replay_data.actions)
                cost_losses.extend(F.mse_loss(current_q, cost_targets[index]) for current_q in current_costs)
            cost_critic_loss = 0.5 * sum(cost_losses)
            cost_critic_losses.append(cost_critic_loss.item())
            self.cost_critic_optimizer.zero_grad()
            cost_critic_loss.backward()
            self.cost_critic_optimizer.step()

            q_values_pi = th.cat(self.critic(replay_data.observations, actions_pi), dim=1)
            min_qf_pi, _ = th.min(q_values_pi, dim=1, keepdim=True)
            online_cost_q = th.cat([
                critic(replay_data.observations, actions_pi)[0] for critic in self.cost_critics
            ], dim=1)
            dual_tensor = th.as_tensor(self.dual_variables, dtype=online_cost_q.dtype, device=self.device)
            actor_loss = lagrangian_actor_loss(ent_coef, log_prob, min_qf_pi, online_cost_q, dual_tensor)
            actor_losses.append(actor_loss.item())
            self.actor.optimizer.zero_grad()
            actor_loss.backward()
            self.actor.optimizer.step()

            with th.no_grad():
                if self.dual_estimator == "initial_state":
                    if self.dual_initial_observation is None:
                        raise ValueError("initial_state dual estimator requires dual_initial_observation")
                    initial_obs = np.asarray(self.dual_initial_observation, dtype=np.float32)
                    if initial_obs.shape == self.observation_space.shape:
                        initial_obs = initial_obs[None, ...]
                    if initial_obs.shape != (1, *self.observation_space.shape):
                        raise ValueError("dual_initial_observation has an incompatible shape")
                    initial_obs = np.repeat(initial_obs, self.dual_initial_action_samples, axis=0)
                    initial_tensor = self.policy.obs_to_tensor(initial_obs)[0]
                    initial_actions, _ = self.actor.action_log_prob(initial_tensor)
                    dual_cost_q = th.cat([
                        critic(initial_tensor, initial_actions)[0] for critic in self.cost_critics
                    ], dim=1).cpu().numpy()
                else:
                    dual_cost_q = th.cat([
                        critic(replay_data.observations, replay_data.actions)[0] for critic in self.cost_critics
                    ], dim=1).cpu().numpy()
            self.dual_variables = projected_dual_update(
                self.dual_variables, dual_cost_q, self.cost_budgets, self.dual_learning_rate,
            )
            dual_means.append(self.dual_variables.copy())
            cost_q_means.append(dual_cost_q.mean(axis=0))

            if gradient_step % self.target_update_interval == 0:
                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                for online, target in zip(self.cost_critics, self.cost_critic_targets):
                    polyak_update(online.parameters(), target.parameters(), self.tau)
                polyak_update(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)

        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/ent_coef", np.mean(ent_coefs))
        self.logger.record("train/actor_loss", np.mean(actor_losses))
        self.logger.record("train/critic_loss", np.mean(critic_losses))
        self.logger.record("train/cost_critic_loss", np.mean(cost_critic_losses))
        self.logger.record("train/dual_variables", np.mean(dual_means, axis=0))
        self.logger.record("train/cost_q_mean", np.mean(cost_q_means, axis=0))
        if ent_coef_losses:
            self.logger.record("train/ent_coef_loss", np.mean(ent_coef_losses))
