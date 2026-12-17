from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import os
import random
import threading
import time
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # pragma: no cover - tensorboard may be absent on the robot host
    SummaryWriter = None

try:
    from .config import SAC_CFG, TASK_CFG, PlaceTaskConfig, SACConfig
    from .audio_reward import (
        MMAudioCollisionWorker,
        analyze_collision_audio,
        apply_audio_terminal_reward,
        attach_audio_observations,
        build_background_audio_timeline,
        cleanup_audio_artifacts,
        clip_key_segment,
        write_clip_collision_json,
    )
    from .cem import GentleCEMRefiner, LocalCEMRefiner
    from .env import AdaptivePlaceEnv
    from .gate_reward import set_flat_source_override, set_flat_tighten_progress, set_gate_stabilized
    from .networks import GaussianActor, SharedEncoder, TwinQNetwork, init_weights, obs_to_tensors
    from .replay_buffer import ReplayBuffer
except ImportError:
    from config import SAC_CFG, TASK_CFG, PlaceTaskConfig, SACConfig
    from audio_reward import (
        MMAudioCollisionWorker,
        analyze_collision_audio,
        apply_audio_terminal_reward,
        attach_audio_observations,
        build_background_audio_timeline,
        cleanup_audio_artifacts,
        clip_key_segment,
        write_clip_collision_json,
    )
    from cem import GentleCEMRefiner, LocalCEMRefiner
    from env import AdaptivePlaceEnv
    from gate_reward import set_flat_source_override, set_flat_tighten_progress, set_gate_stabilized
    from networks import GaussianActor, SharedEncoder, TwinQNetwork, init_weights, obs_to_tensors
    from replay_buffer import ReplayBuffer


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SUCCESS_GATE_LEVEL = 4


def _unwrap(module: torch.nn.Module) -> torch.nn.Module:
    return module.module if isinstance(module, torch.nn.DataParallel) else module


def _portable_state_dict(module: torch.nn.Module) -> dict:
    return _unwrap(module).state_dict()


def _strip_module_prefix(state_dict: dict) -> dict:
    if not state_dict:
        return state_dict
    if all(str(k).startswith("module.") for k in state_dict.keys()):
        return {str(k)[7:]: v for k, v in state_dict.items()}
    return state_dict


def _load_portable_state_dict(module: torch.nn.Module, state_dict: dict):
    _unwrap(module).load_state_dict(_strip_module_prefix(state_dict))


def _maybe_data_parallel(module: torch.nn.Module) -> torch.nn.Module:
    module = module.to(DEVICE)
    if torch.cuda.is_available() and torch.cuda.device_count() > 1:
        return torch.nn.DataParallel(module)
    return module


def _actor_sample(
    actor: torch.nn.Module,
    feat: torch.Tensor,
    log_prob_start_dim: int = 0,
    log_prob_dims: tuple[int, ...] | None = None,
):
    mean, log_std = actor(feat)
    std = log_std.exp()
    normal = torch.distributions.Normal(mean, std)
    x_t = normal.rsample()
    action = torch.tanh(x_t)
    log_prob = normal.log_prob(x_t) - torch.log(1.0 - action.pow(2) + 1e-6)
    if log_prob_dims is not None:
        dim_idx = torch.as_tensor(log_prob_dims, dtype=torch.long, device=log_prob.device)
        log_prob = log_prob.index_select(-1, dim_idx)
    elif int(log_prob_start_dim) > 0:
        log_prob = log_prob[:, int(log_prob_start_dim) :]
    log_prob = log_prob.sum(dim=-1, keepdim=True)
    deterministic = torch.tanh(mean)
    return action, log_prob, deterministic


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> float:
    with torch.no_grad():
        mask = mask.to(dtype=values.dtype)
        denom = mask.sum()
        if float(denom.detach().cpu()) <= 0.0:
            return 0.0
        return float(((values * mask).sum() / denom).detach().cpu())


class StableCEMRefiner:
    """Disabled stub retained solely for checkpoint backward compatibility."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.enabled = False
        self.active = False
        self.mean = np.zeros(2, dtype=np.float32)
        self.std = np.full(2, 0.035, dtype=np.float32)
        self.pending: dict[int, np.ndarray] = {}
        self.archive: list[dict] = []
        self.best_residual: np.ndarray | None = None
        self.best_score = float("inf")
        self.update_count = 0

    def activate(self, *, reset: bool = False):
        pass

    def deactivate(self):
        self.active = False

    def sample_for_episodes(self, episodes: list[int]) -> dict[int, np.ndarray]:
        return {}

    def update_from_audio_result(self, *args, **kwargs) -> dict | None:
        return None

    def record(self, *args, **kwargs) -> dict:
        return {}

    def state_dict(self) -> dict:
        return {"enabled": False, "active": False}

    def load_state_dict(self, state: dict | None):
        pass


class SACAgent:
    def __init__(self, task_cfg: PlaceTaskConfig = TASK_CFG, sac_cfg: SACConfig = SAC_CFG):
        self.task_cfg = task_cfg
        self.sac_cfg = sac_cfg

        actor_encoder = SharedEncoder()
        actor = GaussianActor(actor_encoder.feat_dim, task_cfg.action_dim)
        critic_encoder = SharedEncoder()
        critic = TwinQNetwork(critic_encoder.feat_dim, task_cfg.action_dim)
        target_critic_encoder = SharedEncoder()
        target_critic = TwinQNetwork(target_critic_encoder.feat_dim, task_cfg.action_dim)

        self.actor_encoder = actor_encoder
        self.actor = actor
        self.critic_encoder = critic_encoder
        self.critic = critic
        self.target_critic_encoder = target_critic_encoder
        self.target_critic = target_critic
        self.actor_encoder.apply(init_weights)
        self.actor.apply(init_weights)
        self.critic_encoder.apply(init_weights)
        self.critic.apply(init_weights)
        self.target_critic_encoder.load_state_dict(self.critic_encoder.state_dict())
        self.target_critic.load_state_dict(self.critic.state_dict())

        self.actor_encoder = _maybe_data_parallel(self.actor_encoder)
        self.actor = _maybe_data_parallel(self.actor)
        self.critic_encoder = _maybe_data_parallel(self.critic_encoder)
        self.critic = _maybe_data_parallel(self.critic)
        self.target_critic_encoder = _maybe_data_parallel(self.target_critic_encoder)
        self.target_critic = _maybe_data_parallel(self.target_critic)
        self.data_parallel = torch.cuda.is_available() and torch.cuda.device_count() > 1
        self.parallel_devices = list(range(torch.cuda.device_count())) if self.data_parallel else [0]

        initial_alpha = max(float(getattr(sac_cfg, "initial_alpha", 1.0)), 1e-8)
        self.log_alpha = torch.tensor(
            [float(np.log(initial_alpha))],
            requires_grad=True,
            device=DEVICE,
        )
        self.target_entropy = -float(task_cfg.action_dim) * sac_cfg.target_entropy_scale
        self.alpha_warmup_updates = sac_cfg.alpha_warmup_episodes * sac_cfg.updates_per_episode

        dim_weights_str = getattr(sac_cfg, "bc_dim_weights", "1.0,1.0,1.0,1.0")
        dim_weights_list = [float(x.strip()) for x in dim_weights_str.split(",")]
        assert len(dim_weights_list) == task_cfg.action_dim, (
            f"bc_dim_weights must have {task_cfg.action_dim} values, got {len(dim_weights_list)}"
        )
        self.bc_dim_weights = torch.tensor(dim_weights_list, dtype=torch.float32, device=DEVICE)

        self.opt_actor = optim.Adam(
            list(self.actor_encoder.parameters()) + list(self.actor.parameters()),
            lr=sac_cfg.lr_actor,
        )
        self.opt_critic = optim.Adam(
            list(self.critic_encoder.parameters()) + list(self.critic.parameters()),
            lr=sac_cfg.lr_critic,
        )
        self.opt_alpha = optim.Adam([self.log_alpha], lr=sac_cfg.lr_alpha)

        self.replay = ReplayBuffer(sac_cfg.replay_capacity, sac_cfg)
        self.total_updates = 0
        self.ep_rewards: list[float] = []
        self.actor_losses: list[float] = []
        self.critic_losses: list[float] = []
        self.alpha_vals: list[float] = []
        self.successes: list[float] = []
        self.flat_refine_frozen = False
        self.flat_refine_train_dims = (1, 2)
        self.flat_refine_frozen_dims = (0, 3)
        self._configure_flat_refine_dims()
        self.flat_refine_release_gate_margin = float(getattr(task_cfg, "flat_refine_release_gate_margin", 0.0))
        self.height_frozen = False
        self.frozen_height_actor_encoder: torch.nn.Module | None = None
        self.frozen_height_actor: torch.nn.Module | None = None
        # Descent/release bias baked from the gentle CEM at freeze time. The
        # gentle CEM presses the policy lower during discovery; without this,
        # freezing the bare actor loses the descent and the object pops back up.
        self.frozen_height_bias = np.zeros(2, dtype=np.float32)
        self.cem_refiner = LocalCEMRefiner(sac_cfg)
        self.gentle_cem = GentleCEMRefiner(sac_cfg)
        self.stable_cem = StableCEMRefiner(sac_cfg)
        self._cem_best_obs_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._cem_best_actions: torch.Tensor | None = None

    def clear_cem_best_trajectory(self) -> None:
        self._cem_best_obs_tensors = None
        self._cem_best_actions = None

    def set_cem_best_trajectory(self, transitions: list[tuple[dict, np.ndarray]]) -> None:
        if not transitions:
            self.clear_cem_best_trajectory()
            return
        obs_batch = {
            "visual": np.stack([obs["visual"] for obs, _ in transitions]),
            "audio": np.stack([obs["audio"] for obs, _ in transitions]),
            "state": np.stack([obs["state"] for obs, _ in transitions]),
            "gripper": np.stack([obs["gripper"] for obs, _ in transitions]),
        }
        vis, aud, st, grip = obs_to_tensors(obs_batch, DEVICE)
        vis, aud, st, grip = self._apply_input_modality_mask(vis, aud, st, grip)
        act = torch.as_tensor(
            np.stack([np.asarray(a, dtype=np.float32) for _, a in transitions]),
            dtype=torch.float32,
            device=DEVICE,
        )
        self._cem_best_obs_tensors = (vis, aud, st, grip)
        self._cem_best_actions = act

    def _configure_flat_refine_dims(self):
        if bool(getattr(self.task_cfg, "paper_g2s_curriculum", False)):
            # Sound2Place stage 2 keeps release height and the gripper gate
            # trainable while activating roll and pitch.
            self.flat_refine_train_dims = (0, 1, 2, 3)
            self.flat_refine_frozen_dims = ()
            return
        if bool(getattr(self.task_cfg, "mujoco_gentle_stable_reward", False)):
            # Privileged-physics baseline freezes only the discovered low-height action.
            # Release must remain trainable; otherwise a low-drop sample with a
            # closed frozen gate collapses the stable phase into no-release.
            self.flat_refine_train_dims = (1, 2, 3)
            self.flat_refine_frozen_dims = (0,)
        elif bool(getattr(self.sac_cfg, "flat_refine_train_release_gate", False)):
            self.flat_refine_train_dims = (1, 2, 3)
            self.flat_refine_frozen_dims = (0,)
        else:
            self.flat_refine_train_dims = (1, 2)
            self.flat_refine_frozen_dims = (0, 3)

    def _active_log_prob_dims(self) -> tuple[int, ...] | None:
        if bool(getattr(self.task_cfg, "paper_g2s_curriculum", False)):
            return (0, 1, 2, 3) if self.flat_refine_frozen else (0, 3)
        return self.flat_refine_train_dims if self.flat_refine_frozen else None

    def _target_entropy(self) -> float:
        if bool(getattr(self.task_cfg, "paper_g2s_curriculum", False)):
            # Target entropy is -4 in the gentle stage and -2 in
            # the stable stage, independent of the active-action mask.
            return -2.0 if self.flat_refine_frozen else -4.0
        active_dims = self._active_log_prob_dims()
        action_dims = len(active_dims) if active_dims is not None else int(self.task_cfg.action_dim)
        return -float(action_dims) * float(self.sac_cfg.target_entropy_scale)

    def _apply_g2s_action_mask(self, action: torch.Tensor) -> torch.Tensor:
        """Restrict stage 1 to [delta_z, 0, 0, gate] as in the paper."""
        if not bool(getattr(self.task_cfg, "paper_g2s_curriculum", False)):
            return action
        if self.flat_refine_frozen:
            return action
        masked = action.clone()
        masked[:, 1:3] = 0.0
        return masked

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp().clamp_min(float(self.sac_cfg.min_alpha))

    @torch.no_grad()
    def select_action(
        self,
        obs: dict,
        deterministic: bool = False,
        cem_residual: np.ndarray | None = None,
    ) -> np.ndarray:
        residuals = (
            None
            if cem_residual is None
            else np.asarray(cem_residual, dtype=np.float32).reshape(1, self.cem_refiner.action_dim)
        )
        return self.select_actions([obs], deterministic=deterministic, cem_residuals=residuals)[0]

    @torch.no_grad()
    def select_actions(
        self,
        obs_list: list[dict],
        deterministic: bool = False,
        cem_residuals: np.ndarray | None = None,
        gentle_cem_residuals: np.ndarray | None = None,
        stable_cem_residuals: np.ndarray | None = None,
    ) -> np.ndarray:
        if not obs_list:
            return np.empty((0, self.task_cfg.action_dim), dtype=np.float32)
        obs_batch = {
            "visual": np.stack([obs["visual"] for obs in obs_list]),
            "audio": np.stack([obs["audio"] for obs in obs_list]),
            "state": np.stack([obs["state"] for obs in obs_list]),
            "gripper": np.stack([obs["gripper"] for obs in obs_list]),
        }
        visual, audio, state, gripper = obs_to_tensors(obs_batch, DEVICE)
        visual, audio, state, gripper = self._apply_input_modality_mask(visual, audio, state, gripper)
        feat = self.actor_encoder(visual, audio, state, gripper)
        cem_guided = (
            (cem_residuals is not None and self.flat_refine_frozen)
            or (gentle_cem_residuals is not None and not self.flat_refine_frozen)
        )
        if deterministic or cem_guided:
            _, _, action = _actor_sample(self.actor, feat)
        else:
            action, _, _ = _actor_sample(self.actor, feat)
        action = self._apply_frozen_height_action(action, visual, audio, state, gripper)
        action = self._apply_g2s_action_mask(action)
        action_np = action.cpu().numpy().astype(np.float32)
        if cem_residuals is not None and self.flat_refine_frozen:
            if bool(getattr(self.sac_cfg, "cem_refine_use_frozen_baseline", False)):
                frozen_action = self._frozen_reference_action(visual, audio, state, gripper)
                if frozen_action is not None:
                    frozen_np = frozen_action.cpu().numpy().astype(np.float32)
                    # Use the frozen actor as the pose baseline for CEM, but
                    # keep release_gate from the live actor so flat refine can
                    # learn to open instead of inheriting a stale closed gate.
                    action_np[:, :3] = frozen_np[:, :3]
            residuals = np.asarray(cem_residuals, dtype=np.float32)
            expected_dim = 4 if bool(getattr(self.task_cfg, "paper_g2s_curriculum", False)) else 2
            if residuals.shape != (len(obs_list), expected_dim):
                raise ValueError(
                    f"cem_residuals must have shape {(len(obs_list), expected_dim)}, got {residuals.shape}"
                )
            if bool(getattr(self.task_cfg, "paper_g2s_curriculum", False)):
                scaled_residuals = residuals.copy()
                dz_gate_scale = float(np.clip(getattr(self.sac_cfg, "stage2_dz_gate_scale", 0.50), 0.0, 1.0))
                scaled_residuals[:, 0] *= dz_gate_scale
                scaled_residuals[:, 3] *= dz_gate_scale
                action_np = np.clip(action_np + scaled_residuals, -1.0, 1.0)
            elif bool(getattr(self.sac_cfg, "flat_refine_absolute_tool_tilt", True)):
                action_np[:, 1:3] = np.clip(residuals, -1.0, 1.0)
            else:
                action_np[:, 1:3] = np.clip(action_np[:, 1:3] + residuals, -1.0, 1.0)
        if gentle_cem_residuals is not None and not self.flat_refine_frozen:
            gz = np.asarray(gentle_cem_residuals, dtype=np.float32).reshape(-1, 2)
            gz[:, 0] = np.minimum(gz[:, 0], 0.0)
            action_np[:, 0] = np.clip(action_np[:, 0] + gz[:, 0], -1.0, 1.0)
            action_np[:, 3] = np.clip(action_np[:, 3] + gz[:, 1], -1.0, 1.0)
        if stable_cem_residuals is not None and self.flat_refine_frozen:
            # Stable CEM refines roll/pitch on top of flat audio CEM (both active in frozen phase)
            stable_res = np.asarray(stable_cem_residuals, dtype=np.float32).reshape(-1, 2)
            if stable_res.shape != (len(obs_list), 2):
                raise ValueError(f"stable_cem_residuals must have shape {(len(obs_list), 2)}, got {stable_res.shape}")
            action_np[:, 1:3] = np.clip(action_np[:, 1:3] + stable_res, -1.0, 1.0)
        return action_np

    def update(self) -> dict[str, float] | None:
        if len(self.replay) < self.sac_cfg.batch_size:
            return None

        batch = self.replay.sample(self.sac_cfg.batch_size)
        visual, audio, state, gripper = obs_to_tensors(batch["obs"], DEVICE)
        next_visual, next_audio, next_state, next_gripper = obs_to_tensors(batch["next_obs"], DEVICE)
        visual, audio, state, gripper = self._apply_input_modality_mask(visual, audio, state, gripper)
        next_visual, next_audio, next_state, next_gripper = self._apply_input_modality_mask(
            next_visual,
            next_audio,
            next_state,
            next_gripper,
        )
        raw_audio = audio
        audio = self._maybe_drop_audio(audio)
        next_audio = self._maybe_drop_audio(next_audio)
        actions = torch.as_tensor(batch["action"], dtype=torch.float32, device=DEVICE)
        bc_actions = torch.as_tensor(batch.get("bc_action", batch["action"]), dtype=torch.float32, device=DEVICE)
        rewards = torch.as_tensor(batch["reward"], dtype=torch.float32, device=DEVICE).unsqueeze(-1)
        dones = torch.as_tensor(batch["done"], dtype=torch.float32, device=DEVICE).unsqueeze(-1)
        demos = torch.as_tensor(batch.get("demo", np.zeros_like(batch["reward"])), dtype=torch.float32, device=DEVICE).unsqueeze(-1)
        demo_count_raw = demos.sum()

        with torch.no_grad():
            next_actor_feat = self.actor_encoder(next_visual, next_audio, next_state, next_gripper)
            next_action, next_log_prob, _ = _actor_sample(
                self.actor,
                next_actor_feat,
                log_prob_dims=self._active_log_prob_dims(),
            )
            next_action = self._apply_frozen_height_action(
                next_action,
                next_visual,
                next_audio,
                next_state,
                next_gripper,
            )
            next_action = self._apply_g2s_action_mask(next_action)
            next_critic_feat = self.target_critic_encoder(next_visual, next_audio, next_state, next_gripper)
            q1_next, q2_next = self.target_critic(next_critic_feat, next_action)
            min_q_next = torch.min(q1_next, q2_next) - self.alpha * next_log_prob
            target_q = rewards + self.sac_cfg.gamma * (1.0 - dones) * min_q_next

        critic_feat = self.critic_encoder(visual, audio, state, gripper)
        q1, q2 = self.critic(critic_feat, actions)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)

        self.opt_critic.zero_grad(set_to_none=True)
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.critic_encoder.parameters()) + list(self.critic.parameters()),
            self.sac_cfg.grad_clip_norm,
        )
        self.opt_critic.step()

        for p in self.critic.parameters():
            p.requires_grad_(False)

        actor_feat = self.actor_encoder(visual, audio, state, gripper)
        sampled_action, log_prob, _ = _actor_sample(
            self.actor,
            actor_feat,
            log_prob_dims=self._active_log_prob_dims(),
        )
        mean, _ = self.actor(actor_feat)
        bare_deterministic_action = torch.tanh(mean)
        deterministic_action = bare_deterministic_action
        sampled_action = self._apply_frozen_height_action(sampled_action, visual, audio, state, gripper)
        sampled_action = self._apply_g2s_action_mask(sampled_action)
        deterministic_action = self._apply_frozen_height_action(
            deterministic_action,
            visual,
            audio,
            state,
            gripper,
        )
        deterministic_action = self._apply_g2s_action_mask(deterministic_action)
        with torch.no_grad():
            critic_feat_detached = self.critic_encoder(visual, audio, state, gripper)
        q1_pi, q2_pi = self.critic(critic_feat_detached, sampled_action)
        min_q_pi = torch.min(q1_pi, q2_pi)
        sac_actor_loss = (self.alpha.detach() * log_prob - min_q_pi).mean()
        demo_count = demo_count_raw.clamp_min(1.0)
        bc_loss = self._bc_loss(deterministic_action, bc_actions, demos, demo_count)
        zero_audio_action = self._deterministic_action(
            visual,
            torch.zeros_like(raw_audio),
            state,
            gripper,
        )
        zero_audio_action = self._apply_frozen_height_action(
            zero_audio_action,
            visual,
            torch.zeros_like(raw_audio),
            state,
            gripper,
        )
        zero_audio_action = self._apply_g2s_action_mask(zero_audio_action)
        bc_zero_audio_loss = self._bc_loss(zero_audio_action, bc_actions, demos, demo_count)
        # Q-filtered absorption: when an executed replay action has higher
        # critic Q-value than the actor's current deterministic output, gently
        # pull the actor toward that in-distribution high-value action on the
        # currently active dimensions. This prevents OOD critic drift and lets
        # the bare actor absorb CEM-discovered corrections without external demos.
        distill_weight = float(getattr(self.sac_cfg, "actor_distill_weight", 0.0))
        if distill_weight > 0.0:
            with torch.no_grad():
                q1_buf, q2_buf = self.critic(critic_feat_detached, actions)
                q_buf = torch.min(q1_buf, q2_buf)
                q1_det, q2_det = self.critic(critic_feat_detached, deterministic_action.detach())
                q_det = torch.min(q1_det, q2_det)
                q_adv_mask = (q_buf > q_det).to(deterministic_action.dtype)
            active_dims = self._active_log_prob_dims()
            if active_dims is not None:
                dim_idx = list(active_dims)
                diff = deterministic_action[:, dim_idx] - actions.detach()[:, dim_idx]
            else:
                diff = deterministic_action - actions.detach()
            per_sample_mse = (diff ** 2).mean(dim=-1, keepdim=True)
            distill_loss = (per_sample_mse * q_adv_mask).sum() / q_adv_mask.sum().clamp_min(1.0)
        else:
            distill_loss = torch.zeros((), device=DEVICE)

        # Online elite self-imitation: when Stage-2 CEM has found a plateau-optimal
        # trajectory, anchor the actor toward that agent-generated trajectory while
        # shifting CEM residuals inversely after the step so actor + residual stays
        # algebraically invariant and converges smoothly to residual -> 0.
        cem_elite_before_det: torch.Tensor | None = None
        cem_elite_loss = torch.zeros((), device=DEVICE)
        if (
            self.flat_refine_frozen
            and self._cem_best_obs_tensors is not None
            and self._cem_best_actions is not None
            and self._cem_best_actions.shape[0] > 0
        ):
            b_vis, b_aud, b_st, b_grip = self._cem_best_obs_tensors
            b_act = self._cem_best_actions
            with torch.no_grad():
                cem_elite_before_det = self._apply_g2s_action_mask(
                    self._apply_frozen_height_action(
                        self._deterministic_action(b_vis, b_aud, b_st, b_grip),
                        b_vis,
                        b_aud,
                        b_st,
                        b_grip,
                    )
                )
            n_elite = int(b_act.shape[0])
            if n_elite > 64:
                idx = torch.randperm(n_elite, device=DEVICE)[:64]
                e_vis, e_aud, e_st, e_grip, e_act = b_vis[idx], b_aud[idx], b_st[idx], b_grip[idx], b_act[idx]
            else:
                e_vis, e_aud, e_st, e_grip, e_act = b_vis, b_aud, b_st, b_grip, b_act
            e_det = self._deterministic_action(e_vis, e_aud, e_st, e_grip)
            e_det = self._apply_frozen_height_action(e_det, e_vis, e_aud, e_st, e_grip)
            e_det = self._apply_g2s_action_mask(e_det)
            cem_elite_loss = F.mse_loss(e_det, e_act)

        actor_loss = sac_actor_loss + self.sac_cfg.bc_loss_weight * (
            bc_loss + float(getattr(self.sac_cfg, "bc_zero_audio_loss_weight", 1.0)) * bc_zero_audio_loss
        ) + distill_weight * distill_loss + 20.0 * cem_elite_loss

        self.opt_actor.zero_grad(set_to_none=True)
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.actor_encoder.parameters()) + list(self.actor.parameters()),
            self.sac_cfg.grad_clip_norm,
        )
        self.opt_actor.step()

        if cem_elite_before_det is not None and self.cem_refiner.active and self._cem_best_obs_tensors is not None:
            b_vis, b_aud, b_st, b_grip = self._cem_best_obs_tensors
            with torch.no_grad():
                cem_elite_after_det = self._apply_g2s_action_mask(
                    self._apply_frozen_height_action(
                        self._deterministic_action(b_vis, b_aud, b_st, b_grip),
                        b_vis,
                        b_aud,
                        b_st,
                        b_grip,
                    )
                )
                delta_a = (cem_elite_after_det - cem_elite_before_det).mean(dim=0).cpu().numpy().astype(np.float32)
            if bool(getattr(self.task_cfg, "paper_g2s_curriculum", False)):
                dz_s = max(1e-4, float(np.clip(getattr(self.sac_cfg, "stage2_dz_gate_scale", 0.50), 0.0, 1.0)))
                scale_vec = np.array([dz_s, 1.0, 1.0, dz_s], dtype=np.float32)
                delta_r = delta_a[: self.cem_refiner.action_dim] / scale_vec[: self.cem_refiner.action_dim]
            else:
                delta_r = delta_a[1:3]
            self.cem_refiner.shift_residuals(delta_r)

        for p in self.critic.parameters():
            p.requires_grad_(True)

        if self.total_updates >= self.alpha_warmup_updates:
            alpha_loss = -(self.log_alpha * (log_prob.detach() + self._target_entropy())).mean()
            self.opt_alpha.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.opt_alpha.step()
            min_log_alpha = float(np.log(max(float(self.sac_cfg.min_alpha), 1e-8)))
            self.log_alpha.data.clamp_(min=min_log_alpha)
        else:
            alpha_loss = torch.tensor(0.0, device=DEVICE)

        self._soft_update()
        self.total_updates += 1
        return {
            "critic_loss": float(critic_loss.detach().cpu()),
            "actor_loss": float(actor_loss.detach().cpu()),
            "sac_actor_loss": float(sac_actor_loss.detach().cpu()),
            "bc_loss": float(bc_loss.detach().cpu()),
            "bc_zero_audio_loss": float(bc_zero_audio_loss.detach().cpu()),
            "bc_batch_count": float(demo_count_raw.detach().cpu()),
            "det_release_gate_mean": float(deterministic_action[:, -1].detach().mean().cpu()),
            "det_release_gate_zero_audio_mean": float(zero_audio_action[:, -1].detach().mean().cpu()),
            "det_release_gate_demo": _masked_mean(deterministic_action[:, -1], demos.squeeze(-1)),
            "det_release_gate_demo_zero_audio": _masked_mean(zero_audio_action[:, -1], demos.squeeze(-1)),
            "demo_release_target": _masked_mean(bc_actions[:, -1], demos.squeeze(-1)),
            "audio_dropout_fraction": float(getattr(self.sac_cfg, "audio_dropout_fraction", 0.0)),
            "alpha_loss": float(alpha_loss.detach().cpu()),
            "alpha": float(self.alpha.detach().cpu()),
            "height_frozen": float(self.height_frozen),
            "flat_refine_frozen": float(self.flat_refine_frozen),
        }

    @torch.no_grad()
    def freeze_height_policy_from_current_actor(self):
        if bool(getattr(self.task_cfg, "paper_g2s_curriculum", False)):
            # Historical code used this transition hook to freeze delta-z.
            # Paper mode uses it only to enter the stable stage: all action
            # dimensions remain live, with roll/pitch newly activated.
            self.flat_refine_frozen = True
            self.height_frozen = False
            # Retain the Stage-1 actor (including any discovered gentle CEM
            # descent/gate bias) as the frozen reference while all four Stage-2
            # action dimensions remain trainable within their stage bounds.
            self.frozen_height_actor_encoder = copy.deepcopy(_unwrap(self.actor_encoder)).to(DEVICE).eval()
            self.frozen_height_actor = copy.deepcopy(_unwrap(self.actor)).to(DEVICE).eval()
            for module in (self.frozen_height_actor_encoder, self.frozen_height_actor):
                for p in module.parameters():
                    p.requires_grad_(False)
            if bool(getattr(self.sac_cfg, "gentle_cem_enable", True)):
                best_res = getattr(self.gentle_cem, "best_residual", None)
                source = best_res if best_res is not None else self.gentle_cem.mean
                bias = np.asarray(source, dtype=np.float32).reshape(2).copy()
                # Clamp inherited Stage-1 descent bias to a smooth speed so Stage 2
                # has vertical room to level large initial tilts before contact
                # without timing out, while preserving Stage-1's release gate bias.
                bias[0] = float(np.clip(bias[0], -0.45, -0.28))
                bias[1] = float(np.clip(bias[1], 0.0, 1.0))
                self.frozen_height_bias = bias
            else:
                self.frozen_height_bias = np.zeros(2, dtype=np.float32)
            self._configure_flat_refine_dims()
            self.replay.enter_flat_refine_mode(
                int(getattr(self.sac_cfg, "flat_refine_replay_retain_recent", 2500))
            )
            if bool(getattr(self.sac_cfg, "gentle_cem_enable", True)):
                self.gentle_cem.deactivate()
                self.gentle_cem.pending.clear()
            if bool(getattr(self.sac_cfg, "cem_refine_enable", False)):
                self.cem_refiner.activate(reset=bool(getattr(self.sac_cfg, "cem_refine_reset_on_best", True)))
            self.clear_cem_best_trajectory()
            return
        if self.flat_refine_frozen:
            self._configure_flat_refine_dims()
            self.replay.enter_flat_refine_mode(int(getattr(self.sac_cfg, "flat_refine_replay_retain_recent", 0)))
            if bool(getattr(self.sac_cfg, "cem_refine_enable", False)) and bool(
                getattr(self.sac_cfg, "cem_refine_after_best", True)
            ):
                self.cem_refiner.activate(reset=False)
            if bool(getattr(self.sac_cfg, "stable_cem_enable", False)) and not bool(
                getattr(self.sac_cfg, "stable_cem_start_after_flat_lock", True)
            ):
                self.stable_cem.activate(reset=False)
            return
        self.frozen_height_actor_encoder = copy.deepcopy(_unwrap(self.actor_encoder)).to(DEVICE).eval()
        self.frozen_height_actor = copy.deepcopy(_unwrap(self.actor)).to(DEVICE).eval()
        for module in (self.frozen_height_actor_encoder, self.frozen_height_actor):
            for p in module.parameters():
                p.requires_grad_(False)
        # Bake the best low-drop CEM descent bias so frozen delta_z keeps the
        # low height that was actually discovered. The running CEM mean can lag
        # behind delayed audio labels, so prefer best_residual when available.
        if bool(getattr(self.sac_cfg, "gentle_cem_enable", True)):
            best_residual = getattr(self.gentle_cem, "best_residual", None)
            best_drop = getattr(self.gentle_cem, "best_drop_height_mm", None)
            use_best = best_residual is not None
            if best_drop is not None:
                try:
                    use_best = float(best_drop) <= float(getattr(self.sac_cfg, "gentle_cem_low_drop_lock_mm", 10.0))
                except (TypeError, ValueError):
                    use_best = best_residual is not None
            source = best_residual if use_best else self.gentle_cem.mean
            self.frozen_height_bias = np.asarray(source, dtype=np.float32).copy()
        else:
            self.frozen_height_bias = np.zeros(2, dtype=np.float32)
        if bool(getattr(self.sac_cfg, "gentle_cem_enable", True)):
            self.gentle_cem.deactivate()
            self.gentle_cem.pending.clear()
        self.flat_refine_frozen = True
        self.height_frozen = True
        self._configure_flat_refine_dims()
        self.replay.enter_flat_refine_mode(int(getattr(self.sac_cfg, "flat_refine_replay_retain_recent", 0)))
        if bool(getattr(self.sac_cfg, "cem_refine_enable", False)) and bool(
            getattr(self.sac_cfg, "cem_refine_after_best", True)
        ):
            self.cem_refiner.activate(reset=bool(getattr(self.sac_cfg, "cem_refine_reset_on_best", True)))
        # Stable CEM activates alongside flat audio CEM after best checkpoint.
        # Both operate on roll/pitch, flat CEM uses audio, stable CEM uses mujoco.
        if bool(getattr(self.sac_cfg, "stable_cem_enable", False)) and not bool(
            getattr(self.sac_cfg, "stable_cem_start_after_flat_lock", True)
        ):
            self.stable_cem.activate(reset=True)

    def _frozen_height_delta(
        self,
        visual: torch.Tensor,
        audio: torch.Tensor,
        state: torch.Tensor,
        gripper: torch.Tensor,
    ) -> torch.Tensor | None:
        if not self.height_frozen or self.frozen_height_actor_encoder is None or self.frozen_height_actor is None:
            return None
        with torch.no_grad():
            feat = self.frozen_height_actor_encoder(visual, audio, state, gripper)
            mean, _ = self.frozen_height_actor(feat)
            return torch.tanh(mean)[:, :1]

    def _apply_frozen_height_action(
        self,
        action: torch.Tensor,
        visual: torch.Tensor,
        audio: torch.Tensor,
        state: torch.Tensor,
        gripper: torch.Tensor,
    ) -> torch.Tensor:
        frozen_action = self._frozen_reference_action(visual, audio, state, gripper)
        if frozen_action is None:
            return action
        frozen_action = frozen_action.to(action.device, dtype=action.dtype)
        if self.flat_refine_frozen:
            if bool(getattr(self.task_cfg, "paper_g2s_curriculum", False)):
                # Paper Stage 2: roll/pitch (dims 1,2) have full authority while
                # delta_z (dim 0) and release_gate (dim 3) start continuously
                # from the Stage-1 policy (including frozen_height_bias) and
                # remain trainable within a reduced range around it.
                scale = float(np.clip(getattr(self.sac_cfg, "stage2_dz_gate_scale", 0.50), 0.0, 1.0))
                bias = getattr(self, "frozen_height_bias", None)
                mixed = action.clone()
                for dim, b_idx in ((0, 0), (3, 1)):
                    if mixed.shape[-1] > dim:
                        b_val = float(bias[b_idx]) if bias is not None and len(bias) > b_idx else 0.0
                        shifted = torch.clamp(action[:, dim] + b_val, -1.0, 1.0)
                        mixed[:, dim] = torch.clamp(
                            frozen_action[:, dim] + scale * (shifted - frozen_action[:, dim]),
                            -1.0,
                            1.0,
                        )
                return mixed
            mixed = action.clone()
            mixed[:, list(self.flat_refine_frozen_dims)] = frozen_action[:, list(self.flat_refine_frozen_dims)]
            margin = max(0.0, float(self.flat_refine_release_gate_margin))
            if margin > 0.0 and 3 in self.flat_refine_frozen_dims and mixed.shape[-1] >= 4:
                mixed[:, 3] = torch.minimum(mixed[:, 3], frozen_action[:, 3] + margin)
            return mixed
        return torch.cat([frozen_action[:, :1], action[:, 1:]], dim=-1)

    def _frozen_reference_action(
        self,
        visual: torch.Tensor,
        audio: torch.Tensor,
        state: torch.Tensor,
        gripper: torch.Tensor,
    ) -> torch.Tensor | None:
        if self.frozen_height_actor_encoder is None or self.frozen_height_actor is None:
            return None
        with torch.no_grad():
            feat = self.frozen_height_actor_encoder(visual, audio, state, gripper)
            mean, _ = self.frozen_height_actor(feat)
            ref = torch.tanh(mean)
            bias = getattr(self, "frozen_height_bias", None)
            if bias is not None and ref.shape[-1] >= 4:
                dz_bias, gate_bias = float(bias[0]), float(bias[1])
                if dz_bias != 0.0 or gate_bias != 0.0:
                    ref = ref.clone()
                    ref[:, 0] = torch.clamp(ref[:, 0] + dz_bias, -1.0, 1.0)
                    ref[:, 3] = torch.clamp(ref[:, 3] + gate_bias, -1.0, 1.0)
            return ref


    def _maybe_drop_audio(self, audio: torch.Tensor) -> torch.Tensor:
        p = float(getattr(self.sac_cfg, "audio_dropout_fraction", 0.0))
        if p <= 0.0 or audio.numel() == 0:
            return audio
        shape = (audio.shape[0],) + (1,) * (audio.dim() - 1)
        keep = (torch.rand(shape, device=audio.device) >= p).to(audio.dtype)
        return audio * keep

    def _apply_input_modality_mask(
        self,
        visual: torch.Tensor,
        audio: torch.Tensor,
        state: torch.Tensor,
        gripper: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mode = str(getattr(self.sac_cfg, "input_modality", "vision_audio")).strip().lower()
        if mode in {"vision_audio", "full", "vision+audio"}:
            return visual, audio, state, gripper
        if mode in {"vision_only", "vision"}:
            return visual, torch.zeros_like(audio), state, gripper
        if mode in {"audio_only", "audio"}:
            return torch.zeros_like(visual), audio, state, gripper
        raise ValueError(
            f"Unsupported input_modality={mode!r}; expected vision_audio, vision_only, or audio_only"
        )

    def _deterministic_action(
        self,
        visual: torch.Tensor,
        audio: torch.Tensor,
        state: torch.Tensor,
        gripper: torch.Tensor,
    ) -> torch.Tensor:
        feat = self.actor_encoder(visual, audio, state, gripper)
        mean, _ = self.actor(feat)
        return torch.tanh(mean)

    def _bc_loss(
        self,
        deterministic_action: torch.Tensor,
        actions: torch.Tensor,
        demos: torch.Tensor,
        demo_count: torch.Tensor,
    ) -> torch.Tensor:
        diff = deterministic_action - actions
        weighted_mse = ((diff ** 2) * self.bc_dim_weights).mean(dim=-1, keepdim=True)
        return (weighted_mse * demos).sum() / demo_count

    def _soft_update(self):
        tau = self.sac_cfg.tau
        for p, pt in zip(self.critic_encoder.parameters(), self.target_critic_encoder.parameters()):
            pt.data.copy_(tau * p.data + (1.0 - tau) * pt.data)
        for p, pt in zip(self.critic.parameters(), self.target_critic.parameters()):
            pt.data.copy_(tau * p.data + (1.0 - tau) * pt.data)

    def save(
        self,
        ep: int,
        checkpoint_dir: str | Path | None = None,
        *,
        name: str | None = None,
        save_buffer: bool = True,
    ):
        ckpt_dir = Path(checkpoint_dir or self.task_cfg.checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        path = ckpt_dir / (name or f"sac_ep{ep}.pt")
        payload = {
            "actor_encoder": _portable_state_dict(self.actor_encoder),
            "actor": _portable_state_dict(self.actor),
            "height_frozen": bool(self.height_frozen),
            "flat_refine_frozen": bool(self.flat_refine_frozen),
            "flat_refine_train_dims": tuple(int(x) for x in self.flat_refine_train_dims),
            "flat_refine_frozen_dims": tuple(int(x) for x in self.flat_refine_frozen_dims),
            "flat_refine_release_gate_margin": float(self.flat_refine_release_gate_margin),
            "frozen_height_bias": np.asarray(self.frozen_height_bias, dtype=np.float32).tolist(),
            "cem_refiner": self.cem_refiner.state_dict(),
            "gentle_cem": self.gentle_cem.state_dict(),
            "frozen_height_actor_encoder": (
                _portable_state_dict(self.frozen_height_actor_encoder)
                if self.frozen_height_actor_encoder is not None
                else None
            ),
            "frozen_height_actor": (
                _portable_state_dict(self.frozen_height_actor)
                if self.frozen_height_actor is not None
                else None
            ),
            "critic_encoder": _portable_state_dict(self.critic_encoder),
            "critic": _portable_state_dict(self.critic),
            "target_critic_encoder": _portable_state_dict(self.target_critic_encoder),
            "target_critic": _portable_state_dict(self.target_critic),
            "log_alpha": self.log_alpha.detach().cpu(),
            "opt_actor": self.opt_actor.state_dict(),
            "opt_critic": self.opt_critic.state_dict(),
            "opt_alpha": self.opt_alpha.state_dict(),
            "ep": ep,
            "total_updates": self.total_updates,
            "ep_rewards": self.ep_rewards,
            "actor_losses": self.actor_losses,
            "critic_losses": self.critic_losses,
            "alpha_vals": self.alpha_vals,
            "successes": self.successes,
            "task_cfg": self.task_cfg.to_dict(),
            "sac_cfg": self.sac_cfg.to_dict(),
        }
        if bool(getattr(self.sac_cfg, "stable_cem_enable", False)):
            payload["stable_cem"] = self.stable_cem.state_dict()
        torch.save(payload, path)
        if save_buffer:
            buffer_name = (
                f"buffer_{Path(name).stem}.pkl"
                if name
                else f"buffer_sac_ep{ep}.pkl"
            )
            self.replay.save(str(ckpt_dir / buffer_name))
        print(f"  [ckpt] saved -> {path}")
        return path

    def load(self, ckpt_path: str | Path, load_buffer: bool = True, activate_flat_refine: bool = True) -> int:
        ckpt_path = Path(ckpt_path)
        ckpt = torch.load(str(ckpt_path), map_location=DEVICE)
        _load_portable_state_dict(self.actor_encoder, ckpt["actor_encoder"])
        _load_portable_state_dict(self.actor, ckpt["actor"])
        self.height_frozen = bool(ckpt.get("height_frozen", False))
        self.flat_refine_frozen = bool(ckpt.get("flat_refine_frozen", self.height_frozen))
        self.flat_refine_train_dims = tuple(int(x) for x in ckpt.get("flat_refine_train_dims", (1, 2, 3)))
        self.flat_refine_frozen_dims = tuple(int(x) for x in ckpt.get("flat_refine_frozen_dims", (0,)))
        self.flat_refine_release_gate_margin = float(
            ckpt.get(
                "flat_refine_release_gate_margin",
                getattr(self.task_cfg, "flat_refine_release_gate_margin", 0.0),
            )
        )
        loaded_bias = ckpt.get("frozen_height_bias")
        if loaded_bias is not None:
            self.frozen_height_bias = np.asarray(loaded_bias, dtype=np.float32).reshape(-1)[:2]
            if self.frozen_height_bias.size < 2:
                self.frozen_height_bias = np.zeros(2, dtype=np.float32)
        else:
            self.frozen_height_bias = np.zeros(2, dtype=np.float32)
        self.cem_refiner.load_state_dict(ckpt.get("cem_refiner"))
        self.gentle_cem.load_state_dict(ckpt.get("gentle_cem"))
        self.stable_cem.load_state_dict(ckpt.get("stable_cem"))
        if self.flat_refine_frozen:
            self._configure_flat_refine_dims()
            self.replay.enter_flat_refine_mode(int(getattr(self.sac_cfg, "flat_refine_replay_retain_recent", 0)))
            if bool(getattr(self.sac_cfg, "cem_refine_enable", False)) and bool(
                getattr(self.sac_cfg, "cem_refine_after_best", True)
            ):
                self.cem_refiner.activate(reset=False)
        frozen_encoder_state = ckpt.get("frozen_height_actor_encoder")
        frozen_actor_state = ckpt.get("frozen_height_actor")
        paper_stage2 = bool(getattr(self.task_cfg, "paper_g2s_curriculum", False)) and self.flat_refine_frozen
        if (
            (self.height_frozen or paper_stage2)
            and frozen_encoder_state is not None
            and frozen_actor_state is not None
        ):
            self.frozen_height_actor_encoder = copy.deepcopy(_unwrap(self.actor_encoder)).to(DEVICE).eval()
            self.frozen_height_actor = copy.deepcopy(_unwrap(self.actor)).to(DEVICE).eval()
            _load_portable_state_dict(self.frozen_height_actor_encoder, frozen_encoder_state)
            _load_portable_state_dict(self.frozen_height_actor, frozen_actor_state)
            for module in (self.frozen_height_actor_encoder, self.frozen_height_actor):
                for p in module.parameters():
                    p.requires_grad_(False)
        else:
            self.height_frozen = False
            self.flat_refine_frozen = False
            self.frozen_height_actor_encoder = None
            self.frozen_height_actor = None
            self.replay.flat_refine_mode = False
            self.cem_refiner.active = False
        _load_portable_state_dict(self.critic_encoder, ckpt["critic_encoder"])
        _load_portable_state_dict(self.critic, ckpt["critic"])
        _load_portable_state_dict(self.target_critic_encoder, ckpt["target_critic_encoder"])
        _load_portable_state_dict(self.target_critic, ckpt["target_critic"])
        self.log_alpha.data = ckpt["log_alpha"].to(DEVICE)
        if "opt_actor" in ckpt:
            self.opt_actor.load_state_dict(ckpt["opt_actor"])
            self.opt_critic.load_state_dict(ckpt["opt_critic"])
            self.opt_alpha.load_state_dict(ckpt["opt_alpha"])
        self.total_updates = int(ckpt.get("total_updates", 0))
        self.ep_rewards = ckpt.get("ep_rewards", [])
        self.actor_losses = ckpt.get("actor_losses", [])
        self.critic_losses = ckpt.get("critic_losses", [])
        self.alpha_vals = ckpt.get("alpha_vals", [])
        self.successes = ckpt.get("successes", [])
        ep = int(ckpt.get("ep", 0))
        if load_buffer:
            loaded_buffer = False
            prefix = f"sac_ep{ep}"
            suffix = ckpt_path.stem[len(prefix) :] if ckpt_path.stem.startswith(prefix) else ""
            buffer_candidates = [ckpt_path.parent / f"buffer_{ckpt_path.stem}.pkl"]
            if suffix:
                buffer_candidates.append(ckpt_path.parent / f"buffer_sac_ep{ep}{suffix}.pkl")
            buffer_candidates.append(ckpt_path.parent / f"buffer_sac_ep{ep}.pkl")
            for buf_path in buffer_candidates:
                if buf_path.exists():
                    self.replay.load(str(buf_path))
                    loaded_buffer = True
                    break
            if not loaded_buffer:
                print(f"  [ckpt] no replay buffer found for {ckpt_path.name}")
        if self.flat_refine_frozen and activate_flat_refine:
            retained = self.replay.enter_flat_refine_mode(
                int(getattr(self.sac_cfg, "flat_refine_replay_retain_recent", 0))
            )
            print(f"  [buffer] flat-refine mode active, retained {retained} transitions")
        return ep

    def reset_flat_refine_state(self):
        restored_height_policy = False
        if self.frozen_height_actor_encoder is not None and self.frozen_height_actor is not None:
            _load_portable_state_dict(self.actor_encoder, self.frozen_height_actor_encoder.state_dict())
            _load_portable_state_dict(self.actor, self.frozen_height_actor.state_dict())
            restored_height_policy = True
        self.height_frozen = False
        self.flat_refine_frozen = False
        self._configure_flat_refine_dims()
        self.frozen_height_actor_encoder = None
        self.frozen_height_actor = None
        self.frozen_height_bias = np.zeros(2, dtype=np.float32)
        self.replay.flat_refine_mode = False
        self.cem_refiner.active = False
        self.cem_refiner.archive.clear()
        self.cem_refiner.best_residual = None
        self.cem_refiner.best_score = float("inf")
        self.cem_refiner.update_count = 0
        return restored_height_policy


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _configure_mujoco_worker_device(device: str | None):
    if device is None or str(device).strip() == "":
        return
    dev = str(device).strip()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible:
        vis_list = [d.strip() for d in visible.split(",") if d.strip()]
        if dev in vis_list:
            chosen = dev
        elif dev.isdigit() and int(dev) < len(vis_list):
            chosen = vis_list[int(dev)]
        else:
            chosen = vis_list[0]
        os.environ["CUDA_VISIBLE_DEVICES"] = chosen
        os.environ["MUJOCO_EGL_DEVICE_ID"] = "0"
        os.environ["EGL_DEVICE_ID"] = "0"
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = dev
        os.environ["MUJOCO_EGL_DEVICE_ID"] = dev
        os.environ["EGL_DEVICE_ID"] = dev


def _mujoco_worker_main(
    conn,
    task_cfg: PlaceTaskConfig,
    seed: int,
    worker_index: int,
    mujoco_device: str,
    record_video: bool,
    video_camera: str,
):
    _configure_mujoco_worker_device(mujoco_device)
    random.seed(seed + worker_index)
    np.random.seed(seed + worker_index)
    env = None
    try:
        env = AdaptivePlaceEnv(
            task_cfg,
            record_video=record_video,
            video_camera=video_camera,
            seed=seed + worker_index,
        )
        while True:
            msg = conn.recv()
            cmd = msg.get("cmd")
            if cmd == "close":
                conn.send({"ok": True})
                break
            if cmd == "reset":
                _apply_env_task_overrides(env, msg.get("task_overrides") or {})
                obs = env.reset()
                conn.send({"ok": True, "obs": obs})
                continue
            if cmd == "step":
                scripted = bool(msg.get("scripted", False))
                deterministic = bool(msg.get("deterministic", False))
                if scripted:
                    action = env.scripted_action(target_touches=env.cfg.min_touch_attempts)
                    if not deterministic:
                        action[:3] += env.rng.normal(0.0, 0.08, size=3).astype(np.float32)
                        action = np.clip(action, -1.0, 1.0)
                else:
                    action = np.asarray(msg["action"], dtype=np.float32)
                next_obs, reward, done, info = env.step(action)
                replay_action = np.asarray(info.get("effective_action", action), dtype=np.float32)
                payload = {
                    "ok": True,
                    "obs": next_obs,
                    "reward": float(reward),
                    "done": bool(done),
                    "info": info,
                    "action": replay_action,
                }
                if done:
                    payload["video_path"] = env.video_path
                    payload["video_frame_counter"] = int(env.video_frame_counter)
                    env.video_path = None
                conn.send(payload)
                continue
            conn.send({"ok": False, "error": f"unknown command: {cmd}"})
    except BaseException as exc:
        try:
            conn.send({"ok": False, "error": repr(exc)})
        except Exception:
            pass
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        try:
            conn.close()
        except Exception:
            pass


def start_mujoco_workers(
    task_cfg: PlaceTaskConfig,
    *,
    count: int,
    seed: int,
    devices: list[str],
    record_video: bool,
    video_camera: str,
) -> list[dict]:
    start_method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
    ctx = mp.get_context(start_method)
    workers = []
    for idx in range(max(1, int(count))):
        parent_conn, child_conn = ctx.Pipe()
        device = devices[idx % len(devices)] if devices else ""
        proc = ctx.Process(
            target=_mujoco_worker_main,
            args=(child_conn, task_cfg, seed, idx, device, record_video, video_camera),
            daemon=True,
        )
        proc.start()
        child_conn.close()
        workers.append(
            {
                "conn": parent_conn,
                "proc": proc,
                "device": device,
                "index": idx,
                "start_method": start_method,
            }
        )
    return workers


def close_mujoco_workers(workers: list[dict]):
    for worker in workers:
        conn = worker.get("conn")
        proc = worker.get("proc")
        try:
            if proc is not None and proc.is_alive():
                conn.send({"cmd": "close"})
                if conn.poll(5.0):
                    conn.recv()
        except Exception:
            pass
        try:
            conn.close()
        except Exception:
            pass
        try:
            if proc is not None:
                proc.join(timeout=10.0)
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=5.0)
        except Exception:
            pass


def run_episode(
    env: AdaptivePlaceEnv,
    agent: SACAgent,
    *,
    warmup: bool,
    scripted_prob: float = 0.0,
    deterministic: bool = False,
    cem_residual: np.ndarray | None = None,
    gentle_cem_residual: np.ndarray | None = None,
) -> tuple[list[dict], float, dict]:
    obs = env.reset()
    done = False
    ep_return = 0.0
    trajectory: list[dict] = []
    target_touches = env.cfg.min_touch_attempts
    scripted_episode = warmup or (not deterministic and random.random() < scripted_prob)

    while not done:
        if scripted_episode:
            action = env.scripted_action(target_touches=target_touches)
            action[:3] += np.random.normal(0.0, 0.08, size=3).astype(np.float32)
            action = np.clip(action, -1.0, 1.0)
        else:
            action = agent.select_actions(
                [obs],
                deterministic=deterministic,
                cem_residuals=(
                    None
                    if cem_residual is None
                    else np.asarray(cem_residual, dtype=np.float32).reshape(
                        1, agent.cem_refiner.action_dim
                    )
                ),
                gentle_cem_residuals=(
                    None
                    if gentle_cem_residual is None
                    else np.asarray(gentle_cem_residual, dtype=np.float32).reshape(1, 2)
                ),
            )[0]
        next_obs, reward, done, info = env.step(action)
        replay_action = np.asarray(info.get("effective_action", action), dtype=np.float32)
        step_info = dict(info)
        step_info["demo"] = bool(scripted_episode)
        step_info["action_source"] = "scripted" if scripted_episode else "policy"
        if cem_residual is not None and not scripted_episode:
            step_info["cem_residual"] = np.asarray(cem_residual, dtype=np.float32).tolist()
        if gentle_cem_residual is not None and not scripted_episode:
            step_info["gentle_cem_residual"] = np.asarray(gentle_cem_residual, dtype=np.float32).tolist()
        ep_return += reward
        trajectory.append(
            {
                "obs": obs,
                "action": replay_action,
                "reward": reward,
                "next_obs": next_obs,
                "done": done,
                "info": step_info,
            }
        )
        obs = next_obs
    return trajectory, ep_return, info


def run_episode_batch(
    envs: list[AdaptivePlaceEnv],
    agent: SACAgent,
    *,
    episode_indices: list[int],
    task_cfg: PlaceTaskConfig,
    sac_cfg: SACConfig,
    deterministic: bool = False,
) -> list[dict]:
    """Run several environments together and batch policy inference."""
    active_n = len(episode_indices)
    if active_n == 0:
        return []

    heights = [_curriculum_height_for_episode(task_cfg, sac_cfg, ep) for ep in episode_indices]
    obs_list = []
    for i, ep in enumerate(episode_indices):
        _apply_env_task_overrides(envs[i], _task_overrides_for_episode(task_cfg, sac_cfg, ep))
        obs_list.append(envs[i].reset())
    done = [False] * active_n
    returns = [0.0] * active_n
    infos: list[dict] = [{} for _ in range(active_n)]
    trajectories: list[list[dict]] = [[] for _ in range(active_n)]
    scripted = []
    for ep in episode_indices:
        warmup = ep < sac_cfg.warmup_episodes
        scripted_prob = _scripted_mix_prob(ep, sac_cfg)
        scripted.append(warmup or (not deterministic and random.random() < scripted_prob))
    cem_residuals = None
    if bool(agent.flat_refine_frozen):
        residual_by_ep = agent.cem_refiner.sample_for_episodes(
            [int(ep) for ep, is_scripted in zip(episode_indices, scripted) if not is_scripted]
        )
        if residual_by_ep:
            cem_residuals = np.zeros((active_n, agent.cem_refiner.action_dim), dtype=np.float32)
            for i, ep in enumerate(episode_indices):
                if int(ep) in residual_by_ep:
                    cem_residuals[i] = residual_by_ep[int(ep)]
    gentle_cem_residuals = None
    if not bool(agent.flat_refine_frozen) and agent.gentle_cem.active:
        gentle_by_ep = agent.gentle_cem.sample_for_episodes(
            [int(ep) for ep, is_scripted in zip(episode_indices, scripted) if not is_scripted]
        )
        if gentle_by_ep:
            gentle_cem_residuals = np.zeros((active_n, 2), dtype=np.float32)
            for i, ep in enumerate(episode_indices):
                if int(ep) in gentle_by_ep:
                    gentle_cem_residuals[i] = gentle_by_ep[int(ep)]
    stable_cem_residuals = None
    if bool(agent.flat_refine_frozen) and agent.stable_cem.active:
        stable_by_ep = agent.stable_cem.sample_for_episodes(
            [int(ep) for ep, is_scripted in zip(episode_indices, scripted) if not is_scripted]
        )
        if stable_by_ep:
            stable_cem_residuals = np.zeros((active_n, 2), dtype=np.float32)
            for i, ep in enumerate(episode_indices):
                if int(ep) in stable_by_ep:
                    stable_cem_residuals[i] = stable_by_ep[int(ep)]

    while not all(done):
        actions: dict[int, np.ndarray] = {}
        policy_indices = [i for i in range(active_n) if not done[i] and not scripted[i]]
        if policy_indices:
            policy_cem = (
                cem_residuals[policy_indices]
                if cem_residuals is not None
                else None
            )
            policy_gentle_cem = (
                gentle_cem_residuals[policy_indices]
                if gentle_cem_residuals is not None
                else None
            )
            policy_stable_cem = (
                stable_cem_residuals[policy_indices]
                if stable_cem_residuals is not None
                else None
            )
            policy_actions = agent.select_actions(
                [obs_list[i] for i in policy_indices],
                deterministic=deterministic,
                cem_residuals=policy_cem,
                gentle_cem_residuals=policy_gentle_cem,
                stable_cem_residuals=policy_stable_cem,
            )
            for i, action in zip(policy_indices, policy_actions):
                actions[i] = action

        for i in range(active_n):
            if done[i]:
                continue
            env = envs[i]
            if scripted[i]:
                action = env.scripted_action(target_touches=env.cfg.min_touch_attempts)
                if not deterministic:
                    action[:3] += np.random.normal(0.0, 0.08, size=3).astype(np.float32)
                    action = np.clip(action, -1.0, 1.0)
            else:
                action = actions[i]
            next_obs, reward, step_done, info = env.step(action)
            replay_action = np.asarray(info.get("effective_action", action), dtype=np.float32)
            step_info = dict(info)
            step_info["demo"] = bool(scripted[i])
            step_info["action_source"] = "scripted" if scripted[i] else "policy"
            if cem_residuals is not None and not scripted[i]:
                step_info["cem_residual"] = cem_residuals[i].astype(np.float32).tolist()
            if gentle_cem_residuals is not None and not scripted[i]:
                step_info["gentle_cem_residual"] = gentle_cem_residuals[i].astype(np.float32).tolist()
            trajectories[i].append(
                {
                    "obs": obs_list[i],
                    "action": replay_action,
                    "reward": reward,
                    "next_obs": next_obs,
                    "done": step_done,
                    "info": step_info,
                }
            )
            returns[i] += reward
            obs_list[i] = next_obs
            done[i] = step_done
            infos[i] = step_info

    results = []
    for i, ep in enumerate(episode_indices):
        results.append(
            {
                "ep": ep,
                "trajectory": trajectories[i],
                "return": float(returns[i]),
                "info": infos[i],
                "scripted": scripted[i],
                "env_index": i,
                "start_height": float(heights[i]),
                "cem_residual": (
                    cem_residuals[i].astype(np.float32).tolist()
                    if cem_residuals is not None and not scripted[i]
                    else None
                ),
                "gentle_cem_residual": (
                    gentle_cem_residuals[i].astype(np.float32).tolist()
                    if gentle_cem_residuals is not None and not scripted[i]
                    else None
                ),
                "stable_cem_residual": (
                    stable_cem_residuals[i].astype(np.float32).tolist()
                    if stable_cem_residuals is not None and not scripted[i]
                    else None
                ),
            }
        )
    return results


def run_episode_batch_parallel(
    workers: list[dict],
    agent: SACAgent,
    *,
    episode_indices: list[int],
    task_cfg: PlaceTaskConfig,
    sac_cfg: SACConfig,
    deterministic: bool = False,
) -> list[dict]:
    """Run MuJoCo benches in separate processes while batching policy inference."""
    active_n = len(episode_indices)
    if active_n == 0:
        return []
    if active_n > len(workers):
        raise ValueError(f"Need {active_n} MuJoCo workers, got {len(workers)}")

    active_workers = workers[:active_n]
    heights = [_curriculum_height_for_episode(task_cfg, sac_cfg, ep) for ep in episode_indices]
    for worker, ep in zip(active_workers, episode_indices):
        worker["conn"].send(
            {
                "cmd": "reset",
                "task_overrides": _task_overrides_for_episode(task_cfg, sac_cfg, ep),
            }
        )

    obs_list: list[dict] = []
    for worker in active_workers:
        msg = worker["conn"].recv()
        if not msg.get("ok", False):
            raise RuntimeError(f"MuJoCo worker reset failed: {msg.get('error')}")
        obs_list.append(msg["obs"])

    done = [False] * active_n
    returns = [0.0] * active_n
    infos: list[dict] = [{} for _ in range(active_n)]
    trajectories: list[list[dict]] = [[] for _ in range(active_n)]
    video_paths: list[str | None] = [None] * active_n
    video_frames = [0] * active_n
    scripted = []
    for ep in episode_indices:
        warmup = ep < sac_cfg.warmup_episodes
        scripted_prob = _scripted_mix_prob(ep, sac_cfg)
        scripted.append(warmup or (not deterministic and random.random() < scripted_prob))
    cem_residuals = None
    if bool(agent.flat_refine_frozen):
        residual_by_ep = agent.cem_refiner.sample_for_episodes(
            [int(ep) for ep, is_scripted in zip(episode_indices, scripted) if not is_scripted]
        )
        if residual_by_ep:
            cem_residuals = np.zeros((active_n, agent.cem_refiner.action_dim), dtype=np.float32)
            for i, ep in enumerate(episode_indices):
                if int(ep) in residual_by_ep:
                    cem_residuals[i] = residual_by_ep[int(ep)]
    gentle_cem_residuals = None
    if not bool(agent.flat_refine_frozen) and agent.gentle_cem.active:
        gentle_by_ep = agent.gentle_cem.sample_for_episodes(
            [int(ep) for ep, is_scripted in zip(episode_indices, scripted) if not is_scripted]
        )
        if gentle_by_ep:
            gentle_cem_residuals = np.zeros((active_n, 2), dtype=np.float32)
            for i, ep in enumerate(episode_indices):
                if int(ep) in gentle_by_ep:
                    gentle_cem_residuals[i] = gentle_by_ep[int(ep)]
    stable_cem_residuals = None
    if bool(agent.flat_refine_frozen) and agent.stable_cem.active:
        stable_by_ep = agent.stable_cem.sample_for_episodes(
            [int(ep) for ep, is_scripted in zip(episode_indices, scripted) if not is_scripted]
        )
        if stable_by_ep:
            stable_cem_residuals = np.zeros((active_n, 2), dtype=np.float32)
            for i, ep in enumerate(episode_indices):
                if int(ep) in stable_by_ep:
                    stable_cem_residuals[i] = stable_by_ep[int(ep)]

    while not all(done):
        actions: dict[int, np.ndarray] = {}
        policy_indices = [i for i in range(active_n) if not done[i] and not scripted[i]]
        if policy_indices:
            policy_cem = (
                cem_residuals[policy_indices]
                if cem_residuals is not None
                else None
            )
            policy_gentle_cem = (
                gentle_cem_residuals[policy_indices]
                if gentle_cem_residuals is not None
                else None
            )
            policy_stable_cem = (
                stable_cem_residuals[policy_indices]
                if stable_cem_residuals is not None
                else None
            )
            policy_actions = agent.select_actions(
                [obs_list[i] for i in policy_indices],
                deterministic=deterministic,
                cem_residuals=policy_cem,
                gentle_cem_residuals=policy_gentle_cem,
                stable_cem_residuals=policy_stable_cem,
            )
            for i, action in zip(policy_indices, policy_actions):
                actions[i] = action

        stepped_indices = []
        for i, worker in enumerate(active_workers):
            if done[i]:
                continue
            if scripted[i]:
                request = {
                    "cmd": "step",
                    "scripted": True,
                    "deterministic": deterministic,
                }
            else:
                request = {
                    "cmd": "step",
                    "scripted": False,
                    "deterministic": deterministic,
                    "action": actions[i],
                }
            worker["conn"].send(request)
            stepped_indices.append(i)

        for i in stepped_indices:
            worker = active_workers[i]
            msg = worker["conn"].recv()
            if not msg.get("ok", False):
                raise RuntimeError(
                    f"MuJoCo worker {worker.get('index')} step failed: {msg.get('error')}"
                )
            action = np.asarray(msg["action"], dtype=np.float32)
            next_obs = msg["obs"]
            reward = float(msg["reward"])
            step_done = bool(msg["done"])
            step_info = dict(msg["info"])
            step_info["demo"] = bool(scripted[i])
            step_info["action_source"] = "scripted" if scripted[i] else "policy"
            if cem_residuals is not None and not scripted[i]:
                step_info["cem_residual"] = cem_residuals[i].astype(np.float32).tolist()
            if gentle_cem_residuals is not None and not scripted[i]:
                step_info["gentle_cem_residual"] = gentle_cem_residuals[i].astype(np.float32).tolist()
            trajectories[i].append(
                {
                    "obs": obs_list[i],
                    "action": action,
                    "reward": reward,
                    "next_obs": next_obs,
                    "done": step_done,
                    "info": step_info,
                }
            )
            returns[i] += reward
            obs_list[i] = next_obs
            done[i] = step_done
            infos[i] = step_info
            if step_done:
                video_paths[i] = msg.get("video_path")
                video_frames[i] = int(msg.get("video_frame_counter", 0))

    results = []
    for i, ep in enumerate(episode_indices):
        results.append(
            {
                "ep": ep,
                "trajectory": trajectories[i],
                "return": float(returns[i]),
                "info": infos[i],
                "scripted": scripted[i],
                "env_index": i,
                "video_path": video_paths[i],
                "video_frame_counter": video_frames[i],
                "start_height": float(heights[i]),
                "cem_residual": (
                    cem_residuals[i].astype(np.float32).tolist()
                    if cem_residuals is not None and not scripted[i]
                    else None
                ),
                "gentle_cem_residual": (
                    gentle_cem_residuals[i].astype(np.float32).tolist()
                    if gentle_cem_residuals is not None and not scripted[i]
                    else None
                ),
                "stable_cem_residual": (
                    stable_cem_residuals[i].astype(np.float32).tolist()
                    if stable_cem_residuals is not None and not scripted[i]
                    else None
                ),
            }
        )
    return results


def evaluate_policy(
    agent: SACAgent,
    task_cfg: PlaceTaskConfig,
    *,
    episodes: int,
    ep: int,
    record_video: bool = True,
) -> dict[str, float]:
    returns = []
    successes = []
    release_steps = []
    release_gates = []
    drop_heights = []
    tcp_heights = []
    gate_levels = []
    video_path = None
    for idx in range(episodes):
        video = record_video and idx == 0
        if video:
            video_path = str(Path(task_cfg.video_dir) / f"eval_ep{ep}.mp4")
        env = AdaptivePlaceEnv(
            task_cfg,
            record_video=video,
            video_path=video_path,
            video_camera="agentview",
            seed=task_cfg.to_dict().get("seed", None),
        )
        traj, ret, info = run_episode(env, agent, warmup=False, deterministic=True)
        env.close()
        metrics = info.get("placement_metrics", {})
        returns.append(ret)
        successes.append(float(metrics.get("released", False)))
        gate_levels.append(float(metrics.get("gate_level", info.get("gate_level", 1 if metrics.get("released", False) else 0))))
        release_steps.append(float(info.get("step_count", task_cfg.max_episode_steps)))
        audio_collision = info.get("audio_collision", {})
        if audio_collision.get("drop_height_mm") is not None:
            drop_heights.append(float(audio_collision.get("drop_height_mm", 0.0)))
        if audio_collision.get("tcp_height_mm") is not None:
            tcp_heights.append(float(audio_collision.get("tcp_height_mm", 0.0)))
        if traj:
            release_gates.append(float(np.asarray(traj[-1]["action"], dtype=np.float32)[-1]))
    result = {
        "eval_return": float(np.mean(returns)),
        "eval_release_rate": float(np.mean(successes)),
        "eval_mean_release_step": float(np.mean(release_steps)) if release_steps else 0.0,
        "eval_mean_terminal_gate": float(np.mean(release_gates)) if release_gates else 0.0,
        "eval_mean_drop_height_mm": float(np.mean(drop_heights)) if drop_heights else 0.0,
        "eval_mean_tcp_height_mm": float(np.mean(tcp_heights)) if tcp_heights else 0.0,
        "eval_mean_gate_level": float(np.mean(gate_levels)) if gate_levels else 0.0,
        "eval_gate0_fraction": float(np.mean([g == 0 for g in gate_levels])) if gate_levels else 0.0,
        "eval_gate1_fraction": float(np.mean([g == 1 for g in gate_levels])) if gate_levels else 0.0,
        "eval_gate4_success_fraction": float(np.mean([g >= SUCCESS_GATE_LEVEL for g in gate_levels])) if gate_levels else 0.0,
    }
    if video_path:
        print(f"  [eval] video -> {video_path}")
    return result


def _trajectory_success(info: dict) -> bool:
    metrics = info.get("placement_metrics", {})
    if "gate_level" in info:
        return int(info.get("gate_level", 0) or 0) >= SUCCESS_GATE_LEVEL
    if "gate_level" in metrics:
        return int(metrics.get("gate_level", 0) or 0) >= SUCCESS_GATE_LEVEL
    gate = info.get("gate_reward") or {}
    if gate:
        return int(gate.get("gate_level", 0) or 0) >= SUCCESS_GATE_LEVEL
    audio = info.get("audio_reward") or {}
    if "gate_level" in audio:
        return int(audio.get("gate_level", 0) or 0) >= SUCCESS_GATE_LEVEL
    if audio:
        audio_event_count = int(
            audio.get(
                "effective_audio_event_count",
                audio.get("audio_event_count", audio.get("event_count", 0)),
            )
            or 0
        )
        return (
            bool(metrics.get("released", False))
            and bool(audio.get("stable", audio.get("flat", False)))
            and bool(audio.get("gentle", False))
            and audio_event_count == 1
        )
    return bool(metrics.get("success", metrics.get("released", False)))


def _add_trajectory_to_replay(agent: SACAgent, trajectory: list[dict], info: dict):
    final_info = trajectory[-1].get("info", info) if trajectory else info
    success = _trajectory_success(final_info)
    her_k = (
        int(getattr(agent.sac_cfg, "flat_refine_her_k", 0))
        if bool(getattr(agent.replay, "flat_refine_mode", False))
        else int(agent.sac_cfg.her_k)
    )
    inserted = agent.replay.add_trajectory(
        trajectory,
        success=success,
        fail_sample_n=agent.sac_cfg.audio_fail_sample_n,
        anti_release_sample_n=agent.sac_cfg.audio_anti_release_sample_n,
        terminal_window=agent.sac_cfg.her_terminal_window,
        use_her=True,
        her_k=her_k,
    )
    if (
        bool(getattr(agent.replay, "flat_refine_mode", False))
        and not success
        and _is_near_flat_refine_failure(final_info, agent)
    ):
        repeat_n = max(0, int(getattr(agent.sac_cfg, "flat_refine_near_flat_replay_repeat", 0)))
        terminal_window = max(1, int(getattr(agent.sac_cfg, "her_terminal_window", 1)))
        terminal_idx = len(trajectory) - 1
        lo = max(0, terminal_idx - terminal_window)
        for _ in range(repeat_n):
            for item in trajectory[lo:]:
                agent.replay.add(
                    item["obs"],
                    item["action"],
                    item["reward"],
                    item["next_obs"],
                    item["done"],
                    item.get("info"),
                )
                inserted += 1
    return inserted


def _is_near_flat_refine_failure(info: dict, agent: SACAgent) -> bool:
    if str(getattr(agent.task_cfg, "gate_flat_source", "audio")).strip().lower() != "mujoco":
        return False
    audio = info.get("audio_reward", {}) if isinstance(info, dict) else {}
    metrics = info.get("placement_metrics", {}) if isinstance(info, dict) else {}
    gate_level = int(audio.get("gate_level", metrics.get("gate_level", -1)) or -1)
    fail_reason = str(audio.get("gate_fail_reason", metrics.get("gate_fail_reason", "")) or "")
    if gate_level != 3 or fail_reason != "release_tilt_not_flat":
        return False
    if not bool(audio.get("gentle", metrics.get("gentle", False))):
        return False
    if not bool(audio.get("mujoco_stable", metrics.get("mujoco_stable", metrics.get("stable", False)))):
        return False
    try:
        release_tilt = abs(float(audio.get("release_tilt_deg", metrics.get("release_tilt_deg"))))
    except (TypeError, ValueError):
        return False
    near_deg = float(getattr(agent.sac_cfg, "flat_refine_near_flat_deg", 14.0))
    strict_deg = float(getattr(agent.task_cfg, "gate_mujoco_flat_release_tilt_deg", 8.0))
    return strict_deg < release_tilt <= near_deg


def _no_release_fail_reason(info: dict) -> str:
    metrics = info.get("placement_metrics", {}) if isinstance(info, dict) else {}
    if bool(metrics.get("timeout", False)):
        return "timeout"
    if bool(metrics.get("grasp_failed", False)):
        return "grasp_failed"
    if bool(metrics.get("pre_release_contact", False)):
        return "pre_release_contact"
    return "no_release"


def _closed_release_gate_weight(action: np.ndarray, task_cfg: PlaceTaskConfig) -> float:
    action_arr = np.asarray(action, dtype=np.float32)
    if action_arr.size <= 0:
        return 0.0
    threshold = float(getattr(task_cfg, "release_threshold", 0.40))
    gate_value = float(action_arr[-1])
    denom = max(1e-6, threshold + 1.0)
    return float(np.clip((threshold - gate_value) / denom, 0.0, 1.0))


def _descent_action_weight(action: np.ndarray) -> float:
    action_arr = np.asarray(action, dtype=np.float32)
    if action_arr.size <= 0:
        return 0.0
    delta_z = float(action_arr[0])
    return float(np.clip(-delta_z, 0.0, 1.0))


def _prepare_no_release_failure_for_replay(
    trajectory: list[dict],
    info: dict,
    task_cfg: PlaceTaskConfig,
) -> tuple[list[dict], int, str]:
    if not trajectory:
        return trajectory, 0, _no_release_fail_reason(info)

    fail_reason = _no_release_fail_reason(info)
    sample_n = max(0, int(getattr(task_cfg, "no_release_credit_sample_n", 0)))
    base_penalty = max(0.0, float(getattr(task_cfg, "no_release_credit_penalty", 0.0)))
    if fail_reason == "pre_release_contact":
        base_penalty = max(
            base_penalty,
            max(0.0, float(getattr(task_cfg, "pre_release_contact_credit_penalty", 0.0))),
        )
    descent_penalty = (
        max(0.0, float(getattr(task_cfg, "pre_release_contact_descent_penalty", 0.0)))
        if fail_reason == "pre_release_contact"
        else 0.0
    )
    lo = max(0, len(trajectory) - sample_n) if sample_n > 0 else len(trajectory)
    rebuilt: list[dict] = []
    credited = 0

    for idx, item in enumerate(trajectory):
        new_item = dict(item)
        item_info = dict(item.get("info") or {})

        if idx >= lo and idx < len(trajectory) - 1 and (base_penalty > 0.0 or descent_penalty > 0.0):
            action = item.get("action", [])
            closed_weight = _closed_release_gate_weight(action, task_cfg)
            descent_weight = _descent_action_weight(action)
            if closed_weight > 0.0:
                credit_penalty = (
                    base_penalty * closed_weight
                    + descent_penalty * closed_weight * descent_weight
                )
                new_item["reward"] = float(item.get("reward", 0.0)) - float(credit_penalty)
                new_item["reward"] = float(np.clip(
                    new_item["reward"],
                    float(getattr(task_cfg, "reward_clip_min", -12.0)),
                    float(getattr(task_cfg, "reward_clip_max", 20.0)),
                ))
                components = dict(item_info.get("reward_components") or {})
                components["r_no_release_credit"] = -float(credit_penalty)
                item_info["reward_components"] = components
                item_info["no_release_credit_weight"] = float(closed_weight)
                item_info["pre_release_contact_descent_weight"] = float(descent_weight)
                credited += 1

        if idx == len(trajectory) - 1:
            if bool(getattr(task_cfg, "use_paper_audio_reward", True)):
                new_item["reward"] = float(getattr(task_cfg, "reward_clip_min", -12.0))
            item_info["gate_level"] = 0
            item_info["gate_name"] = "invalid_attempt"
            item_info["gate_fail_reason"] = fail_reason
            metrics = dict(item_info.get("placement_metrics") or info.get("placement_metrics", {}) or {})
            metrics["gate_level"] = 0
            metrics["gate_name"] = "invalid_attempt"
            metrics["gate_fail_reason"] = fail_reason
            item_info["placement_metrics"] = metrics

        new_item["info"] = item_info
        rebuilt.append(new_item)

    return rebuilt, credited, fail_reason


def _add_terminal_failure_to_replay(agent: SACAgent, trajectory: list[dict], info: dict):
    if not trajectory:
        return 0
    metrics = info.get("placement_metrics", {}) if isinstance(info, dict) else {}
    replay_trajectory = trajectory
    fail_sample_n = agent.sac_cfg.audio_fail_sample_n
    if not bool(metrics.get("released", info.get("released", False))):
        replay_trajectory, _, _ = _prepare_no_release_failure_for_replay(
            trajectory,
            info,
            agent.task_cfg,
        )
        fail_sample_n = max(
            int(fail_sample_n),
            int(getattr(agent.task_cfg, "no_release_replay_sample_n", fail_sample_n)),
        )
    return agent.replay.add_trajectory(
        replay_trajectory,
        success=False,
        fail_sample_n=fail_sample_n,
        anti_release_sample_n=agent.sac_cfg.audio_anti_release_sample_n,
        terminal_window=agent.sac_cfg.her_terminal_window,
        use_her=False,
    )


def _make_audio_job(
    env: AdaptivePlaceEnv | None,
    result: dict,
    task_cfg: PlaceTaskConfig,
) -> dict | None:
    info = result["info"]
    audio_info = dict(info.get("audio_collision", {}))
    video_path = result.get("video_path")
    if not video_path and env is not None:
        video_path = env.video_path
    if not video_path or not Path(video_path).exists():
        return None
    release_frame_idx = int(audio_info.get("release_frame_idx", -1))
    if release_frame_idx < 0:
        Path(video_path).unlink(missing_ok=True)
        if env is not None:
            env.video_path = None
        return None

    release_sec = float(audio_info.get("release_t", release_frame_idx / max(task_cfg.vid_fps, 1)))
    contact_sec = float(audio_info.get("contact_t", release_sec))
    fallback_frames = result.get("video_frame_counter")
    if fallback_frames is None and env is not None:
        fallback_frames = env.video_frame_counter
    total_frames = int(audio_info.get("total_frames", fallback_frames or 0))
    full_duration_sec = max(total_frames / max(float(task_cfg.vid_fps), 1e-6), 1.0 / max(task_cfg.vid_fps, 1))
    job = {
        "ep": int(result["ep"]),
        "video_path": str(video_path),
        "release_sec": release_sec,
        "contact_sec": contact_sec,
        "release_frame_idx": release_frame_idx,
        "total_frames": total_frames,
        "duration": full_duration_sec,
        "full_duration_sec": full_duration_sec,
        "audio_collision": audio_info,
        "trajectory": result["trajectory"],
        "info": info,
        "physics_return": float(result["return"]),
        "cem_residual": result.get("cem_residual"),
        "gentle_cem_residual": result.get("gentle_cem_residual"),
    }
    if env is not None:
        env.video_path = None
    return job


def _fallback_add_audio_jobs(
    jobs: list[dict],
    agent: SACAgent,
    replay_lock: threading.Lock,
    final_audio: dict[int, dict],
    final_audio_lock: threading.Lock,
    *,
    reason: str,
):
    for job in jobs:
        metrics = (job.get("info") or {}).get("placement_metrics", {})
        with final_audio_lock:
            final_audio[int(job["ep"])] = {
                "ok": False,
                "error": reason,
                "reward": None,
                "released": bool(metrics.get("released", False)),
                "skipped_replay": True,
                "cem_residual": job.get("cem_residual"),
                "gentle_cem_residual": job.get("gentle_cem_residual"),
            }
        cleanup_audio_artifacts(job.get("video_path"))


def _process_audio_batch(
    jobs: list[dict],
    task_cfg: PlaceTaskConfig,
    agent: SACAgent,
    replay_lock: threading.Lock,
    final_audio: dict[int, dict],
    final_audio_lock: threading.Lock,
    *,
    keep_artifacts: bool,
    mmaudio_device: str,
    seed: int,
    worker: MMAudioCollisionWorker | None = None,
    close_worker: bool = True,
):
    if not jobs:
        return
    print(f"  [ReCAudio] batch {len(jobs)} episodes: ep {jobs[0]['ep'] + 1}..{jobs[-1]['ep'] + 1}")
    if worker is None:
        try:
            worker = MMAudioCollisionWorker(task_cfg, seed=seed, cuda_device=mmaudio_device)
        except Exception as exc:
            print(f"  [ReCAudio] worker startup failed, skipping replay insert: {exc}")
            _fallback_add_audio_jobs(
                jobs,
                agent,
                replay_lock,
                final_audio,
                final_audio_lock,
                reason=f"worker_start_failed: {exc}",
            )
            return

    try:
        for job in jobs:
            clip_path: Path | None = None
            collision_json: Path | None = None
            audio_path: Path | None = None
            try:
                contact_sec = float(job.get("contact_sec", job["release_sec"]))
                clip_path, clip_start = clip_key_segment(
                    job["video_path"],
                    contact_sec,
                    task_cfg.audio_tmp_dir,
                    duration_sec=task_cfg.mmaudio_duration,
                    pre_anchor_sec=1.0,
                )
                collision_json = (
                    Path(task_cfg.audio_tmp_dir)
                    / f"{Path(job['video_path']).stem}_collision_{uuid_like(job['ep'])}.json"
                )
                clip_collision_json = write_clip_collision_json(
                    job["audio_collision"],
                    collision_json,
                    clip_start_sec=clip_start,
                    duration_sec=task_cfg.mmaudio_duration,
                )
                output_stem = f"{Path(job['video_path']).stem}_mmaudio_{uuid_like(job['ep'])}"
                audio_path = worker.generate(
                    video_path=clip_path,
                    collision_json=collision_json,
                    output_stem=output_stem,
                    duration_sec=task_cfg.mmaudio_duration,
                )
                if audio_path is None:
                    raise RuntimeError("ReCAudio returned no audio path")
                with Path(clip_collision_json).open("r", encoding="utf-8") as _calib_f:
                    clip_collision = json.load(_calib_f)
                release_sec = float(job.get("release_sec", contact_sec))
                reward_start_sec = max(0.0, contact_sec - clip_start - 0.5)
                audio_summary = analyze_collision_audio(
                    audio_path,
                    task_cfg,
                    start_sec=reward_start_sec,
                    end_sec=task_cfg.mmaudio_duration,
                )
                audio_summary["drop_height_mm"] = float(clip_collision.get("drop_height_mm", 0.0))
                audio_summary["drop_height_source"] = clip_collision.get("drop_height_source", "")
                audio_summary["collision_event_labels"] = int(
                    clip_collision.get(
                        "source_collision_event_count",
                        len(clip_collision.get("collision_events", []) or []),
                    )
                )
                audio_summary["post_release_contact_events"] = int(
                    clip_collision.get("post_release_contact_events", 0) or 0
                )
                audio_summary["reward_start_sec"] = float(reward_start_sec)
                audio_summary["reward_start_abs_sec"] = float(clip_start + reward_start_sec)
                audio_summary["release_abs_sec"] = float(release_sec)
                audio_summary["contact_abs_sec"] = float(contact_sec)
                audio_summary["clip_start_sec"] = float(clip_start)
                if task_cfg.use_dubbed_audio_observation:
                    full_dur = float(job.get("full_duration_sec", task_cfg.mmaudio_duration))
                    n_full = max(1, int(np.ceil(full_dur * float(task_cfg.vid_fps))))
                    bg_path = Path(task_cfg.bg_audio_path)
                    bg_timeline = (
                        build_background_audio_timeline(bg_path, n_full, task_cfg)
                        if bg_path.exists()
                        else None
                    )
                    labeled_trajectory = attach_audio_observations(
                        job["trajectory"],
                        audio_path,
                        clip_start_sec=clip_start,
                        duration_sec=task_cfg.mmaudio_duration,
                        full_duration_sec=full_dur,
                        bg_timeline=bg_timeline,
                        cfg=task_cfg,
                    )
                else:
                    labeled_trajectory = job["trajectory"]
                rebuilt, terminal_reward = apply_audio_terminal_reward(
                    labeled_trajectory,
                    audio_summary,
                    task_cfg,
                )
                final_info = rebuilt[-1].get("info", job["info"]) if rebuilt else job["info"]
                final_metrics = final_info.get("placement_metrics", {})
                audio_success = _trajectory_success(final_info)
                with replay_lock:
                    replay_inserted = _add_trajectory_to_replay(agent, rebuilt, final_info)
                audio_summary["ok"] = True
                audio_summary["label_ok"] = True
                audio_summary["label_source"] = "mmaudio"
                audio_summary["terminal_reward"] = float(terminal_reward)
                audio_summary["success"] = bool(audio_success)
                audio_summary["released"] = bool(final_metrics.get("released", False))
                des_roll = final_info.get("desired_roll_deg")
                des_pitch = final_info.get("desired_pitch_deg")
                if des_roll is not None and des_pitch is not None:
                    audio_summary["commanded_wrist_tilt_deg"] = float(
                        max(abs(float(des_roll)), abs(float(des_pitch)))
                    )
                if rebuilt:
                    tilt_norms = [
                        float(max(abs(float(t["action"][1])), abs(float(t["action"][2]))))
                        for t in rebuilt
                        if t.get("action") is not None and len(t["action"]) >= 3
                    ]
                    if tilt_norms:
                        audio_summary["mean_tilt_action_norm"] = float(np.mean(tilt_norms))
                audio_summary["placement_stable"] = bool(final_metrics.get("stable", False))
                audio_summary["release_tilt_deg"] = final_metrics.get("release_tilt_deg")
                audio_summary["final_tilt_deg"] = final_metrics.get("final_tilt_deg")
                audio_summary["release_linvel"] = final_metrics.get(
                    "release_linvel",
                    audio_summary.get("release_linvel"),
                )
                audio_summary["release_angvel"] = final_metrics.get(
                    "release_angvel",
                    audio_summary.get("release_angvel"),
                )
                audio_summary["final_linvel"] = final_metrics.get("final_linvel")
                audio_summary["final_angvel"] = final_metrics.get("final_angvel")
                audio_summary["xy_slip"] = final_metrics.get("xy_slip", final_metrics.get("slip_distance"))
                audio_summary["post_release_bounce_mm"] = final_metrics.get("post_release_bounce_mm")
                audio_summary["mujoco_stable"] = bool(final_metrics.get("mujoco_stable", final_metrics.get("stable", False)))
                audio_summary["gentle_touchdown_release"] = bool(
                    final_metrics.get("gentle_touchdown_release", False)
                )
                audio_summary["release_guard_suppressed_count"] = int(
                    final_info.get("release_guard_suppressed_count", 0) or 0
                )
                audio_summary["replay_inserted"] = int(replay_inserted)
                repeat_cfg_name = (
                    "flat_refine_success_replay_repeat"
                    if bool(getattr(agent.replay, "flat_refine_mode", False))
                    else "success_replay_repeat"
                )
                audio_summary["success_replay_repeat"] = int(
                    getattr(agent.sac_cfg, repeat_cfg_name, 1)
                    if audio_success
                    else 1
                )
                audio_summary["replay_flat_refine_mode"] = bool(getattr(agent.replay, "flat_refine_mode", False))
                audio_summary["cem_residual"] = job.get("cem_residual")
                audio_summary["gentle_cem_residual"] = job.get("gentle_cem_residual")
                if bool(agent.flat_refine_frozen) and float(terminal_reward) >= 19.5 and rebuilt:
                    audio_summary["_cem_trajectory"] = [
                        (step["obs"], np.asarray(step["action"], dtype=np.float32))
                        for step in rebuilt
                    ]
                with final_audio_lock:
                    final_audio[int(job["ep"])] = audio_summary
            except Exception as exc:
                print(f"  [ReCAudio] ep {job['ep'] + 1} failed, skipping replay insert: {exc}")
                metrics = (job.get("info") or {}).get("placement_metrics", {})
                with final_audio_lock:
                    final_audio[int(job["ep"])] = {
                        "ok": False,
                        "error": str(exc),
                        "reward": None,
                        "released": bool(metrics.get("released", False)),
                        "skipped_replay": True,
                        "cem_residual": job.get("cem_residual"),
                        "gentle_cem_residual": job.get("gentle_cem_residual"),
                    }
            finally:
                if not keep_artifacts:
                    cleanup_audio_artifacts(job.get("video_path"), clip_path, collision_json, audio_path)
    finally:
        if close_worker:
            worker.close()


def uuid_like(value: int) -> str:
    return f"{int(value):06d}_{random.getrandbits(32):08x}"


def _gentle_cem_log_fields(
    agent: SACAgent,
    payload: dict,
    update: dict | None,
) -> dict:
    residual = payload.get("gentle_cem_residual")
    has_residual = residual is not None
    fields = {
        "gentle_cem_active": bool(agent.gentle_cem.active),
        "gentle_cem_enabled": bool(agent.gentle_cem.enabled),
        "gentle_cem_sampled": bool(has_residual),
        "gentle_cem_residual": residual,
        "gentle_cem_mean": agent.gentle_cem.mean.astype(float).tolist(),
        "gentle_cem_std": agent.gentle_cem.std.astype(float).tolist(),
        "gentle_cem_best_residual": (
            None
            if agent.gentle_cem.best_residual is None
            else agent.gentle_cem.best_residual.astype(float).tolist()
        ),
        "gentle_cem_best_impact_db": float(agent.gentle_cem.best_impact_db_value()),
        "gentle_cem_best_drop_height_mm": agent.gentle_cem.best_drop_height_mm,
        "gentle_cem_best_score": float(agent.gentle_cem.best_score),
        "gentle_cem_hard_locked": bool(getattr(agent.gentle_cem, "hard_locked_best", False)),
        "gentle_cem_hard_lock_ep": getattr(agent.gentle_cem, "hard_lock_ep", None),
        "gentle_cem_update_count": int(agent.gentle_cem.update_count),
        "gentle_cem_archive_size": int(len(agent.gentle_cem.archive)),
    }
    if update:
        fields.update(
            {
                "gentle_cem_score": update.get("score"),
                "gentle_cem_update_ep": update.get("ep"),
                "gentle_cem_jumped": bool(update.get("cem_jumped", False)),
                "gentle_cem_update_hard_locked": bool(update.get("cem_hard_locked", False)),
                "gentle_cem_updated": bool(update.get("cem_updated", False)),
                "gentle_cem_locked": bool(update.get("cem_locked", False)),
                "gentle_cem_ignored": bool(update.get("cem_ignored", False)),
                "gentle_cem_ignore_reason": update.get("cem_ignore_reason"),
                "gentle_cem_update_residual": (
                    update["residual"].astype(float).tolist()
                    if hasattr(update.get("residual"), "astype")
                    else update.get("residual")
                ),
            }
        )
    else:
        fields.update(
            {
                "gentle_cem_score": None,
                "gentle_cem_update_ep": None,
                "gentle_cem_jumped": False,
                "gentle_cem_update_hard_locked": False,
                "gentle_cem_updated": False,
                "gentle_cem_locked": False,
                "gentle_cem_ignored": False,
                "gentle_cem_ignore_reason": None,
                "gentle_cem_update_residual": None,
            }
        )
    return fields


def _stable_cem_log_fields(
    agent: SACAgent,
    payload: dict,
    update: dict | None,
) -> dict:
    stable_cem = agent.stable_cem
    fields = {
        "stable_cem_active": bool(stable_cem.active),
        "stable_cem_enabled": bool(stable_cem.enabled),
        "stable_cem_mean": stable_cem.mean.tolist(),
        "stable_cem_std": stable_cem.std.tolist(),
        "stable_cem_best_score": float(stable_cem.best_score),
        "stable_cem_best_residual": (
            None
            if stable_cem.best_residual is None
            else stable_cem.best_residual.astype(float).tolist()
        ),
        "stable_cem_hard_locked": bool(getattr(stable_cem, "hard_locked_best", False)),
        "stable_cem_best_confirm_count": int(sum(getattr(stable_cem, "best_confirm_history", []) or [])),
        "stable_cem_best_confirm_window": int(len(getattr(stable_cem, "best_confirm_history", []) or [])),
        "stable_cem_hard_lock_bad_count": int(sum(not x for x in (getattr(stable_cem, "hard_lock_eval_history", []) or []))),
        "stable_cem_hard_lock_window": int(len(getattr(stable_cem, "hard_lock_eval_history", []) or [])),
        "stable_cem_update_count": int(stable_cem.update_count),
        "stable_cem_archive_size": int(len(stable_cem.archive)),
    }
    if update:
        fields.update({
            "stable_cem_score": update.get("score"),
            "stable_cem_jumped": bool(update.get("cem_jumped", False)),
            "stable_cem_updated": bool(update.get("cem_updated", False)),
            "stable_cem_ignored": bool(update.get("cem_ignored", False)),
            "stable_cem_ignore_reason": update.get("cem_ignore_reason"),
            "stable_cem_update_hard_locked": bool(update.get("cem_hard_locked_best", False)),
            "stable_cem_update_confirm_count": update.get("cem_best_confirm_count"),
            "stable_cem_update_confirm_window": update.get("cem_best_confirm_window"),
            "stable_cem_update_hard_unlocked": bool(update.get("cem_hard_unlocked", False)),
            "stable_cem_update_hard_lock_ok": update.get("cem_hard_lock_ok"),
            "stable_cem_update_hard_lock_bad_count": update.get("cem_hard_lock_bad_count"),
            "stable_cem_update_hard_lock_window": update.get("cem_hard_lock_window"),
            "stable_cem_update_hard_unlock_bad_count": update.get("cem_hard_unlock_bad_count"),
            "stable_cem_update_hard_unlock_window": update.get("cem_hard_unlock_window"),
        })
    else:
        fields.update({
            "stable_cem_score": None,
            "stable_cem_jumped": False,
            "stable_cem_updated": False,
            "stable_cem_ignored": False,
            "stable_cem_ignore_reason": None,
        })
    return fields


def _mujoco_label_payload(info: dict, task_cfg: PlaceTaskConfig) -> dict:
    metrics = info.get("placement_metrics", {}) if isinstance(info, dict) else {}
    collision = info.get("audio_collision", {}) if isinstance(info, dict) else {}
    drop_height_mm = collision.get(
        "drop_height_mm",
        float(metrics.get("release_root_gap", 0.0) or 0.0) * 1000.0,
    )
    slip_distance = float(metrics.get("slip_distance", metrics.get("xy_slip", 0.0)) or 0.0)
    slip_mm = float(metrics.get("mujoco_slip_distance_mm", slip_distance * 1000.0) or 0.0)
    released = bool(metrics.get("released", info.get("released", False)))
    release_tilt = abs(float(metrics.get("release_tilt_deg", 1e9) or 1e9))
    final_tilt = abs(float(metrics.get("final_tilt_deg", 1e9) or 1e9))
    final_linvel = float(metrics.get("final_linvel", 1e9) or 1e9)
    final_angvel = float(metrics.get("final_angvel", 1e9) or 1e9)
    release_in_contact = bool(
        int(metrics.get("release_contact_count", 0) or 0) > 0
        and not bool(metrics.get("gentle_touchdown_release", False))
        and (
            float(metrics.get("release_contact_force", 0.0) or 0.0)
            > float(getattr(task_cfg, "release_contact_force_max", 0.0))
            or float(metrics.get("release_contact_penetration", 0.0) or 0.0)
            > float(getattr(task_cfg, "release_contact_penetration_max", 0.0))
        )
    )
    valid_release = bool(
        released
        and not metrics.get("timeout", False)
        and not metrics.get("grasp_failed", False)
        and not metrics.get("pre_release_contact", False)
        and not release_in_contact
        and not metrics.get("no_table_contact", False)
    )
    gentle = bool(
        valid_release
        and float(drop_height_mm) <= float(getattr(task_cfg, "mujoco_gentle_drop_mm", 10.0))
    )
    stable = bool(
        gentle
        and release_tilt <= float(getattr(task_cfg, "mujoco_stable_release_tilt_deg", 5.0))
        and final_tilt <= float(getattr(task_cfg, "mujoco_stable_final_tilt_deg", 5.0))
        and slip_mm <= float(getattr(task_cfg, "mujoco_stable_slip_mm", 2.0))
        and final_linvel <= float(getattr(task_cfg, "stable_linvel_max", 0.06))
        and final_angvel <= float(getattr(task_cfg, "stable_angvel_max", 0.45))
    )
    return {
        "released": released,
        "mujoco_label": True,
        "mujoco_valid_release": valid_release,
        "mujoco_release_in_contact": release_in_contact,
        "gentle": gentle,
        "audio_gentle": gentle,
        "stable": stable,
        "flat": stable,
        "drop_height_mm": float(drop_height_mm),
        "impact_db": None,
        "gate_level": 4 if stable else 2 if gentle else 1 if released else 0,
        "gate_fail_reason": metrics.get("gate_fail_reason"),
        "release_tilt_deg": release_tilt,
        "final_tilt_deg": final_tilt,
        "final_linvel": final_linvel,
        "final_angvel": final_angvel,
        "xy_slip": slip_distance,
        "slip_distance": slip_distance,
        "slip_distance_mm": slip_mm,
        "mujoco_gentle": gentle,
        "mujoco_stable": stable,
        "mujoco_success": stable,
        "mujoco_pose_ok": bool(
            release_tilt <= float(getattr(task_cfg, "mujoco_stable_release_tilt_deg", 5.0))
            and final_tilt <= float(getattr(task_cfg, "mujoco_stable_final_tilt_deg", 5.0))
        ),
        "mujoco_no_slip": bool(slip_mm <= float(getattr(task_cfg, "mujoco_stable_slip_mm", 2.0))),
        "post_release_bounce_mm": float(metrics.get("post_release_bounce_mm", 0.0) or 0.0),
        "post_release_contact_events": int(collision.get("post_release_contact_events", 0) or 0),
        "flat_audio_score": 0.0 if stable else 1.0,
        "late_energy_ratio": 0.0,
        "secondary_peak_score": 0.0,
        "effective_audio_event_count": 1 if stable else 2,
    }


def _json_safe(value):
    if isinstance(value, np.ndarray):
        return value.astype(float).tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _mujoco_gentle_cem_update(agent: SACAgent, ep: int, payload: dict) -> dict | None:
    residual = agent.gentle_cem.pending.pop(int(ep), None)
    if residual is None or not agent.gentle_cem.enabled or not agent.gentle_cem.active:
        return None
    if not bool(payload.get("released", False)):
        item = {
            "ep": int(ep),
            "residual": residual.copy(),
            "score": float(getattr(agent.sac_cfg, "gentle_cem_bad_penalty", 50.0) * 2.0),
            "drop_height_mm": payload.get("drop_height_mm"),
            "released": False,
            "gentle": False,
            "flat": False,
            "stable": False,
            "cem_ignored": True,
            "cem_ignore_reason": "not_released",
        }
        return item
    drop = float(payload.get("drop_height_mm", 1e9) or 1e9)
    bad = float(getattr(agent.sac_cfg, "gentle_cem_bad_penalty", 50.0))
    target = float(getattr(agent.task_cfg, "mujoco_gentle_drop_mm", 10.0))
    min_valid = float(getattr(agent.sac_cfg, "gentle_cem_min_valid_drop_height_mm", 1e-6))
    release_tilt = abs(float(payload.get("release_tilt_deg", 1e9) or 1e9))
    final_tilt = abs(float(payload.get("final_tilt_deg", 1e9) or 1e9))
    slip_mm = abs(float(payload.get("slip_distance_mm", 1e9) or 1e9))
    pose_gate = float(getattr(agent.sac_cfg, "mujoco_height_lock_max_release_tilt_deg", 12.0))
    final_gate = float(getattr(agent.sac_cfg, "mujoco_height_lock_max_final_tilt_deg", 12.0))
    slip_gate = float(getattr(agent.sac_cfg, "mujoco_height_lock_max_slip_mm", 3.0))
    score = drop
    if drop < min_valid:
        score += bad
    if drop <= target:
        score -= float(getattr(agent.sac_cfg, "gentle_cem_low_drop_bonus", 25.0))
    score += 0.9 * max(0.0, release_tilt - pose_gate)
    score += 0.6 * max(0.0, final_tilt - final_gate)
    score += 5.0 * max(0.0, slip_mm - slip_gate)
    item = {
        "ep": int(ep),
        "residual": residual.copy(),
        "score": float(score),
        "impact_db": None,
        "drop_height_mm": float(drop),
        "release_tilt_deg": float(release_tilt),
        "final_tilt_deg": float(final_tilt),
        "slip_distance_mm": float(slip_mm),
        "gate_level": payload.get("gate_level"),
        "gate_fail_reason": payload.get("gate_fail_reason"),
        "released": True,
        "gentle": bool(payload.get("gentle", False)),
        "flat": bool(payload.get("flat", False)),
        "stable": bool(payload.get("stable", False)),
    }
    agent.gentle_cem.history.append(item)
    agent.gentle_cem.archive.append({**item, "residual": residual.copy()})
    max_size = max(1, int(getattr(agent.sac_cfg, "gentle_cem_archive_size", 32)))
    agent.gentle_cem.archive = sorted(agent.gentle_cem.archive, key=lambda x: float(x["score"]))[:max_size]

    current_drop = agent.gentle_cem.best_drop_height_mm
    improve = current_drop is None or drop < float(current_drop) - 0.25
    first = agent.gentle_cem.best_residual is None
    height_lock_quality = bool(
        payload.get("gentle", False)
        and release_tilt <= pose_gate
        and final_tilt <= final_gate
        and slip_mm <= slip_gate
    )
    good_lock = bool(height_lock_quality)
    should_jump = bool(height_lock_quality) and (
        first or improve or (good_lock and not bool(agent.gentle_cem.hard_locked_best))
    )
    score_improve = score < float(agent.gentle_cem.best_score) - float(
        getattr(agent.sac_cfg, "gentle_cem_best_jump_improve_score", 0.05)
    )
    should_jump = should_jump or (bool(height_lock_quality) and score_improve)
    if should_jump:
        agent.gentle_cem.best_residual = residual.copy()
        agent.gentle_cem.best_drop_height_mm = float(drop)
        agent.gentle_cem.best_score = float(score)
        agent.gentle_cem.best_impact_db = 0.0
        agent.gentle_cem.mean = residual.copy()
        agent.gentle_cem.hard_locked_best = good_lock
        agent.gentle_cem.hard_lock_ep = int(ep) if good_lock else agent.gentle_cem.hard_lock_ep
        std_name = "gentle_cem_hard_lock_std" if good_lock else "gentle_cem_lock_std"
        jump_std = float(getattr(agent.sac_cfg, std_name, 0.02))
        min_std = float(getattr(agent.sac_cfg, "gentle_cem_min_std", 0.02))
        agent.gentle_cem.std = np.full(2, max(jump_std, min_std), dtype=np.float32)
        agent.gentle_cem.jump_lock_remaining = int(
            getattr(
                agent.sac_cfg,
                "gentle_cem_hard_lock_episodes" if good_lock else "gentle_cem_jump_lock_episodes",
                24,
            )
        )
        agent.gentle_cem._anchor_to_best()
        agent.gentle_cem.update_count += 1
        item["cem_jumped"] = True
        item["cem_hard_locked"] = good_lock
        item["cem_mean"] = agent.gentle_cem.mean.tolist()
        item["cem_std"] = agent.gentle_cem.std.tolist()
        return item

    update_every = max(2, int(getattr(agent.sac_cfg, "gentle_cem_update_every", 8)))
    if len(agent.gentle_cem.history) >= update_every:
        recent = agent.gentle_cem.history[-update_every:]
        elite_n = max(1, int(len(recent) * float(getattr(agent.sac_cfg, "gentle_cem_elite_frac", 0.35))))
        elites = sorted(recent + agent.gentle_cem.archive, key=lambda x: float(x["score"]))[:elite_n]
        elite_res = np.stack([x["residual"] for x in elites]).astype(np.float32)
        elite_mean = elite_res.mean(axis=0)
        elite_std = np.maximum(elite_res.std(axis=0), 1e-6)
        min_std = float(getattr(agent.sac_cfg, "gentle_cem_min_std", 0.02))
        max_std = float(getattr(agent.sac_cfg, "gentle_cem_max_std", 0.50))
        smoothing = float(getattr(agent.sac_cfg, "gentle_cem_smoothing", 0.40))
        max_res = float(getattr(agent.sac_cfg, "gentle_cem_max_residual", 1.0))
        agent.gentle_cem.mean = np.clip(
            (1.0 - smoothing) * agent.gentle_cem.mean + smoothing * elite_mean,
            -max_res,
            max_res,
        ).astype(np.float32)
        agent.gentle_cem.std = np.clip(
            (1.0 - smoothing) * agent.gentle_cem.std + smoothing * elite_std,
            min_std,
            max_std,
        ).astype(np.float32)
        agent.gentle_cem._anchor_to_best()
        agent.gentle_cem.update_count += 1
        item["cem_updated"] = True
        item["cem_mean"] = agent.gentle_cem.mean.tolist()
        item["cem_std"] = agent.gentle_cem.std.tolist()
    return item


def _split_devices(value: str | None, fallback: str = "0") -> list[str]:
    raw = value if value not in (None, "") else fallback
    devices = [part.strip() for part in str(raw).split(",") if part.strip()]
    return devices or [str(fallback)]


def _resolve_auto_devices(
    mmaudio_arg: str | None,
    mmaudio_fallback: str,
    mujoco_arg: str | None,
    mujoco_fallback: str,
    audio_workers: int,
) -> tuple[list[str], list[str], int]:
    """Resolve GPU assignments automatically for 1-, 2-, 3-, or 4+-GPU hosts."""
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if mmaudio_arg is None or str(mmaudio_arg).strip().lower() == "auto":
        if n_gpus <= 1:
            mmaudio_devices = ["0"]
            audio_workers = min(max(1, audio_workers), 1)
        elif n_gpus == 2:
            mmaudio_devices = ["1"]
            audio_workers = min(max(1, audio_workers), 1)
        else:
            mmaudio_devices = ["1", "2"]
    else:
        mmaudio_devices = _split_devices(mmaudio_arg, fallback=mmaudio_fallback)

    if mujoco_arg is None or str(mujoco_arg).strip().lower() == "auto":
        if n_gpus >= 4:
            mujoco_devices = ["0", "3"]
        else:
            mujoco_devices = ["0"]
    else:
        mujoco_devices = _split_devices(mujoco_arg, fallback=mujoco_fallback)

    return mmaudio_devices, mujoco_devices, max(1, int(audio_workers))


def _parse_float_list(value: str) -> list[float]:
    vals = [float(part.strip()) for part in str(value).split(",") if part.strip()]
    return vals or [float(TASK_CFG.start_tcp_height_above_table)]


def _curriculum_height_for_episode(task_cfg: PlaceTaskConfig, sac_cfg: SACConfig, ep: int) -> float:
    override = float(getattr(sac_cfg, "height_curriculum_override_height", 0.0) or 0.0)
    if override > 0.0:
        return max(override, float(getattr(task_cfg, "min_start_tcp_height_above_table", override)))
    if not bool(getattr(sac_cfg, "height_curriculum", False)):
        height = float(task_cfg.start_tcp_height_above_table)
        return max(height, float(getattr(task_cfg, "min_start_tcp_height_above_table", height)))
    heights = _parse_float_list(getattr(sac_cfg, "height_curriculum_heights", ""))
    stage_len = max(1, int(getattr(sac_cfg, "height_curriculum_stage_episodes", 1)))
    idx = min(len(heights) - 1, max(0, int(ep) // stage_len))
    height = float(heights[idx])
    return max(height, float(getattr(task_cfg, "min_start_tcp_height_above_table", height)))


def _curriculum_height_for_stage(task_cfg: PlaceTaskConfig, sac_cfg: SACConfig, stage_idx: int) -> float:
    heights = _parse_float_list(getattr(sac_cfg, "height_curriculum_heights", ""))
    idx = min(len(heights) - 1, max(0, int(stage_idx)))
    height = float(heights[idx])
    return max(height, float(getattr(task_cfg, "min_start_tcp_height_above_table", height)))


def _task_cfg_for_episode(task_cfg: PlaceTaskConfig, sac_cfg: SACConfig, ep: int) -> PlaceTaskConfig:
    return replace(
        task_cfg,
        start_tcp_height_above_table=_curriculum_height_for_episode(task_cfg, sac_cfg, ep),
    )


def _task_cfg_with_flat_action_mode(
    task_cfg: PlaceTaskConfig,
    sac_cfg: SACConfig,
    *,
    flat_refine_active: bool,
) -> PlaceTaskConfig:
    use_absolute = (
        (not bool(getattr(task_cfg, "paper_g2s_curriculum", False)))
        and bool(flat_refine_active)
        and bool(getattr(sac_cfg, "flat_refine_absolute_tool_tilt", False))
    )
    return replace(
        task_cfg,
        absolute_tool_tilt_action=use_absolute,
        absolute_tool_tilt_max_deg=float(
            getattr(sac_cfg, "flat_refine_absolute_tool_tilt_max_deg", task_cfg.absolute_tool_tilt_max_deg)
        ),
    )


def _task_overrides_for_episode(task_cfg: PlaceTaskConfig, sac_cfg: SACConfig, ep: int) -> dict[str, float]:
    return {
        "start_tcp_height_above_table": _curriculum_height_for_episode(task_cfg, sac_cfg, ep),
        "absolute_tool_tilt_action": bool(getattr(task_cfg, "absolute_tool_tilt_action", False)),
        "absolute_tool_tilt_max_deg": float(
            getattr(task_cfg, "absolute_tool_tilt_max_deg", task_cfg.max_abs_tool_tilt_deg)
        ),
    }


def _apply_env_task_overrides(env: AdaptivePlaceEnv, overrides: dict):
    if not overrides:
        return
    env.cfg = replace(env.cfg, **overrides)
    env.reward_helper.cfg = env.cfg


def _cap_num_envs(requested: int, max_num_envs: int) -> int:
    requested_i = max(1, int(requested))
    max_i = max(1, int(max_num_envs))
    return min(requested_i, max_i)


def train(args: argparse.Namespace):
    task_cfg = replace(
        TASK_CFG,
        checkpoint_dir=args.checkpoint_dir,
        video_dir=args.video_dir,
        run_dir=args.run_dir,
        log_dir=args.log_dir,
        audio_tmp_dir=args.audio_tmp_dir,
        mmaudio_output_dir=args.mmaudio_output_dir,
        mmaudio_checkpoint=args.mmaudio_checkpoint,
        recaudio_elc_checkpoint=args.recaudio_elc_checkpoint,
        mmaudio_model=args.mmaudio_model,
        mmaudio_prompt=args.mmaudio_prompt,
        mmaudio_cfg_strength=args.mmaudio_cfg_strength,
        mmaudio_num_steps=args.mmaudio_num_steps,
        mmaudio_use_real_video_features=args.mmaudio_use_real_video_features,
        use_paper_audio_reward=args.paper_audio_reward,
        paper_g2s_curriculum=args.paper_g2s_curriculum,
        audio_reward_scale=args.audio_reward_scale,
        audio_gentle_db=args.audio_gentle_db,
        audio_hard_db=args.audio_hard_db,
        audio_min_valid_impact_db=args.audio_min_valid_impact_db,
        audio_tail_quiet_db=args.audio_tail_quiet_db,
        audio_tail_loud_db=args.audio_tail_loud_db,
        audio_event_floor_db=args.audio_event_floor_db,
        audio_event_rel_db=args.audio_event_rel_db,
        audio_event_min_separation_sec=args.audio_event_min_separation_sec,
        audio_loudness_window_sec=args.audio_loudness_window_sec,
        audio_tail_offset_sec=args.audio_tail_offset_sec,
        audio_tail_window_sec=args.audio_tail_window_sec,
        audio_stability_reward=(
            args.audio_flatness_reward
            if args.audio_flatness_reward is not None
            else args.audio_stability_reward
        ),
        audio_flatness_reward=(
            args.audio_flatness_reward
            if args.audio_flatness_reward is not None
            else args.audio_stability_reward
        ),
        audio_gentleness_reward=args.audio_gentleness_reward,
        audio_contact_reward=args.audio_contact_reward,
        audio_hard_penalty=args.audio_hard_penalty,
        audio_count_decay=args.audio_count_decay,
        audio_extra_event_penalty=args.audio_extra_event_penalty,
        audio_silence_penalty=args.audio_silence_penalty,
        audio_credit_sample_n=args.audio_credit_sample_n,
        audio_credit_success_reward=args.audio_credit_success_reward,
        audio_credit_success_min_fraction=args.audio_credit_success_min_fraction,
        audio_credit_success_min_fraction_refine=args.audio_credit_success_min_fraction_refine,
        audio_credit_loud_penalty=args.audio_credit_loud_penalty,
        audio_credit_multi_event_penalty=args.audio_credit_multi_event_penalty,
        audio_credit_release_gate_weighted=args.audio_credit_release_gate_weighted,
        audio_credit_release_gate_floor=args.audio_credit_release_gate_floor,
        audio_credit_release_gate_power=args.audio_credit_release_gate_power,
        no_release_credit_sample_n=args.no_release_credit_sample_n,
        no_release_credit_penalty=args.no_release_credit_penalty,
        no_release_replay_sample_n=args.no_release_replay_sample_n,
        pre_release_contact_credit_penalty=args.pre_release_contact_credit_penalty,
        pre_release_contact_descent_penalty=args.pre_release_contact_descent_penalty,
        valid_release_credit_sample_n=args.valid_release_credit_sample_n,
        valid_release_credit_reward=args.valid_release_credit_reward,
        valid_release_credit_min_time_s=args.valid_release_credit_min_time_s,
        valid_release_credit_time_ramp_s=args.valid_release_credit_time_ramp_s,
        audio_credit_loud_descent_reward=args.audio_credit_loud_descent_reward,
        audio_credit_descent_action_min=args.audio_credit_descent_action_min,
        audio_credit_descent_max_time_s=args.audio_credit_descent_max_time_s,
        audio_credit_descent_late_fade_s=args.audio_credit_descent_late_fade_s,
        audio_credit_early_loud_penalty=args.audio_credit_early_loud_penalty,
        audio_credit_early_release_time_s=args.audio_credit_early_release_time_s,
        audio_credit_early_release_ramp_s=args.audio_credit_early_release_ramp_s,
        flat_refine_release_gate_margin=args.flat_refine_release_gate_margin,
        log_mujoco_diagnostics=args.log_mujoco_diagnostics,
        mujoco_flat_credit_sample_n=args.mujoco_flat_credit_sample_n,
        mujoco_flat_credit_penalty=args.mujoco_flat_credit_penalty,
        mujoco_flat_credit_success_reward=args.mujoco_flat_credit_success_reward,
        mujoco_flat_credit_pose_weight=args.mujoco_flat_credit_pose_weight,
        mujoco_flat_credit_near_deg=args.mujoco_flat_credit_near_deg,
        mujoco_flat_credit_near_reward=args.mujoco_flat_credit_near_reward,
        mujoco_flat_credit_near_penalty_scale=args.mujoco_flat_credit_near_penalty_scale,
        contact_guided_placement=args.contact_guided_placement,
        pre_contact_descent_reward=args.pre_contact_descent_reward,
        pre_contact_release_penalty=args.pre_contact_release_penalty,
        gentle_contact_hold_reward=args.gentle_contact_hold_reward,
        gentle_contact_release_reward=args.gentle_contact_release_reward,
        contact_force_penalty=args.contact_force_penalty,
        mujoco_gentle_stable_reward=args.mujoco_gentle_stable_reward,
        mujoco_gentle_drop_mm=args.mujoco_gentle_drop_mm,
        mujoco_stable_release_tilt_deg=args.mujoco_stable_release_tilt_deg,
        mujoco_stable_final_tilt_deg=args.mujoco_stable_final_tilt_deg,
        mujoco_stable_slip_mm=args.mujoco_stable_slip_mm,
        mujoco_reward_invalid=args.mujoco_reward_invalid,
        mujoco_reward_released_base=args.mujoco_reward_released_base,
        mujoco_reward_gentle_base=args.mujoco_reward_gentle_base,
        mujoco_reward_success_base=args.mujoco_reward_success_base,
        mujoco_reward_drop_weight=args.mujoco_reward_drop_weight,
        mujoco_reward_tilt_weight=args.mujoco_reward_tilt_weight,
        mujoco_reward_slip_weight=args.mujoco_reward_slip_weight,
        mujoco_reward_motion_weight=args.mujoco_reward_motion_weight,
        enforce_contact_before_release=args.enforce_contact_before_release,
        single_placement_attempt=args.single_placement_attempt,
        gate_gentle_loudness_min=args.gate_gentle_loudness_min,
        gate_no_release_penalty=args.gate_no_release_penalty,
        gate_timeout_penalty=args.gate_timeout_penalty,
        gate_max_release_time_s=args.gate_max_release_time_s,
        gate_late_release_penalty=args.gate_late_release_penalty,
        gate_g5_refine=args.gate_g5_refine,
        gate_g5_auto_refine=args.gate_g5_auto_refine,
        gate_g5_auto_refine_window=args.gate_g5_auto_refine_window,
        gate_g5_auto_refine_threshold=args.gate_g5_auto_refine_threshold,
        gate_g5_loudness_margin_max=args.gate_g5_loudness_margin_max,
        gate_g5_refine_base=args.gate_g5_refine_base,
        gate_g5_refine_loudness_margin_max=args.gate_g5_refine_loudness_margin_max,
        gate_audio_event_dedup=args.gate_audio_event_dedup,
        gate_event_dedup_max_raw_events=args.gate_event_dedup_max_raw_events,
        gate_event_dedup_max_gap_sec=args.gate_event_dedup_max_gap_sec,
        gate_event_dedup_settle_window_sec=args.gate_event_dedup_settle_window_sec,
        gate_event_dedup_secondary_drop_db=args.gate_event_dedup_secondary_drop_db,
        gate_dedup_success_penalty=args.gate_dedup_success_penalty,
        gate_disable_flat_reward=args.gate_disable_flat_reward,
        gate_flat_source=args.gate_flat_source,
        gate_best_switch_flat_source=args.gate_best_switch_flat_source,
        gate_audio_flat_score_start=args.gate_audio_flat_score_start,
        gate_audio_flat_score_target=args.gate_audio_flat_score_target,
        gate_audio_flat_tighten_labels=args.gate_audio_flat_tighten_labels,
        gate_mujoco_flat_tilt_deg=args.gate_mujoco_flat_tilt_deg,
        gate_mujoco_flat_tilt_start_deg=args.gate_mujoco_flat_tilt_start_deg,
        gate_mujoco_flat_release_tilt_deg=args.gate_mujoco_flat_release_tilt_deg,
        gate_mujoco_flat_release_tilt_start_deg=args.gate_mujoco_flat_release_tilt_start_deg,
        gate_mujoco_flat_tighten_labels=args.gate_mujoco_flat_tighten_labels,
        gate_mujoco_flat_release_tilt_bad_deg=args.gate_mujoco_flat_release_tilt_bad_deg,
        gate_mujoco_flat_release_weight=args.gate_mujoco_flat_release_weight,
        gate_mujoco_flat_motion_weight=args.gate_mujoco_flat_motion_weight,
        gate_mujoco_flat_slip_weight=args.gate_mujoco_flat_slip_weight,
        gate_mujoco_flat_g5_margin=args.gate_mujoco_flat_g5_margin,
        gate_mujoco_flat_g5_tilt_penalty=args.gate_mujoco_flat_g5_tilt_penalty,
        gate_mujoco_flat_angvel_max=args.gate_mujoco_flat_angvel_max,
        gate_mujoco_flat_linvel_max=args.gate_mujoco_flat_linvel_max,
        gate_mujoco_flat_slip_max=args.gate_mujoco_flat_slip_max,
        gate_collapse_recovery_lr_factor=args.gate_collapse_recovery_lr_factor,
        gate_collapse_recovery_min_actor_lr=args.gate_collapse_recovery_min_actor_lr,
        freeze_height_after_best=args.freeze_height_after_best,
        gate_g2_soft_event_loudness_margin=args.gate_g2_soft_event_loudness_margin,
        gate_g2_soft_event_tail_margin=args.gate_g2_soft_event_tail_margin,
        min_release_time_s=args.min_release_time_s,
        release_linvel_max=args.release_linvel_max,
        release_angvel_max=args.release_angvel_max,
        gate_early_release_penalty=args.gate_early_release_penalty,
        gate_release_speed_penalty=args.gate_release_speed_penalty,
        gate_use_drop_height_limits=args.gate_use_drop_height_limits,
        gate_use_height_gradient=args.gate_use_height_gradient,
        gate_target_drop_height_mm=args.gate_target_drop_height_mm,
        gate_max_flat_drop_height_mm=args.gate_max_flat_drop_height_mm,
        gate_invalid_drop_height_mm=args.gate_invalid_drop_height_mm,
        gate_height_gradient_upper_mm=args.gate_height_gradient_upper_mm,
        gate_g0_height_margin_max=args.gate_g0_height_margin_max,
        gate_g0_height_penalty_max=args.gate_g0_height_penalty_max,
        gate_g2_height_margin_max=args.gate_g2_height_margin_max,
        gate_g2_height_penalty_max=args.gate_g2_height_penalty_max,
        release_contact_force_max=args.release_contact_force_max,
        release_contact_penetration_max=args.release_contact_penetration_max,
        use_dubbed_audio_observation=args.use_dubbed_audio_observation,
        suppress_release_above_root_gap=args.suppress_release_above_root_gap,
        release_guard_root_gap_max=args.release_guard_root_gap_max,
        pre_release_shaping=args.pre_release_shaping,
        pre_release_time_penalty=args.pre_release_time_penalty,
        pre_release_action_penalty=args.pre_release_action_penalty,
        pre_release_height_target=args.pre_release_height_target,
        pre_release_height_tolerance=args.pre_release_height_tolerance,
        pre_release_height_penalty=args.pre_release_height_penalty,
        pre_release_descent_bonus=args.pre_release_descent_bonus,
        pre_release_high_gate_penalty=args.pre_release_high_gate_penalty,
        pre_release_tilt_tolerance_deg=args.pre_release_tilt_tolerance_deg,
        pre_release_tilt_penalty=args.pre_release_tilt_penalty,
        pre_release_contact_penalty=args.pre_release_contact_penalty,
        release_process_reward=args.release_process_reward,
        release_height_penalty=args.release_height_penalty,
        release_tilt_penalty=args.release_tilt_penalty,
        start_tcp_height_above_table=args.start_tcp_height_above_table,
        start_tcp_height_noise=args.start_tcp_height_noise,
        min_start_tcp_height_above_table=args.min_start_tcp_height_above_table,
        max_lift_above_start_m=args.max_lift_above_start_m,
        transfer_held_root_gap_min=args.transfer_held_root_gap_min,
        nominal_tool_roll_deg=args.nominal_tool_roll_deg,
        nominal_tool_pitch_deg=args.nominal_tool_pitch_deg,
        initial_tool_tilt_deg=args.initial_tool_tilt_deg,
        reset_auto_descent=args.reset_auto_descent,
        auto_descent_target_root_gap=args.auto_descent_target_root_gap,
    )
    replay_capacity = int(args.replay_capacity)
    num_envs = _cap_num_envs(args.num_envs, args.max_num_envs)
    sac_cfg = replace(
        SAC_CFG,
        total_episodes=args.episodes,
        warmup_episodes=args.warmup_episodes,
        batch_size=args.batch_size,
        replay_capacity=replay_capacity,
        updates_per_episode=args.updates_per_episode,
        seed=args.seed,
        num_envs=num_envs,
        audio_batch_size=args.audio_batch_size,
        audio_workers=args.audio_workers,
        audio_fail_sample_n=args.audio_fail_sample_n,
        audio_loud_failure_repeat=args.audio_loud_failure_repeat,
        audio_multi_event_failure_repeat=args.audio_multi_event_failure_repeat,
        input_modality=args.input_modality,
        audio_anti_release_sample_n=args.audio_anti_release_sample_n,
        height_curriculum=args.height_curriculum,
        height_curriculum_heights=args.height_curriculum_heights,
        height_curriculum_stage_episodes=args.height_curriculum_stage_episodes,
        height_curriculum_adaptive=args.height_curriculum_adaptive,
        height_curriculum_success_window=args.height_curriculum_success_window,
        height_curriculum_success_threshold=args.height_curriculum_success_threshold,
        height_curriculum_min_stage_episodes=args.height_curriculum_min_stage_episodes,
        height_curriculum_rehearsal_fraction=args.height_curriculum_rehearsal_fraction,
        her_k=args.her_k,
        her_terminal_window=args.her_terminal_window,
        success_replay_repeat=args.success_replay_repeat,
        flat_refine_replay_retain_recent=args.flat_refine_replay_retain_recent,
        flat_refine_success_replay_repeat=args.flat_refine_success_replay_repeat,
        flat_refine_her_k=args.flat_refine_her_k,
        flat_refine_success_sample_fraction=args.flat_refine_success_sample_fraction,
        flat_refine_near_flat_replay_repeat=args.flat_refine_near_flat_replay_repeat,
        flat_refine_near_flat_deg=args.flat_refine_near_flat_deg,
        cem_refine_enable=args.cem_refine_enable,
        cem_refine_after_best=args.cem_refine_after_best,
        gentle_cem_enable=args.gentle_cem_enable,
        gentle_cem_update_every=args.gentle_cem_update_every,
        gentle_cem_elite_frac=args.gentle_cem_elite_frac,
        gentle_cem_init_std=args.gentle_cem_init_std,
        gentle_cem_min_std=args.gentle_cem_min_std,
        gentle_cem_max_std=args.gentle_cem_max_std,
        gentle_cem_max_residual=args.gentle_cem_max_residual,
        gentle_cem_smoothing=args.gentle_cem_smoothing,
        gentle_cem_bad_penalty=args.gentle_cem_bad_penalty,
        gentle_cem_archive_size=args.gentle_cem_archive_size,
        gentle_cem_global_sample_prob=args.gentle_cem_global_sample_prob,
        gentle_cem_archive_sample_prob=args.gentle_cem_archive_sample_prob,
        gentle_cem_archive_local_std=args.gentle_cem_archive_local_std,
        gentle_cem_best_jump_improve_db=args.gentle_cem_best_jump_improve_db,
        gentle_cem_best_jump_improve_score=args.gentle_cem_best_jump_improve_score,
        gentle_cem_gentle_db_threshold=args.gentle_cem_gentle_db_threshold,
        gentle_cem_gentle_bonus=args.gentle_cem_gentle_bonus,
        gentle_cem_target_drop_height_mm=args.gentle_cem_target_drop_height_mm,
        gentle_cem_min_valid_drop_height_mm=args.gentle_cem_min_valid_drop_height_mm,
        gentle_cem_low_drop_lock_mm=args.gentle_cem_low_drop_lock_mm,
        gentle_cem_near_low_drop_lock_mm=args.gentle_cem_near_low_drop_lock_mm,
        gentle_cem_low_drop_bonus=args.gentle_cem_low_drop_bonus,
        gentle_cem_drop_penalty_per_mm=args.gentle_cem_drop_penalty_per_mm,
        gentle_cem_best_local_sample_prob=args.gentle_cem_best_local_sample_prob,
        gentle_cem_best_local_std=args.gentle_cem_best_local_std,
        gentle_cem_hard_lock_sample_prob=args.gentle_cem_hard_lock_sample_prob,
        gentle_cem_hard_lock_std=args.gentle_cem_hard_lock_std,
        gentle_cem_hard_lock_episodes=args.gentle_cem_hard_lock_episodes,
        gentle_cem_lock_std=args.gentle_cem_lock_std,
        gentle_cem_deactivate_gentle_rate=args.gentle_cem_deactivate_gentle_rate,
        gentle_cem_deactivate_low_drop_rate=args.gentle_cem_deactivate_low_drop_rate,
        gentle_cem_deactivate_max_drop_height_mm=args.gentle_cem_deactivate_max_drop_height_mm,
        gentle_cem_deactivate_window=args.gentle_cem_deactivate_window,
        stable_cem_enable=args.stable_cem_enable,
        stable_cem_start_after_flat_lock=args.stable_cem_start_after_flat_lock,
        stable_cem_init_std=args.stable_cem_init_std,
        stable_cem_min_std=args.stable_cem_min_std,
        stable_cem_max_std=args.stable_cem_max_std,
        stable_cem_max_residual=args.stable_cem_max_residual,
        stable_cem_global_sample_prob=args.stable_cem_global_sample_prob,
        stable_cem_archive_sample_prob=args.stable_cem_archive_sample_prob,
        stable_cem_archive_local_std=args.stable_cem_archive_local_std,
        stable_cem_prelock_global_sample_prob=args.stable_cem_prelock_global_sample_prob,
        stable_cem_prelock_best_local_sample_prob=args.stable_cem_prelock_best_local_sample_prob,
        stable_cem_prelock_best_local_std=args.stable_cem_prelock_best_local_std,
        stable_cem_prelock_jump_std=args.stable_cem_prelock_jump_std,
        stable_cem_prelock_anchor_pull=args.stable_cem_prelock_anchor_pull,
        stable_cem_best_local_sample_prob=args.stable_cem_best_local_sample_prob,
        stable_cem_best_local_std=args.stable_cem_best_local_std,
        stable_cem_best_jump_std=args.stable_cem_best_jump_std,
        stable_cem_best_anchor_pull=args.stable_cem_best_anchor_pull,
        stable_cem_hard_lock_after_best=args.stable_cem_hard_lock_after_best,
        stable_cem_hard_lock_std=args.stable_cem_hard_lock_std,
        stable_cem_hard_lock_confirm_n=args.stable_cem_hard_lock_confirm_n,
        stable_cem_hard_lock_confirm_success_n=args.stable_cem_hard_lock_confirm_success_n,
        stable_cem_hard_lock_confirm_dist=args.stable_cem_hard_lock_confirm_dist,
        stable_cem_hard_unlock_window=args.stable_cem_hard_unlock_window,
        stable_cem_hard_unlock_bad_n=args.stable_cem_hard_unlock_bad_n,
        stable_cem_hard_unlock_std=args.stable_cem_hard_unlock_std,
        stable_cem_best_jump_improve_score=args.stable_cem_best_jump_improve_score,
        stable_cem_initial_accept_score=args.stable_cem_initial_accept_score,
        stable_cem_best_accept_score=args.stable_cem_best_accept_score,
        stable_cem_update_every=args.stable_cem_update_every,
        stable_cem_audio_weight=args.stable_cem_audio_weight,
        stable_cem_stable_weight=args.stable_cem_stable_weight,
        stable_cem_angvel_weight=args.stable_cem_angvel_weight,
        stable_cem_slip_weight=args.stable_cem_slip_weight,
        stable_cem_bounce_weight=args.stable_cem_bounce_weight,
        stable_cem_contact_weight=args.stable_cem_contact_weight,
        stable_cem_late_energy_weight=args.stable_cem_late_energy_weight,
        stable_cem_secondary_peak_weight=args.stable_cem_secondary_peak_weight,
        stable_cem_score_version=args.stable_cem_score_version,
        mujoco_height_lock_max_release_tilt_deg=args.mujoco_height_lock_max_release_tilt_deg,
        mujoco_height_lock_max_final_tilt_deg=args.mujoco_height_lock_max_final_tilt_deg,
        mujoco_height_lock_max_slip_mm=args.mujoco_height_lock_max_slip_mm,
        cem_refine_update_every=args.cem_refine_update_every,
        cem_refine_elite_frac=args.cem_refine_elite_frac,
        cem_refine_init_std=args.cem_refine_init_std,
        cem_refine_min_std=args.cem_refine_min_std,
        cem_refine_max_std=args.cem_refine_max_std,
        cem_refine_max_residual=args.cem_refine_max_residual,
        cem_refine_smoothing=args.cem_refine_smoothing,
        cem_refine_tilt_weight=args.cem_refine_tilt_weight,
        cem_refine_angvel_weight=args.cem_refine_angvel_weight,
        cem_refine_slip_weight=args.cem_refine_slip_weight,
        cem_refine_bad_penalty=args.cem_refine_bad_penalty,
        cem_refine_archive_size=args.cem_refine_archive_size,
        cem_refine_archive_sample_frac=args.cem_refine_archive_sample_frac,
        cem_refine_archive_tilt_margin_deg=args.cem_refine_archive_tilt_margin_deg,
        cem_refine_bad_window_tilt_deg=args.cem_refine_bad_window_tilt_deg,
        cem_refine_archive_pull=args.cem_refine_archive_pull,
        cem_refine_archive_sample_prob=args.cem_refine_archive_sample_prob,
        cem_refine_archive_local_std=args.cem_refine_archive_local_std,
        cem_refine_archive_local_std_min=args.cem_refine_archive_local_std_min,
        cem_refine_target_tilt_deg=args.cem_refine_target_tilt_deg,
        cem_refine_stall_window=args.cem_refine_stall_window,
        cem_refine_stall_improve_deg=args.cem_refine_stall_improve_deg,
        cem_refine_stall_std_boost=args.cem_refine_stall_std_boost,
        cem_refine_global_sample_prob=args.cem_refine_global_sample_prob,
        cem_refine_best_jump_improve_deg=args.cem_refine_best_jump_improve_deg,
        cem_refine_best_jump_std=args.cem_refine_best_jump_std,
        cem_refine_lock_tilt_deg=args.cem_refine_lock_tilt_deg,
        cem_refine_locked_max_std=args.cem_refine_locked_max_std,
        cem_refine_use_frozen_baseline=args.cem_refine_use_frozen_baseline,
        cem_refine_reset_on_best=args.cem_refine_reset_on_best,
        flat_refine_absolute_tool_tilt=args.flat_refine_absolute_tool_tilt,
        flat_refine_absolute_tool_tilt_max_deg=args.flat_refine_absolute_tool_tilt_max_deg,
        flat_cem_use_mujoco_release_tilt=args.flat_cem_use_mujoco_release_tilt,
        flat_cem_event_weight=args.flat_cem_event_weight,
        flat_cem_ring_weight=args.flat_cem_ring_weight,
        flat_cem_late_energy_weight=args.flat_cem_late_energy_weight,
        flat_cem_secondary_peak_weight=args.flat_cem_secondary_peak_weight,
        flat_cem_decay_weight=args.flat_cem_decay_weight,
        flat_cem_settle_weight=args.flat_cem_settle_weight,
        flat_cem_post_contact_weight=args.flat_cem_post_contact_weight,
        flat_cem_angvel_weight=args.flat_cem_angvel_weight,
        flat_cem_slip_weight=args.flat_cem_slip_weight,
        flat_cem_bounce_weight=args.flat_cem_bounce_weight,
        flat_cem_score_epsilon=args.flat_cem_score_epsilon,
        flat_cem_score_version=args.flat_cem_score_version,
        flat_cem_best_confirm_n=args.flat_cem_best_confirm_n,
        flat_cem_best_confirm_residual_dist=args.flat_cem_best_confirm_residual_dist,
        flat_cem_best_confirm_score_gap=args.flat_cem_best_confirm_score_gap,
        flat_cem_release_tilt_bad_deg=args.flat_cem_release_tilt_bad_deg,
        flat_cem_release_angvel_max=args.flat_cem_release_angvel_max,
        flat_cem_slip_max=args.flat_cem_slip_max,
        flat_cem_target_score=args.flat_cem_target_score,
        flat_cem_lock_score=args.flat_cem_lock_score,
        flat_cem_bad_window_score=args.flat_cem_bad_window_score,
        flat_cem_best_jump_improve_score=args.flat_cem_best_jump_improve_score,
        flat_refine_train_release_gate=args.flat_refine_train_release_gate,
        bc_loss_weight=args.bc_loss_weight,
        bc_dim_weights=args.bc_dim_weights,
        success_sample_fraction=args.success_sample_fraction,
        bc_sample_fraction=args.bc_sample_fraction,
        audio_dropout_fraction=args.audio_dropout_fraction,
        bc_zero_audio_loss_weight=args.bc_zero_audio_loss_weight,
        actor_distill_weight=args.actor_distill_weight,
        scripted_mix_start=args.scripted_mix_start,
        scripted_mix_final=args.scripted_mix_final,
        scripted_mix_decay_episodes=args.scripted_mix_decay_episodes,
        lr_alpha=args.lr_alpha,
        target_entropy_scale=args.target_entropy_scale,
        min_alpha=args.min_alpha,
        initial_alpha=args.initial_alpha,
        alpha_warmup_episodes=args.alpha_warmup_episodes,
        audio_best_window=args.audio_best_window,
        audio_best_min_labels=args.audio_best_min_labels,
        audio_best_min_g5_rate=args.audio_best_min_g5_rate,
        audio_best_min_delta=args.audio_best_min_delta,
        audio_best_min_low_drop_count=args.audio_best_min_low_drop_count,
        audio_best_max_drop_height_mm=args.audio_best_max_drop_height_mm,
        audio_best_max_impact_db=args.audio_best_max_impact_db,
        audio_best_single_good_lock_enable=args.audio_best_single_good_lock_enable,
        audio_best_single_good_max_drop_height_mm=args.audio_best_single_good_max_drop_height_mm,
        audio_best_single_good_max_impact_db=args.audio_best_single_good_max_impact_db,
        audio_collapse_warn_drop=args.audio_collapse_warn_drop,
        audio_collapse_warn_cooldown=args.audio_collapse_warn_cooldown,
        audio_collapse_recovery_max_count=args.audio_collapse_recovery_max_count,
        audio_refine_collapse_window=args.audio_refine_collapse_window,
        audio_refine_collapse_min_labels=args.audio_refine_collapse_min_labels,
        audio_refine_collapse_g5_rate=args.audio_refine_collapse_g5_rate,
        audio_refine_collapse_gentle_rate=args.audio_refine_collapse_gentle_rate,
        audio_refine_collapse_grace_labels=args.audio_refine_collapse_grace_labels,
        audio_refine_collapse_cooldown=args.audio_refine_collapse_cooldown,
        audio_collapse_g0_rate=args.audio_collapse_g0_rate,
        audio_collapse_g0_min_labels=args.audio_collapse_g0_min_labels,
        audio_best_refine_actor_lr_factor=args.audio_best_refine_actor_lr_factor,
        audio_best_refine_min_actor_lr=args.audio_best_refine_min_actor_lr,
        audio_best_save_buffer=args.audio_best_save_buffer,
        audio_collapse_restore_buffer=args.audio_collapse_restore_buffer,
        audio_stop_on_g5=args.audio_stop_on_g5,
        audio_stop_min_episode=args.audio_stop_min_episode,
        audio_stop_window=args.audio_stop_window,
        audio_stop_min_labels=args.audio_stop_min_labels,
        audio_stop_min_g5_count=args.audio_stop_min_g5_count,
        audio_stop_min_refine_labels=args.audio_stop_min_refine_labels,
        audio_stop_max_tilt_deg=args.audio_stop_max_tilt_deg,
        audio_stop_max_flat_audio_score=args.audio_stop_max_flat_audio_score,
        audio_stop_max_impact_db=args.audio_stop_max_impact_db,
        audio_stop_max_drop_height_mm=args.audio_stop_max_drop_height_mm,
        audio_stop_checkpoint_name=args.audio_stop_checkpoint_name,
    )
    set_seed(sac_cfg.seed)
    for path in [
        task_cfg.checkpoint_dir,
        task_cfg.video_dir,
        task_cfg.run_dir,
        task_cfg.log_dir,
        task_cfg.audio_tmp_dir,
        task_cfg.mmaudio_output_dir,
    ]:
        Path(path).mkdir(parents=True, exist_ok=True)

    run_name = time.strftime("sac_%Y%m%d_%H%M%S")
    log_path = Path(task_cfg.log_dir) / f"{run_name}.jsonl"
    writer = SummaryWriter(str(Path(task_cfg.run_dir) / run_name)) if SummaryWriter else None
    mmaudio_devices, mujoco_devices, audio_worker_count = _resolve_auto_devices(
        args.mmaudio_devices,
        args.mmaudio_device,
        args.mujoco_devices,
        args.mujoco_device,
        int(sac_cfg.audio_workers),
    )
    mujoco_mp_method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
    mujoco_step_mode = (
        f"multiprocess_{mujoco_mp_method}"
        if args.parallel_mujoco
        else "single_process_round_robin"
    )

    print(
        f"device={DEVICE} episodes={sac_cfg.total_episodes} warmup={sac_cfg.warmup_episodes} "
        f"mujoco_benches={sac_cfg.num_envs} mujoco_step_mode={mujoco_step_mode} "
        f"audio_reward={args.audio_reward}"
    )
    task_bits = [
        f"target_xy=({task_cfg.target_x:.3f}, {task_cfg.target_y:.3f})",
        f"obs={sac_cfg.input_modality}",
        "single_place=True",
        f"start_h={task_cfg.start_tcp_height_above_table:.3f}m",
        f"min_start_h={task_cfg.min_start_tcp_height_above_table:.3f}m",
        f"height_noise=±{task_cfg.start_tcp_height_noise:.3f}m",
        f"audio_batch={sac_cfg.audio_batch_size}",
        f"replay_cap={sac_cfg.replay_capacity}",
        f"her_k={sac_cfg.her_k}",
        f"terminal_window={sac_cfg.her_terminal_window}",
        f"success_replay_repeat={sac_cfg.success_replay_repeat}",
        f"flat_refine_replay=keep{sac_cfg.flat_refine_replay_retain_recent}"
        f"/rep{sac_cfg.flat_refine_success_replay_repeat}"
        f"/her{sac_cfg.flat_refine_her_k}"
        f"/pos{sac_cfg.flat_refine_success_sample_fraction:.2f}",
        f"cem_refine={sac_cfg.cem_refine_enable}"
        f"/n{sac_cfg.cem_refine_update_every}"
        f"/std{sac_cfg.cem_refine_init_std:.2f}",
        f"flat_abs_tool={sac_cfg.flat_refine_absolute_tool_tilt}"
        f"/max{sac_cfg.flat_refine_absolute_tool_tilt_max_deg:.1f}deg",
        f"best_audio_window={sac_cfg.audio_best_window}",
        f"height_best={sac_cfg.audio_best_min_low_drop_count}/{sac_cfg.audio_best_window}"
        f"@<{sac_cfg.audio_best_max_drop_height_mm:.1f}mm",
        f"audio_workers={audio_worker_count}",
    ]
    if bool(getattr(task_cfg, "reset_auto_descent", False)):
        task_bits.append("reset_auto_descent=True")
    if bool(getattr(sac_cfg, "height_curriculum", False)):
        task_bits.append(f"height_curriculum={sac_cfg.height_curriculum_heights}")
        task_bits.append(f"curriculum_stage_ep={sac_cfg.height_curriculum_stage_episodes}")
    print(" ".join(task_bits))
    audio_bits = [
        f"audio_obs={'dubbed' if task_cfg.use_dubbed_audio_observation else 'zero_rollout_matched'}",
        "audio_obs_causal_history=True",
        f"audio_credit_n={task_cfg.audio_credit_sample_n}",
        f"credit_success={task_cfg.audio_credit_success_reward:.2f}",
        f"credit_loud={task_cfg.audio_credit_loud_penalty:.2f}",
        f"credit_multi={task_cfg.audio_credit_multi_event_penalty:.2f}",
        f"credit_gate_weighted={task_cfg.audio_credit_release_gate_weighted}",
        f"success_sample_fraction={sac_cfg.success_sample_fraction:.2f}",
        f"audio_dropout={sac_cfg.audio_dropout_fraction:.2f}",
    ]
    if float(getattr(task_cfg, "no_release_credit_penalty", 0.0)) > 0.0:
        audio_bits.append(
            f"no_release_credit={task_cfg.no_release_credit_sample_n}x"
            f"{task_cfg.no_release_credit_penalty:.2f}"
        )
        audio_bits.append(f"no_release_replay={task_cfg.no_release_replay_sample_n}")
    if float(getattr(task_cfg, "pre_release_contact_credit_penalty", 0.0)) > 0.0:
        audio_bits.append(
            f"pre_contact_credit={task_cfg.pre_release_contact_credit_penalty:.2f}+"
            f"{task_cfg.pre_release_contact_descent_penalty:.2f}"
        )
    if float(getattr(task_cfg, "valid_release_credit_reward", 0.0)) > 0.0:
        audio_bits.append(
            f"valid_release_credit={task_cfg.valid_release_credit_sample_n}x"
            f"{task_cfg.valid_release_credit_reward:.2f}"
            f"@t>{task_cfg.valid_release_credit_min_time_s:.2f}s"
        )
    audio_bits.append("flat_refine_freeze=dz_only")
    if bool(getattr(task_cfg, "suppress_release_above_root_gap", True)):
        audio_bits.append(f"release_guard_gap={1000.0 * task_cfg.release_guard_root_gap_max:.0f}mm")
    if float(getattr(task_cfg, "audio_credit_loud_descent_reward", 0.0)) > 0.0:
        audio_bits.append(
            f"credit_loud_descent={task_cfg.audio_credit_loud_descent_reward:.2f}@"
            f"{task_cfg.audio_credit_descent_max_time_s:.2f}s"
        )
    if float(getattr(task_cfg, "audio_credit_early_loud_penalty", 0.0)) > 0.0:
        audio_bits.append(
            f"early_loud_release_penalty={task_cfg.audio_credit_early_loud_penalty:.2f}"
            f"@t<{task_cfg.audio_credit_early_release_time_s:.2f}s"
        )
    if float(getattr(task_cfg, "mujoco_flat_credit_penalty", 0.0)) > 0.0:
        audio_bits.append(
            f"mujoco_flat_credit={task_cfg.mujoco_flat_credit_sample_n}x"
            f"{task_cfg.mujoco_flat_credit_penalty:.2f}"
        )
        audio_bits.append(
            f"mujoco_flat_gate=start{task_cfg.gate_mujoco_flat_release_tilt_start_deg:.1f}"
            f"->target{task_cfg.gate_mujoco_flat_release_tilt_deg:.1f}"
            f"/bad{task_cfg.gate_mujoco_flat_release_tilt_bad_deg:.1f}"
        )
    if bool(getattr(sac_cfg, "flat_cem_use_mujoco_release_tilt", True)):
        audio_bits.append(
            f"flat_cem_tilt_target={sac_cfg.cem_refine_target_tilt_deg:.1f}"
            f"/bad{sac_cfg.flat_cem_release_tilt_bad_deg:.1f}"
        )
    if bool(getattr(task_cfg, "contact_guided_placement", False)):
        audio_bits.append("contact_guided=True")
    if bool(getattr(task_cfg, "mujoco_gentle_stable_reward", False)):
        audio_bits.append(
            "mujoco_reward="
            f"drop<={task_cfg.mujoco_gentle_drop_mm:.1f}mm/"
            f"rel_tilt<={task_cfg.mujoco_stable_release_tilt_deg:.1f}deg/"
            f"final_tilt<={task_cfg.mujoco_stable_final_tilt_deg:.1f}deg/"
            f"slip<={task_cfg.mujoco_stable_slip_mm:.1f}mm"
        )
    if float(getattr(sac_cfg, "bc_loss_weight", 0.0)) > 0.0:
        audio_bits.append(f"bc_loss_w={sac_cfg.bc_loss_weight:.3f}")
        audio_bits.append(f"bc_sample_fraction={sac_cfg.bc_sample_fraction:.2f}")
    if int(getattr(sac_cfg, "audio_anti_release_sample_n", 0)) > 0:
        audio_bits.append(f"anti_release_n={sac_cfg.audio_anti_release_sample_n}")
    print(" ".join(audio_bits))

    print(
        f"[config] failure_repeat loud={sac_cfg.audio_loud_failure_repeat} "
        f"multi_event={sac_cfg.audio_multi_event_failure_repeat} "
        f"credit_gate_floor={task_cfg.audio_credit_release_gate_floor:.2f} "
        f"collapse_g0={sac_cfg.audio_collapse_g0_rate:.2f}/"
        f"{sac_cfg.audio_collapse_g0_min_labels}"
    )
    release_bits = [
        f"release_gate=min_t={task_cfg.min_release_time_s:.3f}s",
        f"release_contact_force_max={task_cfg.release_contact_force_max:.1f}N",
        f"max_linvel={task_cfg.release_linvel_max:.3f}m/s",
        f"max_angvel={task_cfg.release_angvel_max:.3f}rad/s",
    ]
    if float(getattr(task_cfg, "gate_max_release_time_s", 0.0)) > 0.0:
        release_bits.append(f"max_t={task_cfg.gate_max_release_time_s:.3f}s")
    if bool(getattr(task_cfg, "enforce_contact_before_release", False)):
        release_bits.append("contact_first=True")
    print(" ".join(release_bits))
    if int(args.num_envs) > int(args.max_num_envs):
        print(f"num_envs requested {args.num_envs}; capped to {sac_cfg.num_envs}")
    if args.audio_reward and audio_worker_count > len(mmaudio_devices):
        print(
            f"audio_workers={audio_worker_count} but mmaudio_devices={','.join(mmaudio_devices)}; "
            "workers will share devices round-robin"
        )
    if args.audio_reward:
        print(
            f"mmaudio_model={task_cfg.mmaudio_model} checkpoint={task_cfg.mmaudio_checkpoint} "
            f"gentle<= {task_cfg.audio_gentle_db:.1f}dB hard>= {task_cfg.audio_hard_db:.1f}dB "
            f"gentle_gate_min={task_cfg.gate_gentle_loudness_min:.2f} "
            f"g5_refine={task_cfg.gate_g5_refine} "
            f"g5_auto_refine={task_cfg.gate_g5_auto_refine}/"
            f"{task_cfg.gate_g5_auto_refine_threshold:.2f}/"
            f"{task_cfg.gate_g5_auto_refine_window} "
            f"g5_loud_margin={task_cfg.gate_g5_loudness_margin_max:.1f} "
            f"g5_refine_base={task_cfg.gate_g5_refine_base:.1f} "
            f"g5_refine_margin={task_cfg.gate_g5_refine_loudness_margin_max:.1f} "
            f"stable=audio_dedup({task_cfg.gate_audio_event_dedup}) gentle=impact-only "
            f"dedup_gap={task_cfg.gate_event_dedup_max_gap_sec:.2f}s "
            f"dedup_drop={task_cfg.gate_event_dedup_secondary_drop_db:.1f}dB "
            f"extra_event_penalty={task_cfg.audio_extra_event_penalty:.1f} "
            f"persistent_worker={args.audio_persistent_worker} mmaudio_devices={','.join(mmaudio_devices)}"
        )
    print(f"mujoco_devices={','.join(mujoco_devices)} parallel_mujoco={args.parallel_mujoco}")

    mujoco_workers: list[dict] = []
    envs: list[AdaptivePlaceEnv] = []
    if args.parallel_mujoco:
        mujoco_workers = start_mujoco_workers(
            task_cfg,
            count=max(1, sac_cfg.num_envs),
            seed=sac_cfg.seed,
            devices=mujoco_devices,
            record_video=args.audio_reward,
            video_camera=args.audio_camera,
        )
    else:
        envs = [
            AdaptivePlaceEnv(
                task_cfg,
                record_video=args.audio_reward,
                video_camera=args.audio_camera,
                seed=sac_cfg.seed + i,
            )
            for i in range(max(1, sac_cfg.num_envs))
        ]
    agent = SACAgent(task_cfg, sac_cfg)
    print(
        f"cuda_visible_devices={os.environ.get('CUDA_VISIBLE_DEVICES', '<all>')} "
        f"cuda_count={torch.cuda.device_count()} data_parallel={agent.data_parallel} "
        f"parallel_devices={agent.parallel_devices}"
    )
    start_ep = 0
    if args.resume:
        reset_flat_on_resume = bool(getattr(args, "resume_reset_flat_refine", False))
        start_ep = agent.load(
            args.resume,
            load_buffer=args.resume_buffer,
            activate_flat_refine=not reset_flat_on_resume,
        )
        if reset_flat_on_resume:
            restored = agent.reset_flat_refine_state()
            print(
                "  [resume] cleared flat_refine/height_frozen state; "
                f"restored_frozen_height_policy={restored}; height-best gate will re-enter flat"
            )
        print(f"resumed from ep {start_ep}: {args.resume}")

    replay_lock = threading.Lock()
    pending_audio_jobs: list[dict] = []
    audio_threads: list[threading.Thread | None] = [None] * audio_worker_count
    audio_workers: list[MMAudioCollisionWorker | None] = [None] * audio_worker_count
    final_audio: dict[int, dict] = {}
    final_audio_lock = threading.Lock()
    counted_audio_eps: set[int] = set()
    next_audio_slot = 0
    curriculum_heights = _parse_float_list(getattr(sac_cfg, "height_curriculum_heights", ""))
    adaptive_curriculum = bool(
        getattr(sac_cfg, "height_curriculum", False)
        and getattr(sac_cfg, "height_curriculum_adaptive", False)
        and len(curriculum_heights) > 1
    )
    curriculum_stage_idx = min(
        len(curriculum_heights) - 1,
        max(0, start_ep // max(1, int(getattr(sac_cfg, "height_curriculum_stage_episodes", 1)))),
    ) if not adaptive_curriculum else 0
    curriculum_stage_start_ep = start_ep
    curriculum_audio_history: list[dict] = []
    curriculum_stage_by_ep: dict[int, int] = {}
    g5_refine_audio_history: list[dict] = []
    rollout_height_history: list[dict] = []
    g5_refine_enabled_ep: int | None = start_ep if bool(getattr(task_cfg, "gate_g5_refine", False)) else None
    best_audio_g5_rate = -1.0
    best_audio_g5_count = -1
    best_audio_low_drop_rate = -1.0
    best_audio_low_drop_count = -1
    best_mujoco_success_score = float("inf")
    best_stage2_ckpt_score = float("inf")
    refine_start_label_count: int | None = None
    height_best_seen = bool(agent.height_frozen or agent.flat_refine_frozen)
    last_collapse_warn_ep = -10**9
    flat_tighten_start_label_count: int | None = (
        len([item for item in g5_refine_audio_history if bool(item.get("ok", False))])
        if str(getattr(task_cfg, "gate_flat_source", "audio")).strip().lower() in {"audio", "mujoco"}
        else None
    )

    def active_sac_cfg_for_height(ep: int) -> SACConfig:
        nonlocal curriculum_stage_idx
        if not adaptive_curriculum:
            return sac_cfg
        stage = curriculum_stage_idx
        if stage > 0 and random.random() < float(getattr(sac_cfg, "height_curriculum_rehearsal_fraction", 0.0)):
            stage -= 1
        curriculum_stage_by_ep[int(ep)] = int(stage)
        height = _curriculum_height_for_stage(task_cfg, sac_cfg, stage)
        return replace(sac_cfg, height_curriculum_override_height=height)

    def maybe_advance_curriculum():
        nonlocal curriculum_stage_idx, curriculum_stage_start_ep
        if not adaptive_curriculum or curriculum_stage_idx >= len(curriculum_heights) - 1:
            return
        stage_items = [
            item
            for item in curriculum_audio_history
            if int(item.get("stage", -1)) == curriculum_stage_idx
            and int(item.get("ep", -1)) >= curriculum_stage_start_ep
            and bool(item.get("ok", False))
        ]
        window = max(1, int(getattr(sac_cfg, "height_curriculum_success_window", 400)))
        min_eps = max(1, int(getattr(sac_cfg, "height_curriculum_min_stage_episodes", 400)))
        if len(stage_items) < window:
            return
        if max(int(item["ep"]) for item in stage_items) + 1 - curriculum_stage_start_ep < min_eps:
            return
        recent = stage_items[-window:]
        success_rate = float(np.mean([float(item.get("success", False)) for item in recent]))
        threshold = float(getattr(sac_cfg, "height_curriculum_success_threshold", 0.60))
        if success_rate >= threshold:
            old_stage = curriculum_stage_idx
            curriculum_stage_idx += 1
            curriculum_stage_start_ep = max(int(item["ep"]) for item in recent) + 1
            print(
                f"  [curriculum] stage {old_stage}->{curriculum_stage_idx} "
                f"height={_curriculum_height_for_stage(task_cfg, sac_cfg, curriculum_stage_idx):.3f}m "
                f"recent_success={success_rate:.3f}"
        )

    def update_flat_tighten_progress():
        source = str(getattr(task_cfg, "gate_flat_source", "audio")).strip().lower()
        if source not in {"audio", "mujoco"}:
            return
        if source == "audio" and not bool(agent.flat_refine_frozen):
            set_flat_tighten_progress(0.0)
            return
        labels_total = max(0, len([item for item in g5_refine_audio_history if bool(item.get("ok", False))]))
        start_labels = int(flat_tighten_start_label_count or 0)
        labels = max(0, labels_total - start_labels)
        tighten_attr = (
            "gate_audio_flat_tighten_labels"
            if source == "audio"
            else "gate_mujoco_flat_tighten_labels"
        )
        tighten_labels = max(1, int(getattr(task_cfg, tighten_attr, 1)))
        progress = float(np.clip(labels / float(tighten_labels), 0.0, 1.0))
        set_flat_tighten_progress(progress)

    def reset_flat_tighten_progress():
        nonlocal flat_tighten_start_label_count
        flat_tighten_start_label_count = len(
            [item for item in g5_refine_audio_history if bool(item.get("ok", False))]
        )
        update_flat_tighten_progress()

    def switch_flat_source_for_refine(source: str) -> bool:
        nonlocal task_cfg, flat_tighten_start_label_count
        source = str(source).strip().lower()
        if source not in {"audio", "mujoco"}:
            return False
        previous = str(getattr(task_cfg, "gate_flat_source", "audio")).strip().lower()
        set_flat_source_override(source)
        task_cfg = replace(task_cfg, gate_flat_source=source)
        if source in {"audio", "mujoco"} and previous != source:
            flat_tighten_start_label_count = len(
                [item for item in g5_refine_audio_history if bool(item.get("ok", False))]
            )
            update_flat_tighten_progress()
        return previous != source

    if (
        agent.flat_refine_frozen
        and str(getattr(task_cfg, "gate_best_switch_flat_source", "none")).strip().lower() in {"audio", "mujoco"}
    ):
        source = str(getattr(task_cfg, "gate_best_switch_flat_source", "audio")).strip().lower()
        if switch_flat_source_for_refine(source):
            reset_flat_tighten_progress()

    def _strict_flat_item(item: dict) -> bool:
        if str(item.get("flat_source", "")).strip().lower() != "mujoco":
            return bool(item.get("flat", False))
        release_tilt = abs(_float_or_missing(item.get("release_tilt_deg")))
        slip = _float_or_missing(item.get("xy_slip"))
        return (
            release_tilt <= float(getattr(task_cfg, "gate_mujoco_flat_release_tilt_deg", 8.0))
            and slip <= float(getattr(task_cfg, "gate_mujoco_flat_slip_max", 0.06))
        )

    def _float_or_missing(value, missing: float = 1e9) -> float:
        if value is None:
            return float(missing)
        try:
            return float(value)
        except (TypeError, ValueError):
            return float(missing)

    def _strict_mujoco_item_ready(item: dict) -> bool:
        if str(item.get("flat_source", "")).strip().lower() != "mujoco":
            return False
        required = ("release_tilt_deg", "xy_slip")
        return all(item.get(key) is not None for key in required)

    def _strict_g5_item(item: dict) -> bool:
        return (
            int(item.get("gate_level") if item.get("gate_level") is not None else -1) >= SUCCESS_GATE_LEVEL
            and bool(item.get("gentle", False))
            and _strict_mujoco_item_ready(item)
            and _strict_flat_item(item)
        )

    def _audio_stop_item(item: dict) -> tuple[bool, float, float, str]:
        flat_audio_score = _float_or_missing(item.get("flat_audio_score"))
        impact_db = _float_or_missing(item.get("impact_db"))
        max_flat_score = float(getattr(sac_cfg, "audio_stop_max_flat_audio_score", 0.55))
        max_impact_db = float(getattr(sac_cfg, "audio_stop_max_impact_db", -16.5))
        ok = bool(np.isfinite(flat_audio_score)) and bool(np.isfinite(impact_db))
        gate_level = int(item.get("gate_level") if item.get("gate_level") is not None else -1)
        gate_ok = gate_level >= SUCCESS_GATE_LEVEL and bool(item.get("gentle", False))
        # Sound-only stop: quiet impact plus flat_audio_score; no release tilt
        # or drop-height gate.
        return (
            ok and gate_ok and flat_audio_score <= max_flat_score and impact_db <= max_impact_db,
            float(flat_audio_score),
            float(impact_db),
            "flat_audio_score",
        )

    def _audio_item_quiet(item: dict, threshold_db: float | None = None) -> bool:
        db = item.get("impact_db")
        if db is None:
            return False
        try:
            db_f = float(db)
        except (TypeError, ValueError):
            return False
        min_valid_db = float(getattr(task_cfg, "audio_min_valid_impact_db", -21.0))
        max_db = (
            float(threshold_db)
            if threshold_db is not None
            else float(getattr(sac_cfg, "audio_best_max_impact_db", -16.2))
        )
        return bool(min_valid_db <= db_f <= max_db)

    def _audio_item_low_drop(item: dict, threshold_mm: float | None = None) -> bool:
        min_valid_drop = float(getattr(sac_cfg, "gentle_cem_min_valid_drop_height_mm", 1e-6))
        max_drop = (
            float(threshold_mm)
            if threshold_mm is not None
            else float(getattr(sac_cfg, "audio_best_max_drop_height_mm", 10.0))
        )
        for key in ("drop_height_mm", "placement_height_mm", "release_drop_height_mm"):
            value = item.get(key)
            if value is None:
                continue
            try:
                value_f = float(value)
            except (TypeError, ValueError):
                continue
            return bool(min_valid_drop <= value_f < max_drop)
        return False

    def _audio_item_single_good_lock(item: dict) -> bool:
        if not bool(getattr(sac_cfg, "audio_best_single_good_lock_enable", True)):
            return False
        if not bool(item.get("label_ok", item.get("ok", False))):
            return False
        if not bool(item.get("gentle", False)):
            return False
        gate_level = int(item.get("gate_level") if item.get("gate_level") is not None else -1)
        if gate_level < 3:
            return False
        if str(item.get("gate_fail_reason", "")).strip() in {
            "timeout",
            "pre_release_contact",
            "release_in_contact",
        }:
            return False
        quiet_db = float(getattr(sac_cfg, "audio_best_single_good_max_impact_db", -16.2))
        low_drop_mm = float(getattr(sac_cfg, "audio_best_single_good_max_drop_height_mm", 10.0))
        return bool(_audio_item_quiet(item, quiet_db) and _audio_item_low_drop(item, low_drop_mm))

    def _drop_values_from_items(items: list[dict]) -> list[float]:
        values: list[float] = []
        for item in items:
            for key in ("drop_height_mm", "placement_height_mm", "release_drop_height_mm"):
                h = item.get(key)
                try:
                    if h is not None:
                        values.append(float(h))
                        break
                except (TypeError, ValueError):
                    pass
        return values

    def _impact_values_from_items(items: list[dict]) -> list[float]:
        values: list[float] = []
        for item in items:
            d = item.get("impact_db")
            try:
                if d is not None:
                    values.append(float(d))
            except (TypeError, ValueError):
                pass
        return values

    def _enter_audio_height_best(
        done_ep: int,
        *,
        entry_rule: str,
        trigger_item: dict | None,
        recent: list[dict],
        height_recent: list[dict],
        g5_rate: float,
        g5_count: int,
        flat_rate: float,
        gentle_rate: float,
        low_drop_count: int,
        required_low_drop_count: int,
        low_drop_threshold_mm: float,
        quiet_impact_db: float,
    ) -> dict:
        nonlocal height_best_seen, refine_start_label_count
        nonlocal best_audio_g5_rate, best_audio_g5_count
        nonlocal best_audio_low_drop_rate, best_audio_low_drop_count
        height_best_seen = True
        refine_lr_factor = float(getattr(sac_cfg, "audio_best_refine_actor_lr_factor", 1.0))
        refine_min_lr = float(getattr(sac_cfg, "audio_best_refine_min_actor_lr", 1e-6))
        actor_lr_before = float(agent.opt_actor.param_groups[0]["lr"])
        first_flat_refine_activation = not bool(agent.flat_refine_frozen)
        if first_flat_refine_activation and 0.0 < refine_lr_factor < 1.0:
            for pg in agent.opt_actor.param_groups:
                pg["lr"] = max(float(pg["lr"]) * refine_lr_factor, refine_min_lr)
        actor_lr_after = float(agent.opt_actor.param_groups[0]["lr"])
        switch_flat_source = str(getattr(task_cfg, "gate_best_switch_flat_source", "none")).strip().lower()
        flat_source_switched = False
        if switch_flat_source in {"audio", "mujoco"}:
            flat_source_switched = switch_flat_source_for_refine(switch_flat_source)
            reset_flat_tighten_progress()
        height_frozen_now = False
        if bool(getattr(task_cfg, "freeze_height_after_best", True)):
            agent.freeze_height_policy_from_current_actor()
            height_frozen_now = bool(agent.height_frozen)
        path = agent.save(
            done_ep + 1,
            name="sac_best.pt",
            save_buffer=bool(getattr(sac_cfg, "audio_best_save_buffer", True)),
        )
        height_window_len = max(1, len(height_recent))
        low_drop_rate = float(low_drop_count / height_window_len)
        best_audio_g5_rate = max(float(best_audio_g5_rate), float(g5_rate))
        best_audio_g5_count = max(int(best_audio_g5_count), int(g5_count))
        best_audio_low_drop_rate = max(float(best_audio_low_drop_rate), float(low_drop_rate))
        best_audio_low_drop_count = max(int(best_audio_low_drop_count), int(low_drop_count))
        if flat_source_switched:
            refine_start_label_count = len([item for item in g5_refine_audio_history if bool(item.get("ok", False))])

        recent_impact_values = _impact_values_from_items(recent)
        recent_drop_values = _drop_values_from_items(height_recent)
        row = {
            "event": "audio_height_best_checkpoint",
            "ep": int(done_ep) + 1,
            "best_entry_rule": str(entry_rule),
            "low_drop_source": "audio_result" if entry_rule == "single_good_lock" else "rollout",
            "trigger_audio_ep": None if trigger_item is None else int(trigger_item.get("ep", done_ep)) + 1,
            "trigger_impact_db": None if trigger_item is None else trigger_item.get("impact_db"),
            "trigger_drop_height_mm": None if trigger_item is None else trigger_item.get("drop_height_mm"),
            "trigger_release_tilt_deg": None if trigger_item is None else trigger_item.get("release_tilt_deg"),
            "recent_low_drop_rate": float(low_drop_rate),
            "recent_low_drop_count": int(low_drop_count),
            "required_low_drop_count": int(required_low_drop_count),
            "low_drop_height_threshold_mm": float(low_drop_threshold_mm),
            "recent_rollout_height_window": int(len(height_recent)),
            "recent_drop_height_median_mm": (
                float(np.median(recent_drop_values)) if recent_drop_values else None
            ),
            "recent_drop_height_min_mm": (
                float(np.min(recent_drop_values)) if recent_drop_values else None
            ),
            "recent_drop_height_max_mm": (
                float(np.max(recent_drop_values)) if recent_drop_values else None
            ),
            "recent_g5_rate": float(g5_rate),
            "recent_g5_count": int(g5_count),
            "required_g5_count": int(
                np.ceil(float(getattr(sac_cfg, "audio_best_min_g5_rate", 0.50)) * max(1, len(recent)))
            ),
            "recent_quiet_g5_count": int(
                sum(
                    1
                    for item in recent
                    if int(item.get("gate_level") if item.get("gate_level") is not None else -1)
                    >= SUCCESS_GATE_LEVEL
                    and _audio_item_quiet(item, quiet_impact_db)
                )
            ),
            "quiet_impact_threshold_db": float(quiet_impact_db),
            "recent_impact_median_db": (
                float(np.median(recent_impact_values)) if recent_impact_values else None
            ),
            "recent_impact_min_db": (
                float(np.min(recent_impact_values)) if recent_impact_values else None
            ),
            "recent_impact_max_db": (
                float(np.max(recent_impact_values)) if recent_impact_values else None
            ),
            "recent_flat_rate": float(flat_rate),
            "recent_gentle_rate": float(gentle_rate),
            "strict_mujoco_flat": bool(str(getattr(task_cfg, "gate_flat_source", "audio")).strip().lower() == "mujoco"),
            "window": int(max(1, len(recent))),
            "flat_source_switched": bool(flat_source_switched),
            "height_frozen": bool(height_frozen_now),
            "flat_refine_only": bool(agent.flat_refine_frozen),
            "flat_refine_train_dims": list(agent.flat_refine_train_dims),
            "flat_refine_frozen_dims": list(agent.flat_refine_frozen_dims),
            "flat_refine_release_gate_margin": float(agent.flat_refine_release_gate_margin),
            "cem_refine_active": bool(agent.cem_refiner.active),
            "cem_refine_mean": agent.cem_refiner.mean.astype(float).tolist(),
            "cem_refine_std": agent.cem_refiner.std.astype(float).tolist(),
            "cem_refine_updates": int(agent.cem_refiner.update_count),
            "cem_refine_archive_size": int(len(agent.cem_refiner.archive)),
            "cem_refine_best_flat_score": agent.cem_refiner.best_score_value(),
            "cem_refine_explore_boost": float(agent.cem_refiner.explore_boost),
            "cem_refine_use_frozen_baseline": bool(getattr(agent.sac_cfg, "cem_refine_use_frozen_baseline", True)),
            "replay_flat_refine_mode": bool(getattr(agent.replay, "flat_refine_mode", False)),
            "replay_size_after_refine": int(len(agent.replay)),
            "actor_lr_before": float(actor_lr_before),
            "actor_lr_after": float(actor_lr_after),
            "path": str(path),
        }
        print(
            "  [height-best] "
            f"rule={entry_rule} low_drop={low_drop_count}/{height_window_len}={low_drop_rate:.3f} "
            f"<{low_drop_threshold_mm:.1f}mm g5={g5_count}/{max(1, len(recent))}={g5_rate:.3f} "
            f"flat={flat_rate:.3f} gentle={gentle_rate:.3f} "
            f"actor_lr={actor_lr_before:.2e}->{actor_lr_after:.2e} -> {path}"
        )
        return row

    def maybe_enable_g5_refine(done_ep: int) -> dict | None:
        nonlocal task_cfg, g5_refine_enabled_ep
        if g5_refine_enabled_ep is not None or bool(getattr(task_cfg, "gate_g5_refine", False)):
            return None
        if not bool(getattr(task_cfg, "gate_g5_auto_refine", True)):
            return None
        window = max(1, int(getattr(task_cfg, "gate_g5_auto_refine_window", 100)))
        valid_items = [
            item
            for item in g5_refine_audio_history
            if bool(item.get("label_ok", item.get("ok", False)))
        ]
        if len(valid_items) < window:
            return None
        recent = valid_items[-window:]
        g5_rate = float(
            np.mean(
                [
                    float(
                        int(item.get("gate_level") if item.get("gate_level") is not None else -1)
                        >= SUCCESS_GATE_LEVEL
                    )
                    for item in recent
                ]
            )
        )
        threshold = float(getattr(task_cfg, "gate_g5_auto_refine_threshold", 0.80))
        if g5_rate < threshold:
            return None
        task_cfg = replace(task_cfg, gate_g5_refine=True)
        g5_refine_enabled_ep = int(done_ep)
        return {
            "event": "g5_refine_switch",
            "ep": int(done_ep) + 1,
            "recent_g5_rate": g5_rate,
            "window": window,
            "threshold": threshold,
            "gate_g5_refine_base": float(task_cfg.gate_g5_refine_base),
            "gate_g5_refine_loudness_margin_max": float(task_cfg.gate_g5_refine_loudness_margin_max),
        }

    # Phase tracking: auto-stabilize and collapse recovery
    stabilized = False
    collapse_recovery_count = 0
    stop_requested = False
    stop_row: dict | None = None

    def audio_policy_monitor(done_ep: int) -> list[dict]:
        nonlocal task_cfg, best_audio_g5_rate, best_audio_g5_count
        nonlocal best_audio_low_drop_rate, best_audio_low_drop_count, refine_start_label_count
        nonlocal last_collapse_warn_ep, stabilized, collapse_recovery_count, height_best_seen
        window = max(1, int(getattr(sac_cfg, "audio_best_window", 100)))
        min_labels = max(1, int(getattr(sac_cfg, "audio_best_min_labels", window)))
        valid_items = [
            item
            for item in g5_refine_audio_history
            if bool(item.get("label_ok", item.get("ok", False)))
        ]
        event_rows: list[dict] = []
        if bool(getattr(task_cfg, "paper_g2s_curriculum", False)):
            # Paper G2S transition: strictly audio-only. Advance from Stage 1
            # to Stage 2 once >= 18 of the latest 20 valid rollouts satisfy the
            # calibrated gentleness criterion. If large initial grasp tilt makes
            # vertical-only tail quietness physically unreachable, advance once
            # Stage 1 achieves >= 18/20 valid contact releases and its audio
            # reward plateaus across consecutive 20-episode windows.
            if not height_best_seen and len(valid_items) >= 20:
                paper_recent = valid_items[-20:]
                gentle_count = int(sum(bool(item.get("gentle", False)) for item in paper_recent))
                entry_rule = None
                if gentle_count >= 18:
                    entry_rule = "paper_gentle_18_of_20"
                elif len(valid_items) >= 40 and gentle_count == 0:
                    prev_recent = valid_items[-40:-20]
                    rel_valid_count = int(
                        sum(
                            bool(item.get("released", False))
                            and bool(item.get("audio_valid", item.get("ok", False)))
                            for item in paper_recent
                        )
                    )
                    cur_rews = [
                        float(item.get("terminal_reward", item.get("reward", -12.0)))
                        for item in paper_recent
                        if item.get("terminal_reward", item.get("reward")) is not None
                    ]
                    prev_rews = [
                        float(item.get("terminal_reward", item.get("reward", -12.0)))
                        for item in prev_recent
                        if item.get("terminal_reward", item.get("reward")) is not None
                    ]
                    if (
                        rel_valid_count >= 10
                        and cur_rews
                        and prev_rews
                        and max(cur_rews) <= max(prev_rews) + 1.0
                    ):
                        entry_rule = "paper_stage1_plateau"
                if entry_rule is not None:
                    g5_count = int(
                        sum(
                            int(item.get("gate_level") if item.get("gate_level") is not None else -1)
                            >= SUCCESS_GATE_LEVEL
                            for item in paper_recent
                        )
                    )
                    event_rows.append(
                        _enter_audio_height_best(
                            done_ep,
                            entry_rule=entry_rule,
                            trigger_item=paper_recent[-1],
                            recent=paper_recent,
                            height_recent=paper_recent,
                            g5_rate=float(g5_count / 20.0),
                            g5_count=g5_count,
                            flat_rate=float(np.mean([float(bool(item.get("flat", False))) for item in paper_recent])),
                            gentle_rate=float(gentle_count / 20.0),
                            low_drop_count=gentle_count,
                            required_low_drop_count=18,
                            low_drop_threshold_mm=float(getattr(sac_cfg, "audio_best_max_drop_height_mm", 10.0)),
                            quiet_impact_db=float(getattr(sac_cfg, "audio_best_max_impact_db", -16.2)),
                        )
                    )
            return event_rows
        if not height_best_seen and valid_items:
            trigger_item = valid_items[-1]
            if _audio_item_single_good_lock(trigger_item):
                single_recent = valid_items[-min(window, len(valid_items)):]
                single_g5_flags = [
                    int(item.get("gate_level") if item.get("gate_level") is not None else -1)
                    >= SUCCESS_GATE_LEVEL
                    for item in single_recent
                ]
                single_g5_count = int(sum(single_g5_flags))
                single_g5_rate = float(single_g5_count / max(1, len(single_recent)))
                single_flat_rate = float(np.mean([float(bool(item.get("flat", False))) for item in single_recent]))
                single_gentle_rate = float(np.mean([float(bool(item.get("gentle", False))) for item in single_recent]))
                single_low_drop_mm = float(
                    getattr(
                        sac_cfg,
                        "audio_best_single_good_max_drop_height_mm",
                        getattr(sac_cfg, "audio_best_max_drop_height_mm", 10.0),
                    )
                )
                single_quiet_db = float(
                    getattr(
                        sac_cfg,
                        "audio_best_single_good_max_impact_db",
                        getattr(sac_cfg, "audio_best_max_impact_db", -16.2),
                    )
                )
                event_rows.append(
                    _enter_audio_height_best(
                        done_ep,
                        entry_rule="single_good_lock",
                        trigger_item=trigger_item,
                        recent=single_recent,
                        height_recent=[trigger_item],
                        g5_rate=single_g5_rate,
                        g5_count=single_g5_count,
                        flat_rate=single_flat_rate,
                        gentle_rate=single_gentle_rate,
                        low_drop_count=1,
                        required_low_drop_count=1,
                        low_drop_threshold_mm=single_low_drop_mm,
                        quiet_impact_db=single_quiet_db,
                    )
                )
                return event_rows
        if len(valid_items) < min_labels:
            return event_rows
        recent = valid_items[-window:]
        strict_best = str(getattr(task_cfg, "gate_flat_source", "audio")).strip().lower() == "mujoco"
        g5_flags = [
            _strict_g5_item(item)
            if strict_best
            else int(item.get("gate_level") if item.get("gate_level") is not None else -1) >= SUCCESS_GATE_LEVEL
            for item in recent
        ]
        g5_count = int(sum(g5_flags))
        g5_rate = float(g5_count / max(1, len(recent)))
        flat_rate = float(
            np.mean([float(_strict_flat_item(item) if strict_best else bool(item.get("flat", False))) for item in recent])
        )
        gentle_rate = float(np.mean([float(bool(item.get("gentle", False))) for item in recent]))
        gate_levels = [
            int(item.get("gate_level") if item.get("gate_level") is not None else -1)
            for item in recent
        ]
        g0_count = int(sum(level == 0 for level in gate_levels))
        g0_rate = float(g0_count / max(1, len(recent)))
        min_g5 = float(getattr(sac_cfg, "audio_best_min_g5_rate", 0.50))
        min_delta = float(getattr(sac_cfg, "audio_best_min_delta", 0.01))
        min_g5_count = int(np.ceil(min_g5 * len(recent)))

        stabilize_enable = bool(getattr(task_cfg, "gate_stabilize_enable", True))
        stabilize_threshold = float(getattr(task_cfg, "gate_stabilize_g5_threshold", 0.50))
        if stabilize_enable and not stabilized and g5_rate >= stabilize_threshold:
            stabilized = True
            set_gate_stabilized(True)
            row = {
                "event": "phase_stabilize",
                "ep": int(done_ep) + 1,
                "recent_g5_rate": g5_rate,
                "window": int(window),
            }
            event_rows.append(row)
            print(
                f"  [stabilize] g5={g5_rate:.3f} >= {stabilize_threshold} -> "
                f"enabling strict two-event / loud-impact penalties"
            )

        gentle_cem_deactivate_rate = float(getattr(sac_cfg, "gentle_cem_deactivate_gentle_rate", 0.60))
        gentle_cem_low_drop_rate = float(getattr(sac_cfg, "gentle_cem_deactivate_low_drop_rate", 0.60))
        gentle_cem_quiet_db = float(getattr(sac_cfg, "audio_best_max_impact_db", -15.7))
        min_valid_impact_db = float(getattr(task_cfg, "audio_min_valid_impact_db", -21.0))
        gentle_cem_deactivate_window = max(1, int(getattr(sac_cfg, "gentle_cem_deactivate_window", 20)))
        if height_best_seen and agent.gentle_cem.active and len(valid_items) >= gentle_cem_deactivate_window:
            gentle_recent = valid_items[-gentle_cem_deactivate_window:]
            gentle_recent_rate = float(
                sum(1 for item in gentle_recent if bool(item.get("gentle", False)))
                / len(gentle_recent)
            )
            quiet_impact_recent_flags = []
            for item in gentle_recent:
                db = item.get("impact_db")
                try:
                    quiet_impact_recent_flags.append(
                        db is not None
                        and min_valid_impact_db <= float(db) <= gentle_cem_quiet_db
                    )
                except (TypeError, ValueError):
                    quiet_impact_recent_flags.append(False)
            quiet_impact_recent_rate = float(sum(quiet_impact_recent_flags) / len(quiet_impact_recent_flags))
            if gentle_recent_rate >= gentle_cem_deactivate_rate and quiet_impact_recent_rate >= gentle_cem_low_drop_rate:
                agent.gentle_cem.deactivate()
                row = {
                    "event": "gentle_cem_deactivated",
                    "ep": int(done_ep) + 1,
                    "recent_gentle_rate": gentle_recent_rate,
                    "recent_quiet_impact_rate": quiet_impact_recent_rate,
                    "quiet_impact_db_threshold": gentle_cem_quiet_db,
                    "threshold": gentle_cem_deactivate_rate,
                    "quiet_impact_rate_threshold": gentle_cem_low_drop_rate,
                    "window": gentle_cem_deactivate_window,
                    "best_impact_db": agent.gentle_cem.best_impact_db_value(),
                    "best_residual": (
                        agent.gentle_cem.best_residual.tolist()
                        if agent.gentle_cem.best_residual is not None
                        else None
                    ),
                    "cem_mean": agent.gentle_cem.mean.tolist(),
                }
                event_rows.append(row)
                print(
                    f"  [gentle-cem] deactivated: gentle_rate={gentle_recent_rate:.3f} >= "
                    f"{gentle_cem_deactivate_rate:.2f}, quiet_impact={quiet_impact_recent_rate:.3f} >= "
                    f"{gentle_cem_low_drop_rate:.2f} in last {gentle_cem_deactivate_window} labels"
                )

        # Height-best checkpoint: once the policy reliably reaches a low
        # placement height, freeze delta-z and enter flat refinement. G5 is only
        # logged here; flat success should be learned after this switch.
        quiet_impact_db = float(getattr(sac_cfg, "audio_best_max_impact_db", -15.7))
        min_valid_impact_db = float(getattr(task_cfg, "audio_min_valid_impact_db", -21.0))
        low_drop_threshold_mm = float(getattr(sac_cfg, "audio_best_max_drop_height_mm", 9.0))
        required_low_drop_count = max(
            1,
            int(
                getattr(
                    sac_cfg,
                    "audio_best_min_low_drop_count",
                    int(np.ceil(float(getattr(sac_cfg, "audio_best_min_g5_rate", 0.80)) * len(recent))),
                )
            ),
        )

        def _quiet_impact(item: dict) -> bool:
            db = item.get("impact_db")
            if db is None:
                return False
            try:
                return min_valid_impact_db <= float(db) <= quiet_impact_db
            except (TypeError, ValueError):
                return False

        def _low_drop(item: dict) -> bool:
            min_valid_drop = float(getattr(sac_cfg, "gentle_cem_min_valid_drop_height_mm", 1e-6))
            for key in ("drop_height_mm", "placement_height_mm", "release_drop_height_mm"):
                value = item.get(key)
                if value is None:
                    continue
                try:
                    value_f = float(value)
                    return min_valid_drop <= value_f < low_drop_threshold_mm
                except (TypeError, ValueError):
                    return False
            return False

        quiet_gentle_count = int(sum(1 for flag, item in zip(g5_flags, recent) if flag and _quiet_impact(item)))
        height_items = [
            item
            for item in rollout_height_history
            if int(item.get("ep", 0) or 0) <= int(done_ep) + 1
        ]
        height_recent = height_items[-window:]
        if len(height_recent) < required_low_drop_count:
            return event_rows
        required_low_drop_count = min(required_low_drop_count, len(height_recent))
        low_drop_flags = [_low_drop(item) for item in height_recent]
        low_drop_count = int(sum(low_drop_flags))
        low_drop_rate = float(low_drop_count / max(1, len(height_recent)))
        recent_impact_values = []
        recent_drop_values = []
        for item in recent:
            d = item.get("impact_db")
            try:
                if d is not None:
                    recent_impact_values.append(float(d))
            except (TypeError, ValueError):
                pass
        for item in height_recent:
            for key in ("drop_height_mm", "placement_height_mm", "release_drop_height_mm"):
                h = item.get(key)
                try:
                    if h is not None:
                        recent_drop_values.append(float(h))
                        break
                except (TypeError, ValueError):
                    pass

        best_improved = (
            low_drop_count > best_audio_low_drop_count
            or (
                low_drop_count == best_audio_low_drop_count
                and min_delta > 0.0
                and low_drop_rate >= best_audio_low_drop_rate + min_delta
            )
        )
        if not height_best_seen and low_drop_count >= required_low_drop_count and best_improved:
            row = _enter_audio_height_best(
                done_ep,
                entry_rule="low_drop_height",
                trigger_item=None,
                recent=recent,
                height_recent=height_recent,
                g5_rate=g5_rate,
                g5_count=g5_count,
                flat_rate=flat_rate,
                gentle_rate=gentle_rate,
                low_drop_count=low_drop_count,
                required_low_drop_count=required_low_drop_count,
                low_drop_threshold_mm=low_drop_threshold_mm,
                quiet_impact_db=quiet_impact_db,
            )
            event_rows.append(row)

        collapse_drop = float(getattr(sac_cfg, "audio_collapse_warn_drop", 0.20))
        cooldown = max(1, int(getattr(sac_cfg, "audio_collapse_warn_cooldown", 100)))
        max_recoveries = max(0, int(getattr(sac_cfg, "audio_collapse_recovery_max_count", 1)))
        collapse_enable = bool(getattr(task_cfg, "gate_collapse_recovery", True))
        g0_threshold = float(getattr(sac_cfg, "audio_collapse_g0_rate", 0.50))
        g0_min_labels = max(1, int(getattr(sac_cfg, "audio_collapse_g0_min_labels", 20)))
        g5_collapse = bool(best_audio_g5_rate >= min_g5 and best_audio_g5_rate - g5_rate >= collapse_drop)
        g0_collapse = bool(
            agent.flat_refine_frozen
            and len(recent) >= g0_min_labels
            and g0_rate >= g0_threshold
        )
        refine_window = max(1, int(getattr(sac_cfg, "audio_refine_collapse_window", window)))
        refine_min_labels = max(1, int(getattr(sac_cfg, "audio_refine_collapse_min_labels", refine_window)))
        refine_grace = max(0, int(getattr(sac_cfg, "audio_refine_collapse_grace_labels", 0)))
        refine_labels = (
            max(0, len(valid_items) - int(refine_start_label_count or 0))
            if refine_start_label_count is not None
            else 0
        )
        refine_recent = valid_items[-refine_window:] if len(valid_items) >= refine_min_labels else []
        refine_strict = str(getattr(task_cfg, "gate_flat_source", "audio")).strip().lower() == "mujoco"
        refine_g5_rate = (
            float(
                np.mean(
                    [
                        float(
                            _strict_g5_item(item)
                            if refine_strict
                            else int(item.get("gate_level") if item.get("gate_level") is not None else -1) >= SUCCESS_GATE_LEVEL
                        )
                        for item in refine_recent
                    ]
                )
            )
            if refine_recent
            else 1.0
        )
        refine_gentle_rate = (
            float(np.mean([float(bool(item.get("gentle", False))) for item in refine_recent]))
            if refine_recent
            else 1.0
        )
        refine_collapse = bool(
            agent.flat_refine_frozen
            and refine_start_label_count is not None
            and refine_labels >= max(refine_grace, refine_min_labels)
            and len(refine_recent) >= refine_min_labels
            and (
                refine_g5_rate < float(getattr(sac_cfg, "audio_refine_collapse_g5_rate", 0.20))
                or refine_gentle_rate < float(getattr(sac_cfg, "audio_refine_collapse_gentle_rate", 0.70))
            )
        )
        effective_cooldown = (
            max(1, int(getattr(sac_cfg, "audio_refine_collapse_cooldown", cooldown)))
            if refine_collapse
            else cooldown
        )
        if (
            collapse_enable
            and (g5_collapse or g0_collapse or refine_collapse)
            and int(done_ep) - last_collapse_warn_ep >= effective_cooldown
            and collapse_recovery_count < max_recoveries
        ):
            last_collapse_warn_ep = int(done_ep)
            best_path = Path(task_cfg.checkpoint_dir) / "sac_best.pt"
            if best_path.exists():
                restore_buffer = bool(getattr(sac_cfg, "audio_collapse_restore_buffer", True))
                keep_cem_state = bool(agent.cem_refiner.active and agent.cem_refiner.update_count > 0)
                cem_state_before_recovery = agent.cem_refiner.state_dict() if keep_cem_state else None
                ep_loaded = agent.load(str(best_path), load_buffer=restore_buffer)
                if cem_state_before_recovery is not None:
                    agent.cem_refiner.load_state_dict(cem_state_before_recovery)
                    agent.cem_refiner.activate(reset=False)
                lr_factor = float(getattr(task_cfg, "gate_collapse_recovery_lr_factor", 0.5))
                recovery_min_lr = float(getattr(task_cfg, "gate_collapse_recovery_min_actor_lr", 1e-6))
                for pg in agent.opt_actor.param_groups:
                    pg["lr"] = max(float(pg["lr"]) * lr_factor, recovery_min_lr)
                collapse_recovery_count += 1
                switch_flat_source = str(getattr(task_cfg, "gate_best_switch_flat_source", "none")).strip().lower()
                if switch_flat_source in {"audio", "mujoco"}:
                    switch_flat_source_for_refine(switch_flat_source)
                if switch_flat_source in {"audio", "mujoco"}:
                    reset_flat_tighten_progress()
                if bool(getattr(task_cfg, "freeze_height_after_best", True)):
                    agent.freeze_height_policy_from_current_actor()
                refine_start_label_count = len(valid_items)
                row = {
                    "event": "audio_policy_collapse_recovery",
                    "ep": int(done_ep) + 1,
                    "collapse_reason": (
                        "refine_quality"
                        if refine_collapse
                        else ("g0_rate" if g0_collapse else "g5_drop")
                    ),
                    "recent_g5_rate": g5_rate,
                    "best_g5_rate": best_audio_g5_rate,
                    "drop": float(best_audio_g5_rate - g5_rate),
                    "recent_g0_rate": g0_rate,
                    "recent_g0_count": int(g0_count),
                    "refine_g5_rate": float(refine_g5_rate),
                    "refine_gentle_rate": float(refine_gentle_rate),
                    "refine_labels": int(refine_labels),
                    "refine_window": int(refine_window),
                    "refine_start_label_count": int(refine_start_label_count or 0),
                    "g0_threshold": float(g0_threshold),
                    "reloaded_from": str(best_path),
                    "loaded_ep": int(ep_loaded),
                    "restore_buffer": bool(restore_buffer),
                    "kept_cem_state": bool(cem_state_before_recovery is not None),
                    "recovery_count": int(collapse_recovery_count),
                    "max_recoveries": int(max_recoveries),
                    "height_frozen": bool(agent.height_frozen),
                    "flat_refine_only": bool(agent.flat_refine_frozen),
                    "flat_refine_train_dims": list(agent.flat_refine_train_dims),
                    "flat_refine_frozen_dims": list(agent.flat_refine_frozen_dims),
                    "flat_refine_release_gate_margin": float(agent.flat_refine_release_gate_margin),
                    "flat_refine_absolute_tool_tilt": bool(
                        getattr(agent.sac_cfg, "flat_refine_absolute_tool_tilt", True)
                    ),
                    "flat_refine_absolute_tool_tilt_max_deg": float(
                        getattr(agent.sac_cfg, "flat_refine_absolute_tool_tilt_max_deg", 0.0)
                    ),
                    "cem_refine_active": bool(agent.cem_refiner.active),
                    "cem_refine_mean": agent.cem_refiner.mean.astype(float).tolist(),
                    "cem_refine_std": agent.cem_refiner.std.astype(float).tolist(),
                    "cem_refine_updates": int(agent.cem_refiner.update_count),
                    "cem_refine_archive_size": int(len(agent.cem_refiner.archive)),
                    "cem_refine_best_flat_score": agent.cem_refiner.best_score_value(),
                    "cem_refine_explore_boost": float(agent.cem_refiner.explore_boost),
                    "cem_refine_use_frozen_baseline": bool(getattr(agent.sac_cfg, "cem_refine_use_frozen_baseline", True)),
                    "replay_flat_refine_mode": bool(getattr(agent.replay, "flat_refine_mode", False)),
                    "replay_size_after_refine": int(len(agent.replay)),
                    "new_actor_lr": float(agent.opt_actor.param_groups[0]["lr"]),
                }
                event_rows.append(row)
                print(
                    "  [collapse-recovery] "
                    f"reason={'refine_quality' if refine_collapse else ('g0_rate' if g0_collapse else 'g5_drop')} "
                    f"recent_g5={g5_rate:.3f} best={best_audio_g5_rate:.3f} "
                    f"refine_g5={refine_g5_rate:.3f} refine_gentle={refine_gentle_rate:.3f} "
                    f"recent_g0={g0_rate:.3f} "
                    f"drop={best_audio_g5_rate - g5_rate:.3f} -> "
                    f"reloaded {best_path} (ep {ep_loaded}), "
                    f"restore_buffer={restore_buffer}, "
                    f"keep_cem={cem_state_before_recovery is not None}, "
                    f"recoveries={collapse_recovery_count}/{max_recoveries}, "
                    f"actor_lr={agent.opt_actor.param_groups[0]['lr']:.2e}"
                )
            else:
                row = {
                    "event": "audio_policy_collapse_warning",
                    "ep": int(done_ep) + 1,
                    "collapse_reason": (
                        "refine_quality"
                        if refine_collapse
                        else ("g0_rate" if g0_collapse else "g5_drop")
                    ),
                    "recent_g5_rate": g5_rate,
                    "best_g5_rate": best_audio_g5_rate,
                    "drop": float(best_audio_g5_rate - g5_rate),
                    "recent_g0_rate": g0_rate,
                    "recent_g0_count": int(g0_count),
                    "refine_g5_rate": float(refine_g5_rate),
                    "refine_gentle_rate": float(refine_gentle_rate),
                    "refine_labels": int(refine_labels),
                    "refine_window": int(refine_window),
                    "recent_flat_rate": flat_rate,
                    "recent_gentle_rate": gentle_rate,
                    "window": int(window),
                }
                event_rows.append(row)
                print(
                    "  [audio-collapse] "
                    f"reason={'refine_quality' if refine_collapse else ('g0_rate' if g0_collapse else 'g5_drop')} "
                    f"recent_g5={g5_rate:.3f} best={best_audio_g5_rate:.3f} "
                    f"refine_g5={refine_g5_rate:.3f} refine_gentle={refine_gentle_rate:.3f} "
                    f"recent_g0={g0_rate:.3f} "
                    f"drop={best_audio_g5_rate - g5_rate:.3f}"
                )
        return event_rows

    def maybe_request_audio_stop(done_ep: int) -> dict | None:
        nonlocal stop_requested, stop_row, best_audio_g5_rate, best_audio_g5_count
        if stop_requested or not bool(getattr(sac_cfg, "audio_stop_on_g5", True)):
            return None
        episode_num = int(done_ep) + 1
        min_episode = int(getattr(sac_cfg, "audio_stop_min_episode", 600))
        if episode_num <= min_episode:
            return None
        valid_items = [
            item
            for item in g5_refine_audio_history
            if bool(item.get("label_ok", item.get("ok", False)))
        ]
        min_refine_labels = max(0, int(getattr(sac_cfg, "audio_stop_min_refine_labels", 0)))
        refine_labels = (
            max(0, len(valid_items) - int(refine_start_label_count or 0))
            if refine_start_label_count is not None
            else 0
        )
        if min_refine_labels > 0 and (
            not bool(agent.flat_refine_frozen)
            or refine_start_label_count is None
            or refine_labels < min_refine_labels
        ):
            return None
        window = max(1, int(getattr(sac_cfg, "audio_stop_window", 10)))
        min_labels = max(1, int(getattr(sac_cfg, "audio_stop_min_labels", window)))
        if len(valid_items) < min_labels:
            return None
        recent = valid_items[-window:]
        if len(recent) < min_labels:
            return None
        stop_count = int(
            sum(
                1
                for item in recent
                if int(item.get("gate_level") if item.get("gate_level") is not None else -1) >= SUCCESS_GATE_LEVEL
            )
        )
        required = max(1, int(getattr(sac_cfg, "audio_stop_min_g5_count", 9)))
        if stop_count < required:
            return None
        stop_rate = float(stop_count / max(1, len(recent)))
        flat_scores = [
            float(item["flat_audio_score"])
            for item in recent
            if isinstance(item.get("flat_audio_score"), (int, float)) and np.isfinite(float(item["flat_audio_score"]))
        ]
        impacts = [
            float(item["impact_db"])
            for item in recent
            if isinstance(item.get("impact_db"), (int, float)) and np.isfinite(float(item["impact_db"]))
        ]
        best_path = Path(task_cfg.checkpoint_dir) / "sac_best.pt"
        best_updated = False
        if stop_count >= int(best_audio_g5_count):
            best_audio_g5_count = max(int(best_audio_g5_count), int(stop_count))
            best_audio_g5_rate = max(float(best_audio_g5_rate), float(stop_rate))
            best_path = agent.save(
                done_ep + 1,
                name="sac_best.pt",
                save_buffer=bool(getattr(sac_cfg, "audio_best_save_buffer", True)),
            )
            best_updated = True
        stop_ckpt_name = str(getattr(sac_cfg, "audio_stop_checkpoint_name", "sac_early_stop.pt"))
        stop_path = agent.save(
            done_ep + 1,
            name=stop_ckpt_name,
            save_buffer=bool(getattr(sac_cfg, "audio_best_save_buffer", True)),
        )
        stop_requested = True
        stop_row = {
            "event": "audio_early_stop",
            "ep": int(done_ep) + 1,
            "recent_g5_rate": float(stop_rate),
            "recent_g5_count": int(stop_count),
            "recent_audio_stop_rate": float(stop_rate),
            "recent_audio_stop_count": int(stop_count),
            "required_g5_count": int(required),
            "required_audio_stop_count": int(required),
            "window": int(window),
            "min_labels": int(min_labels),
            "min_episode": int(min_episode),
            "refine_labels": int(refine_labels),
            "required_refine_labels": int(min_refine_labels),
            "recent_flat_audio_score_median": float(np.median(flat_scores)) if flat_scores else None,
            "recent_impact_db_median": float(np.median(impacts)) if impacts else None,
            "strict_mujoco_flat": False,
            "best_updated": bool(best_updated),
            "best_path": str(best_path),
            "path": str(stop_path),
        }
        print(
            "  [audio-stop] "
            f"ep={episode_num}>{min_episode}, g5={stop_count}/{len(recent)}={stop_rate:.3f} >= {required}/{window}; "
            f"saved {best_path} and {stop_path}"
        )
        return stop_row

    def join_finished_audio():
        for slot, thread in enumerate(audio_threads):
            if thread is not None and not thread.is_alive():
                thread.join()
                audio_threads[slot] = None
                print(f"  [ReCAudio:{slot}] background batch finished")

    def first_free_audio_slot() -> int | None:
        for offset in range(len(audio_threads)):
            slot = (next_audio_slot + offset) % len(audio_threads)
            thread = audio_threads[slot]
            if thread is None:
                return slot
        return None

    def wait_for_audio_slot() -> int:
        nonlocal next_audio_slot
        while True:
            join_finished_audio()
            slot = first_free_audio_slot()
            if slot is not None:
                return slot
            print("  [ReCAudio] all workers busy; waiting for a free audio bench")
            wait_slot = next_audio_slot % len(audio_threads)
            audio_threads[wait_slot].join()
            audio_threads[wait_slot] = None
            print(f"  [ReCAudio:{wait_slot}] background batch finished")
            return wait_slot

    def submit_audio_jobs(force: bool = False):
        nonlocal next_audio_slot
        if not args.audio_reward or not pending_audio_jobs:
            return
        if len(pending_audio_jobs) < sac_cfg.audio_batch_size and not force:
            return
        join_finished_audio()
        while pending_audio_jobs and (force or len(pending_audio_jobs) >= sac_cfg.audio_batch_size):
            slot = first_free_audio_slot()
            if slot is None:
                max_queue = sac_cfg.audio_batch_size * max(2, audio_worker_count + 1)
                if not force and len(pending_audio_jobs) < max_queue:
                    return
                slot = wait_for_audio_slot()
            take_n = min(len(pending_audio_jobs), sac_cfg.audio_batch_size)
            if take_n <= 0 or (take_n < sac_cfg.audio_batch_size and not force):
                return
            jobs = pending_audio_jobs[:take_n]
            del pending_audio_jobs[:take_n]
            device = mmaudio_devices[slot % len(mmaudio_devices)]
            worker = None
            close_worker = True
            if args.audio_persistent_worker:
                try:
                    if (
                        audio_workers[slot] is not None
                        and audio_workers[slot].proc.poll() is not None
                    ):
                        audio_workers[slot].close()
                        audio_workers[slot] = None
                    if audio_workers[slot] is None:
                        print(f"  [ReCAudio:{slot}] starting persistent worker on device {device}")
                        audio_workers[slot] = MMAudioCollisionWorker(
                            task_cfg,
                            seed=sac_cfg.seed + slot,
                            cuda_device=device,
                        )
                    worker = audio_workers[slot]
                    close_worker = False
                except Exception as exc:
                    print(f"  [ReCAudio:{slot}] persistent worker startup failed, skipping replay insert: {exc}")
                    _fallback_add_audio_jobs(
                        jobs,
                        agent,
                        replay_lock,
                        final_audio,
                        final_audio_lock,
                        reason=f"worker_start_failed: {exc}",
                    )
                    audio_workers[slot] = None
                    continue
            audio_threads[slot] = threading.Thread(
                target=_process_audio_batch,
                args=(jobs, task_cfg, agent, replay_lock, final_audio, final_audio_lock),
                kwargs={
                    "keep_artifacts": args.keep_audio_artifacts,
                    "mmaudio_device": device,
                    "seed": sac_cfg.seed + slot,
                    "worker": worker,
                    "close_worker": close_worker,
                },
                daemon=True,
            )
            audio_threads[slot].start()
            next_audio_slot = (slot + 1) % len(audio_threads)
            print(
                f"  [ReCAudio:{slot}] submitted {len(jobs)} episodes on device {device}; "
                "MuJoCo continues"
            )
            if not force:
                break

    with open(log_path, "a", encoding="utf-8") as log_f:
        def consume_audio_results():
            nonlocal best_stage2_ckpt_score
            with final_audio_lock:
                items = []
                for done_ep, payload in sorted(final_audio.items()):
                    if done_ep in counted_audio_eps:
                        continue
                    counted_audio_eps.add(done_ep)
                    cem_traj = payload.pop("_cem_trajectory", None)
                    items.append((done_ep, dict(payload), cem_traj))

            for done_ep, payload, cem_traj in items:
                ok = bool(payload.get("ok", False))
                label_ok = bool(payload.get("label_ok", ok or payload.get("gate_level") is not None))
                audio_success = bool(payload.get("success", False)) if label_ok else False
                agent.successes.append(float(audio_success))
                terminal_reward = payload.get("terminal_reward")
                if terminal_reward is not None:
                    agent.ep_rewards.append(float(terminal_reward))

                audio_row = {
                    "event": "audio_result",
                    "ep": done_ep + 1,
                    "input_modality": sac_cfg.input_modality,
                    "curriculum_stage": curriculum_stage_by_ep.get(done_ep),
                    "curriculum_height": (
                        _curriculum_height_for_stage(task_cfg, sac_cfg, curriculum_stage_by_ep[done_ep])
                        if done_ep in curriculum_stage_by_ep
                        else None
                    ),
                    "ok": ok,
                    "label_ok": label_ok,
                    "label_source": payload.get("label_source", "mmaudio" if ok else None),
                    "success": audio_success,
                    "released": bool(payload.get("released", False)),
                    "gate_level": payload.get("gate_level"),
                    "gate_name": payload.get("gate_name"),
                    "gate_fail_reason": payload.get("gate_fail_reason"),
                    "audio_flat": bool(payload.get("flat", payload.get("stable", False))),
                    "audio_stable": bool(payload.get("stable", payload.get("flat", False))),
                    "audio_gentle": bool(payload.get("gentle", False)),
                    "audio_event_count": int(
                        payload.get("audio_event_count", payload.get("event_count", 0)) or 0
                    ),
                    "effective_audio_event_count": int(
                        payload.get(
                            "effective_audio_event_count",
                            payload.get("audio_event_count", payload.get("event_count", 0)),
                        )
                        or 0
                    ),
                    "event_deduped": bool(payload.get("event_deduped", False)),
                    "soft_extra_events": int(payload.get("soft_extra_events", 0) or 0),
                    "post_release_contact_events": int(payload.get("post_release_contact_events", 0) or 0),
                    "impact_db": payload.get("impact_db"),
                    "tail_db": payload.get("tail_db"),
                    "flat_audio_score": payload.get("flat_audio_score"),
                    "late_energy_ratio": payload.get("late_energy_ratio"),
                    "late_energy_ratio_db": payload.get("late_energy_ratio_db"),
                    "secondary_peak_prominence_db": payload.get("secondary_peak_prominence_db"),
                    "secondary_peak_score": payload.get("secondary_peak_score"),
                    "tail_linger_score": payload.get("tail_linger_score"),
                    "tail_decay_db": payload.get("tail_decay_db"),
                    "tail_decay_score": payload.get("tail_decay_score"),
                    "settle_time_sec": payload.get("settle_time_sec"),
                    "settle_time_score": payload.get("settle_time_score"),
                    "release_t": payload.get("release_t"),
                    "release_tilt_deg": payload.get("release_tilt_deg"),
                    "final_tilt_deg": payload.get("final_tilt_deg"),
                    "early_release": bool(payload.get("early_release", False)),
                    "late_release": bool(payload.get("late_release", False)),
                    "release_too_fast": bool(payload.get("release_too_fast", False)),
                    "gentle_touchdown_release": bool(payload.get("gentle_touchdown_release", False)),
                    "release_guard_suppressed_count": int(payload.get("release_guard_suppressed_count", 0) or 0),
                    "drop_height_mm": payload.get("drop_height_mm"),
                    "placement_height_mm": payload.get("drop_height_mm"),
                    "drop_height_source": payload.get("drop_height_source"),
                    "audio_reward": payload.get("reward"),
                    "terminal_reward": terminal_reward,
                    "replay_inserted": payload.get("replay_inserted"),
                    "success_replay_repeat": payload.get("success_replay_repeat"),
                    "skipped_replay": bool(payload.get("skipped_replay", False)),
                    "error": payload.get("error"),
                }
                if bool(getattr(task_cfg, "log_mujoco_diagnostics", False)):
                    audio_row.update(
                        {
                            "tcp_height_mm": payload.get("tcp_height_mm"),
                            "release_linvel": payload.get("release_linvel"),
                            "release_angvel": payload.get("release_angvel"),
                            "final_linvel": payload.get("final_linvel"),
                            "final_angvel": payload.get("final_angvel"),
                            "xy_slip": payload.get("xy_slip"),
                            "post_release_bounce_mm": payload.get("post_release_bounce_mm"),
                            "release_contact_force": payload.get("release_contact_force"),
                            "release_contact_count": payload.get("release_contact_count"),
                            "release_contact_penetration": payload.get("release_contact_penetration"),
                            "mujoco_stable": bool(payload.get("mujoco_stable", payload.get("placement_stable", False))),
                        }
                    )
                gentle_cem_update = agent.gentle_cem.update_from_audio_result(done_ep, payload)
                audio_row.update(_gentle_cem_log_fields(agent, payload, gentle_cem_update))
                stable_cem_update = agent.stable_cem.update_from_audio_result(done_ep, payload)
                audio_row.update(_stable_cem_log_fields(agent, payload, stable_cem_update))
                log_f.write(json.dumps(audio_row, ensure_ascii=False) + "\n")
                log_f.flush()

                if writer:
                    writer.add_scalar("train/success", float(audio_success), done_ep + 1)
                    writer.add_scalar("train/audio_success", float(audio_success), done_ep + 1)
                    writer.add_scalar("audio/ok", float(ok), done_ep + 1)
                    writer.add_scalar("audio/flat", float(audio_row["audio_flat"]), done_ep + 1)
                    writer.add_scalar("audio/gentle", float(audio_row["audio_gentle"]), done_ep + 1)
                    writer.add_scalar("audio/event_count", float(audio_row["audio_event_count"]), done_ep + 1)
                    writer.add_scalar(
                        "audio/effective_event_count",
                        float(audio_row["effective_audio_event_count"]),
                        done_ep + 1,
                    )
                    writer.add_scalar("audio/event_deduped", float(audio_row["event_deduped"]), done_ep + 1)
                    if audio_row["gate_level"] is not None:
                        writer.add_scalar("gate/level", float(audio_row["gate_level"]), done_ep + 1)
                    writer.add_scalar("gate/success", float(audio_success), done_ep + 1)
                    writer.add_scalar("gate/early_release", float(audio_row["early_release"]), done_ep + 1)
                    writer.add_scalar("gate/late_release", float(audio_row["late_release"]), done_ep + 1)
                    writer.add_scalar("gate/release_too_fast", float(audio_row["release_too_fast"]), done_ep + 1)
                    if audio_row.get("flat_audio_score") is not None:
                        writer.add_scalar("audio/flat_audio_score", float(audio_row["flat_audio_score"]), done_ep + 1)
                    if "mujoco_stable" in audio_row:
                        writer.add_scalar("gate/mujoco_stable", float(audio_row["mujoco_stable"]), done_ep + 1)
                    if audio_row["release_t"] is not None:
                        writer.add_scalar("metrics/release_t", float(audio_row["release_t"]), done_ep + 1)
                    if audio_row.get("release_tilt_deg") is not None:
                        writer.add_scalar("metrics/release_tilt_deg", float(audio_row["release_tilt_deg"]), done_ep + 1)
                    if audio_row.get("final_tilt_deg") is not None:
                        writer.add_scalar("metrics/final_tilt_deg", float(audio_row["final_tilt_deg"]), done_ep + 1)
                    if audio_row.get("placement_height_mm") is not None:
                        writer.add_scalar("metrics/placement_height_mm", float(audio_row["placement_height_mm"]), done_ep + 1)
                    if audio_row.get("release_linvel") is not None:
                        writer.add_scalar("metrics/release_linvel", float(audio_row["release_linvel"]), done_ep + 1)
                    if audio_row.get("release_angvel") is not None:
                        writer.add_scalar("metrics/release_angvel", float(audio_row["release_angvel"]), done_ep + 1)
                    if payload.get("reward") is not None:
                        writer.add_scalar("audio/reward", float(payload["reward"]), done_ep + 1)
                    if terminal_reward is not None:
                        writer.add_scalar("train/terminal_reward", float(terminal_reward), done_ep + 1)
                    if audio_row["replay_inserted"] is not None:
                        writer.add_scalar("replay/inserted_from_audio", float(audio_row["replay_inserted"]), done_ep + 1)
                curriculum_audio_history.append(
                    {
                        "ep": int(done_ep),
                        "stage": curriculum_stage_by_ep.get(done_ep, -1),
                        "ok": bool(label_ok),
                        "success": bool(audio_success),
                    }
                )
                g5_refine_audio_history.append(
                    {
                        "ep": int(done_ep),
                        "ok": bool(label_ok),
                        "audio_valid": bool(ok),
                        "released": bool(audio_row.get("released", False)),
                        "terminal_reward": audio_row.get("terminal_reward"),
                        "gate_level": audio_row["gate_level"],
                        "success": bool(audio_success),
                        "flat": bool(audio_row["audio_flat"]),
                        "gentle": bool(audio_row["audio_gentle"]),
                        "flat_source": str(getattr(task_cfg, "gate_flat_source", "audio")),
                        "impact_db": audio_row.get("impact_db"),
                        "drop_height_mm": audio_row.get("drop_height_mm"),
                        "placement_height_mm": audio_row.get("placement_height_mm"),
                        "flat_audio_score": audio_row.get("flat_audio_score"),
                        "release_tilt_deg": audio_row.get("release_tilt_deg"),
                        "final_tilt_deg": audio_row.get("final_tilt_deg"),
                        "late_energy_ratio": audio_row.get("late_energy_ratio"),
                        "secondary_peak_score": audio_row.get("secondary_peak_score"),
                        "tail_linger_score": audio_row.get("tail_linger_score"),
                        "tail_decay_score": audio_row.get("tail_decay_score"),
                        "settle_time_score": audio_row.get("settle_time_score"),
                    }
                )
                if bool(getattr(task_cfg, "log_mujoco_diagnostics", False)):
                    g5_refine_audio_history[-1].update(
                        {
                            "final_linvel": audio_row.get("final_linvel"),
                            "final_angvel": audio_row.get("final_angvel"),
                            "xy_slip": audio_row.get("xy_slip"),
                        }
                    )
                update_flat_tighten_progress()
                if gentle_cem_update and gentle_cem_update.get("cem_jumped"):
                    print(
                        f"  [gentle-cem] ep {done_ep+1} jumped to best: "
                        f"impact_db={agent.gentle_cem.best_impact_db_value():.2f} "
                        f"residual={agent.gentle_cem.best_residual.tolist() if agent.gentle_cem.best_residual is not None else None} "
                        f"mean={agent.gentle_cem.mean.tolist()}"
                    )
                # Flat CEM scores from the same audio label (event count + tail
                # ring), only while the height policy is frozen (flat phase).
                flat_cem_update = None
                if bool(agent.flat_refine_frozen):
                    flat_cem_update = agent.cem_refiner.update_from_audio_result(done_ep, payload)
                    if flat_cem_update:
                        if flat_cem_update.get("cem_demoted_best"):
                            agent.clear_cem_best_trajectory()
                        elif (
                            flat_cem_update.get("cem_jumped_to_best")
                            and float(flat_cem_update.get("flat_score", 0.0)) <= -19.5
                        ):
                            if cem_traj:
                                agent.set_cem_best_trajectory(cem_traj)
                            if bool(getattr(task_cfg, "paper_g2s_curriculum", False)):
                                cur_best = float(agent.cem_refiner.best_score_value())
                                if cur_best <= -20.0 and cur_best < best_stage2_ckpt_score - 0.005:
                                    best_stage2_ckpt_score = cur_best
                                    agent.save(done_ep + 1, name="sac_best.pt", save_buffer=False)
                        flat_cem_row = {
                            "event": "flat_cem_update",
                            "ep": int(done_ep) + 1,
                            "score": float(flat_cem_update.get("score", flat_cem_update.get("flat_score", 0.0))),
                            "flat_score": float(flat_cem_update.get("flat_score", 0.0)),
                            "event_count": int(flat_cem_update.get("event_count", 0)),
                            "tail_ring": float(flat_cem_update.get("tail_ring", 0.0)),
                            "flat_audio_score": float(flat_cem_update.get("flat_audio_score", 0.0)),
                            "late_energy_ratio": float(flat_cem_update.get("late_energy_ratio", 0.0)),
                            "secondary_peak_score": float(flat_cem_update.get("secondary_peak_score", 0.0)),
                            "tail_decay_score": float(flat_cem_update.get("tail_decay_score", 0.0)),
                            "settle_time_score": float(flat_cem_update.get("settle_time_score", 0.0)),
                            "impact_db": flat_cem_update.get("impact_db"),
                            "release_tilt_deg": payload.get("release_tilt_deg"),
                            "final_tilt_deg": payload.get("final_tilt_deg"),
                            "gentle_ok": bool(flat_cem_update.get("gentle_ok", False)),
                            "score_components": flat_cem_update.get("score_components"),
                            "residual": (
                                flat_cem_update["residual"].astype(float).tolist()
                                if isinstance(flat_cem_update.get("residual"), np.ndarray)
                                else flat_cem_update.get("residual")
                            ),
                            "cem_updated": bool(flat_cem_update.get("cem_updated", False)),
                            "cem_jumped_to_best": bool(flat_cem_update.get("cem_jumped_to_best", False)),
                            "cem_ignored": bool(flat_cem_update.get("cem_ignored", False)),
                            "cem_ignore_reason": flat_cem_update.get("cem_ignore_reason"),
                            "cem_archive_size": int(flat_cem_update.get("cem_archive_size", len(agent.cem_refiner.archive))),
                            "cem_best_flat_score": agent.cem_refiner.best_score_value(),
                            "cem_mean": agent.cem_refiner.mean.astype(float).tolist(),
                            "cem_std": agent.cem_refiner.std.astype(float).tolist(),
                        }
                        log_f.write(json.dumps(flat_cem_row, ensure_ascii=False) + "\n")
                        log_f.flush()
                    if (
                        bool(getattr(sac_cfg, "stable_cem_enable", False))
                        and bool(getattr(sac_cfg, "stable_cem_start_after_flat_lock", True))
                        and not bool(agent.stable_cem.active)
                        and np.isfinite(agent.cem_refiner.best_score_value())
                        and agent.cem_refiner.best_score_value() <= float(getattr(sac_cfg, "flat_cem_lock_score", 0.20))
                    ):
                        agent.stable_cem.activate(reset=True)
                        stable_start_row = {
                            "event": "stable_cem_activated",
                            "ep": int(done_ep) + 1,
                            "flat_cem_best_score": agent.cem_refiner.best_score_value(),
                            "flat_cem_lock_score": float(getattr(sac_cfg, "flat_cem_lock_score", 0.20)),
                            "stable_cem_mean": agent.stable_cem.mean.astype(float).tolist(),
                            "stable_cem_std": agent.stable_cem.std.astype(float).tolist(),
                        }
                        log_f.write(json.dumps(stable_start_row, ensure_ascii=False) + "\n")
                        log_f.flush()
                    if flat_cem_update and flat_cem_update.get("cem_jumped_to_best"):
                        print(
                            f"  [flat-cem] ep {done_ep+1} jumped to best: "
                            f"flat_score={agent.cem_refiner.best_score_value():.3f} "
                            f"residual={agent.cem_refiner.best_residual.tolist() if agent.cem_refiner.best_residual is not None else None} "
                            f"mean={agent.cem_refiner.mean.tolist()}"
                        )
                for monitor_row in audio_policy_monitor(done_ep):
                    log_f.write(json.dumps(monitor_row, ensure_ascii=False) + "\n")
                    log_f.flush()
                    if writer:
                        if monitor_row["event"] in {"audio_best_checkpoint", "audio_height_best_checkpoint"}:
                            writer.add_scalar(
                                "gate/best_g5_rate",
                                float(monitor_row["recent_g5_rate"]),
                                done_ep + 1,
                            )
                            if monitor_row.get("recent_low_drop_rate") is not None:
                                writer.add_scalar(
                                    "metrics/best_low_drop_rate",
                                    float(monitor_row["recent_low_drop_rate"]),
                                    done_ep + 1,
                                )
                        elif monitor_row["event"] == "audio_policy_collapse_warning":
                            writer.add_scalar(
                                "gate/collapse_drop",
                                float(monitor_row["drop"]),
                                done_ep + 1,
                            )
                switch_row = maybe_enable_g5_refine(done_ep)
                if switch_row is not None:
                    log_f.write(json.dumps(switch_row, ensure_ascii=False) + "\n")
                    log_f.flush()
                    print(
                        "  [g5-refine] enabled "
                        f"recent_g5={switch_row['recent_g5_rate']:.3f}/"
                        f"{switch_row['threshold']:.2f} "
                        f"window={switch_row['window']} at ep {switch_row['ep']}"
                    )
                    if writer:
                        writer.add_scalar("gate/g5_refine", 1.0, done_ep + 1)
                        writer.add_scalar(
                            "gate/g5_refine_recent_rate",
                                float(switch_row["recent_g5_rate"]),
                                done_ep + 1,
                            )
                audio_stop_row = maybe_request_audio_stop(done_ep)
                if audio_stop_row is not None:
                    log_f.write(json.dumps(audio_stop_row, ensure_ascii=False) + "\n")
                    log_f.flush()
                    if writer:
                        writer.add_scalar(
                            "gate/audio_early_stop_g5_rate",
                            float(audio_stop_row["recent_g5_rate"]),
                            done_ep + 1,
                        )
            maybe_advance_curriculum()

        ep_cursor = start_ep
        last_completed_ep = int(start_ep)
        while ep_cursor < sac_cfg.total_episodes:
            if stop_requested:
                break
            t0 = time.time()
            batch_eps = list(
                range(ep_cursor, min(ep_cursor + max(1, sac_cfg.num_envs), sac_cfg.total_episodes))
            )
            batch_sac_cfg = active_sac_cfg_for_height(batch_eps[0])
            batch_task_cfg = _task_cfg_with_flat_action_mode(
                task_cfg,
                batch_sac_cfg,
                flat_refine_active=bool(agent.flat_refine_frozen),
            )
            batch_stage = curriculum_stage_by_ep.get(batch_eps[0], curriculum_stage_idx)
            for batch_ep in batch_eps:
                curriculum_stage_by_ep[int(batch_ep)] = int(batch_stage)
            if args.parallel_mujoco:
                results = run_episode_batch_parallel(
                    mujoco_workers[: len(batch_eps)],
                    agent,
                    episode_indices=batch_eps,
                    task_cfg=batch_task_cfg,
                    sac_cfg=batch_sac_cfg,
                )
            else:
                results = run_episode_batch(
                    envs[: len(batch_eps)],
                    agent,
                    episode_indices=batch_eps,
                    task_cfg=batch_task_cfg,
                    sac_cfg=batch_sac_cfg,
                )

            for result in results:
                ep = int(result["ep"])
                last_completed_ep = max(last_completed_ep, ep + 1)
                env = None if args.parallel_mujoco else envs[int(result["env_index"])]
                trajectory = result["trajectory"]
                ep_return = float(result["return"])
                info = result["info"]
                metrics = info.get("placement_metrics", {})
                released = bool(metrics.get("released", info.get("released", False)))
                success = None if args.audio_reward else _trajectory_success(info)
                scripted_prob = _scripted_mix_prob(ep, sac_cfg)
                start_height = float(result.get("start_height", _curriculum_height_for_episode(task_cfg, batch_sac_cfg, ep)))
                audio_collision = info.get("audio_collision", {})

                height_anchor = None
                if args.audio_reward and not agent.flat_refine_frozen:
                    height_anchor = agent.gentle_cem.observe_rollout_height(
                        ep,
                        {
                            "released": released,
                            "drop_height_mm": audio_collision.get("drop_height_mm"),
                            "gentle_cem_residual": result.get("gentle_cem_residual"),
                        },
                    )
                    if height_anchor is not None:
                        log_f.write(json.dumps(height_anchor, ensure_ascii=False) + "\n")
                        log_f.flush()

                if args.audio_reward:
                    job = _make_audio_job(env, result, task_cfg)
                    if job is not None:
                        pending_audio_jobs.append(job)
                        if getattr(args, "provisional_replay", True):
                            with replay_lock:
                                _add_terminal_failure_to_replay(agent, trajectory, info)
                    else:
                        replay_inserted = 0
                        if not released:
                            with replay_lock:
                                replay_inserted = _add_terminal_failure_to_replay(agent, trajectory, info)
                        fail_reason = _no_release_fail_reason(info) if not released else None
                        terminal_reward = (
                            float(getattr(task_cfg, "reward_clip_min", -12.0))
                            if bool(getattr(task_cfg, "use_paper_audio_reward", True))
                            else (float(trajectory[-1].get("reward", -12.0)) if trajectory else -12.0)
                        )
                        with final_audio_lock:
                            final_audio[ep] = {
                                "ok": False,
                                "label_ok": bool(not released),
                                "label_source": "no_release_fallback" if not released else "missing_audio_job",
                                "error": None if not released else "missing_release_audio_job",
                                "reward": None,
                                "released": released,
                                "gate_level": 0 if not released else None,
                                "gate_name": "invalid_attempt" if not released else None,
                                "gate_fail_reason": fail_reason,
                                "terminal_reward": terminal_reward if not released else None,
                                "replay_inserted": int(replay_inserted),
                                "skipped_replay": bool(released),
                                "terminal_failure_replay": bool(not released),
                            }
                else:
                    with replay_lock:
                        _add_trajectory_to_replay(agent, trajectory, info)
                    if bool(getattr(task_cfg, "mujoco_gentle_stable_reward", False)):
                        payload = _mujoco_label_payload(info, task_cfg)
                        gentle_cem_update = None
                        stable_cem_update = None
                        if not bool(agent.flat_refine_frozen):
                            gentle_cem_update = _mujoco_gentle_cem_update(agent, ep, payload)
                            low_drop_locked = (
                                agent.gentle_cem.best_drop_height_mm is not None
                                and float(agent.gentle_cem.best_drop_height_mm)
                                <= float(getattr(task_cfg, "mujoco_gentle_drop_mm", 10.0))
                                and bool(getattr(agent.gentle_cem, "hard_locked_best", False))
                            )
                            if low_drop_locked and bool(getattr(task_cfg, "freeze_height_after_best", True)):
                                agent.freeze_height_policy_from_current_actor()
                                if bool(getattr(sac_cfg, "stable_cem_enable", False)):
                                    agent.stable_cem.activate(reset=True)
                                height_best_seen = True
                                log_f.write(
                                    json.dumps(
                                        {
                                            "event": "mujoco_label_height_best",
                                            "ep": ep + 1,
                                            "drop_height_mm": payload.get("drop_height_mm"),
                                            "best_drop_height_mm": agent.gentle_cem.best_drop_height_mm,
                                            "gentle_cem_update": _json_safe(gentle_cem_update),
                                            "height_frozen": bool(agent.height_frozen),
                                            "stable_cem_active": bool(agent.stable_cem.active),
                                        },
                                        ensure_ascii=False,
                                    )
                                    + "\n"
                                )
                                log_f.flush()
                        elif agent.stable_cem.active:
                            stable_cem_update = agent.stable_cem.update_from_audio_result(ep, payload)
                        info["mujoco_label_payload"] = payload
                        info["mujoco_gentle_cem_update"] = gentle_cem_update
                        info["mujoco_stable_cem_update"] = stable_cem_update

                join_finished_audio()
                submit_audio_jobs(force=False)
                consume_audio_results()
                if stop_requested:
                    break

                # Flat CEM now updates asynchronously from the audio label (see
                # consume_audio_results); no synchronous MuJoCo-tilt update here.
                cem_update = None

                update_stats: list[dict[str, float]] = []
                if ep >= sac_cfg.warmup_episodes:
                    for _ in range(sac_cfg.updates_per_episode):
                        with replay_lock:
                            stats = agent.update()
                        if stats is not None:
                            update_stats.append(stats)

                avg_critic = float(np.mean([s["critic_loss"] for s in update_stats])) if update_stats else 0.0
                avg_actor = float(np.mean([s["actor_loss"] for s in update_stats])) if update_stats else 0.0
                avg_bc = float(np.mean([s["bc_loss"] for s in update_stats])) if update_stats else 0.0
                avg_bc_zero_audio = (
                    float(np.mean([s["bc_zero_audio_loss"] for s in update_stats]))
                    if update_stats
                    else 0.0
                )
                avg_bc_count = float(np.mean([s["bc_batch_count"] for s in update_stats])) if update_stats else 0.0
                avg_det_gate = (
                    float(np.mean([s["det_release_gate_mean"] for s in update_stats]))
                    if update_stats
                    else 0.0
                )
                avg_det_gate_zero_audio = (
                    float(np.mean([s["det_release_gate_zero_audio_mean"] for s in update_stats]))
                    if update_stats
                    else 0.0
                )
                avg_demo_gate = (
                    float(np.mean([s["det_release_gate_demo"] for s in update_stats]))
                    if update_stats
                    else 0.0
                )
                avg_demo_gate_zero_audio = (
                    float(np.mean([s["det_release_gate_demo_zero_audio"] for s in update_stats]))
                    if update_stats
                    else 0.0
                )
                avg_demo_target_gate = (
                    float(np.mean([s["demo_release_target"] for s in update_stats]))
                    if update_stats
                    else 0.0
                )
                avg_height_frozen = (
                    float(np.mean([s.get("height_frozen", 0.0) for s in update_stats]))
                    if update_stats
                    else float(agent.height_frozen)
                )
                avg_flat_refine_frozen = (
                    float(np.mean([s.get("flat_refine_frozen", 0.0) for s in update_stats]))
                    if update_stats
                    else float(agent.flat_refine_frozen)
                )
                alpha = float(agent.alpha.detach().cpu())
                agent.critic_losses.append(avg_critic)
                agent.actor_losses.append(avg_actor)
                agent.alpha_vals.append(alpha)
                if not args.audio_reward:
                    agent.ep_rewards.append(float(ep_return))
                    agent.successes.append(float(success))

                reward_components = info.get("reward_components", {})
                reset_info = info.get("reset_info", {})
                elapsed = time.time() - t0
                with replay_lock:
                    replay_len = len(agent.replay)
                    replay_stats = agent.replay.stats()
                row = {
                    "event": "rollout",
                    "ep": ep + 1,
                    "input_modality": sac_cfg.input_modality,
                    "return_process": float(ep_return),
                    "success": success,
                    "success_pending_audio": bool(args.audio_reward),
                    "released": released,
                    "timeout": bool(metrics.get("timeout", False)),
                    "audio_reward_pending": bool(args.audio_reward),
                    "audio_event_labels": len(audio_collision.get("collision_events", [])),
                    "drop_height_mm": audio_collision.get("drop_height_mm"),
                    "placement_height_mm": audio_collision.get("drop_height_mm"),
                    "drop_height_source": audio_collision.get("drop_height_source"),
                    "buf": replay_len,
                    "pending_audio": len(pending_audio_jobs),
                    "alpha": alpha,
                    "critic_loss": avg_critic,
                    "actor_loss": avg_actor,
                    "bc_loss": avg_bc,
                    "bc_zero_audio_loss": avg_bc_zero_audio,
                    "bc_batch_count": avg_bc_count,
                    "det_release_gate_mean": avg_det_gate,
                    "det_release_gate_zero_audio_mean": avg_det_gate_zero_audio,
                    "det_release_gate_demo": avg_demo_gate,
                    "det_release_gate_demo_zero_audio": avg_demo_gate_zero_audio,
                    "demo_release_target": avg_demo_target_gate,
                    "height_frozen": bool(agent.height_frozen),
                    "height_frozen_update_fraction": float(avg_height_frozen),
                    "flat_refine_only": bool(agent.flat_refine_frozen),
                    "flat_refine_update_fraction": float(avg_flat_refine_frozen),
                    "flat_refine_train_dims": list(agent.flat_refine_train_dims),
                    "flat_refine_frozen_dims": list(agent.flat_refine_frozen_dims),
                    "flat_refine_release_gate_margin": float(agent.flat_refine_release_gate_margin),
                    "cem_refine_active": bool(agent.cem_refiner.active),
                    "cem_refine_mean": agent.cem_refiner.mean.astype(float).tolist(),
                    "cem_refine_std": agent.cem_refiner.std.astype(float).tolist(),
                    "cem_refine_updates": int(agent.cem_refiner.update_count),
                    "cem_refine_archive_size": int(len(agent.cem_refiner.archive)),
                    "cem_refine_best_flat_score": agent.cem_refiner.best_score_value(),
                    "cem_refine_explore_boost": float(agent.cem_refiner.explore_boost),
                    "cem_refine_use_frozen_baseline": bool(getattr(agent.sac_cfg, "cem_refine_use_frozen_baseline", True)),
                    "cem_residual": result.get("cem_residual"),
                    "gentle_cem_active": bool(agent.gentle_cem.active),
                    "gentle_cem_mean": agent.gentle_cem.mean.astype(float).tolist(),
                    "gentle_cem_std": agent.gentle_cem.std.astype(float).tolist(),
                    "gentle_cem_updates": int(agent.gentle_cem.update_count),
                    "gentle_cem_archive_size": int(len(agent.gentle_cem.archive)),
                    "gentle_cem_best_impact_db": float(agent.gentle_cem.best_impact_db_value()),
                    "gentle_cem_best_drop_height_mm": agent.gentle_cem.best_drop_height_mm,
                    "gentle_cem_best_score": float(agent.gentle_cem.best_score),
                    "gentle_cem_best_residual": (
                        None
                        if agent.gentle_cem.best_residual is None
                        else agent.gentle_cem.best_residual.astype(float).tolist()
                    ),
                    "gentle_cem_residual": result.get("gentle_cem_residual"),
                    "gentle_cem_update": _json_safe(info.get("mujoco_gentle_cem_update")),
                    "stable_cem_active": bool(agent.stable_cem.active),
                    "stable_cem_mean": agent.stable_cem.mean.astype(float).tolist(),
                    "stable_cem_std": agent.stable_cem.std.astype(float).tolist(),
                    "stable_cem_best_score": float(agent.stable_cem.best_score),
                    "stable_cem_best_residual": (
                        None
                        if agent.stable_cem.best_residual is None
                        else agent.stable_cem.best_residual.astype(float).tolist()
                    ),
                    "stable_cem_hard_locked": bool(getattr(agent.stable_cem, "hard_locked_best", False)),
                    "stable_cem_best_confirm_count": int(
                        sum(getattr(agent.stable_cem, "best_confirm_history", []) or [])
                    ),
                    "stable_cem_best_confirm_window": int(
                        len(getattr(agent.stable_cem, "best_confirm_history", []) or [])
                    ),
                    "stable_cem_hard_lock_bad_count": int(
                        sum(not x for x in (getattr(agent.stable_cem, "hard_lock_eval_history", []) or []))
                    ),
                    "stable_cem_hard_lock_window": int(
                        len(getattr(agent.stable_cem, "hard_lock_eval_history", []) or [])
                    ),
                    "stable_cem_updates": int(agent.stable_cem.update_count),
                    "stable_cem_archive_size": int(len(agent.stable_cem.archive)),
                    "stable_cem_residual": result.get("stable_cem_residual"),
                    "stable_cem_update": _json_safe(info.get("mujoco_stable_cem_update")),
                    "mujoco_label_reward": bool(getattr(task_cfg, "mujoco_gentle_stable_reward", False)),
                    "mujoco_gentle": metrics.get("mujoco_gentle"),
                    "mujoco_stable": metrics.get("mujoco_stable", metrics.get("stable")),
                    "mujoco_success": metrics.get("mujoco_success", metrics.get("success")),
                    "mujoco_valid_release": metrics.get("mujoco_valid_release"),
                    "mujoco_release_in_contact": metrics.get("mujoco_release_in_contact"),
                    "mujoco_pose_ok": metrics.get("mujoco_pose_ok"),
                    "mujoco_no_slip": metrics.get("mujoco_no_slip"),
                    "mujoco_motion_ok": metrics.get("mujoco_motion_ok"),
                    "slip_distance_mm": metrics.get(
                        "mujoco_slip_distance_mm",
                        None
                        if metrics.get("slip_distance") is None
                        else float(metrics.get("slip_distance", 0.0) or 0.0) * 1000.0,
                    ),
                    "cem_score": None if cem_update is None else cem_update.get("score"),
                    "cem_updated": bool(cem_update.get("cem_updated", False)) if cem_update is not None else False,
                    "cem_jumped_to_best": (
                        bool(cem_update.get("cem_jumped_to_best", False))
                        if cem_update is not None
                        else False
                    ),
                    "cem_archive_size": None if cem_update is None else cem_update.get("cem_archive_size"),
                    "cem_best_flat_score": None if cem_update is None else cem_update.get("cem_best_flat_score"),
                    "scripted_prob": float(scripted_prob),
                    "curriculum_stage": curriculum_stage_by_ep.get(ep),
                    "curriculum_height": start_height,
                    "start_height": start_height,
                    "reset_start_height": reset_info.get("start_tcp_height"),
                    "requested_start_height": reset_info.get("requested_start_tcp_height"),
                    "reset_failure_reason": reset_info.get("grasp_failed_reason", ""),
                    "start_object_tilt_deg": reset_info.get("start_object_tilt_deg"),
                    "initial_tool_roll_deg": reset_info.get("initial_tool_roll_deg"),
                    "initial_tool_pitch_deg": reset_info.get("initial_tool_pitch_deg"),
                    "initial_tool_tilt_deg": reset_info.get("initial_tool_tilt_deg"),
                    "desired_roll_deg": info.get("desired_roll_deg"),
                    "desired_pitch_deg": info.get("desired_pitch_deg"),
                    "desired_tilt_deg": info.get("desired_tilt_deg"),
                    "absolute_tool_tilt_action": info.get("absolute_tool_tilt_action"),
                    "absolute_tool_tilt_max_deg": info.get("absolute_tool_tilt_max_deg"),
                    "object_tilt_deg": info.get("object_tilt_deg"),
                    "release_tilt_deg": metrics.get("release_tilt_deg"),
                    "final_tilt_deg": metrics.get("final_tilt_deg"),
                    "release_t": audio_collision.get("release_t"),
                    "contact_t": audio_collision.get("contact_t"),
                    "early_release": metrics.get("early_release", audio_collision.get("early_release")),
                    "late_release": metrics.get("late_release", audio_collision.get("late_release")),
                    "release_too_fast": metrics.get("release_too_fast", audio_collision.get("release_too_fast")),
                    "timeout": bool(metrics.get("timeout", False)),
                    "grasp_failed": bool(metrics.get("grasp_failed", False)),
                    "pre_release_contact": bool(metrics.get("pre_release_contact", False)),
                    "hard_collision": bool(metrics.get("hard_collision", False)),
                    "no_table_contact": bool(metrics.get("no_table_contact", False)),
                    "gentle_touchdown_release": metrics.get("gentle_touchdown_release"),
                    "release_guard_suppressed_count": info.get("release_guard_suppressed_count"),
                    "action_source": trajectory[0].get("info", {}).get("action_source", "unknown") if trajectory else "unknown",
                    "elapsed_sec": elapsed,
                    "reward_components_process": reward_components,
                    **replay_stats,
                }
                if bool(getattr(task_cfg, "log_mujoco_diagnostics", False)):
                    row.update(
                        {
                            "tcp_height_mm": audio_collision.get("tcp_height_mm"),
                            "release_linvel": metrics.get("release_linvel", audio_collision.get("release_linvel")),
                            "release_angvel": metrics.get("release_angvel", audio_collision.get("release_angvel")),
                            "final_linvel": metrics.get("final_linvel"),
                            "final_angvel": metrics.get("final_angvel"),
                            "xy_slip": metrics.get("xy_slip", metrics.get("slip_distance")),
                            "post_release_bounce_mm": metrics.get("post_release_bounce_mm"),
                            "mujoco_stable": metrics.get("mujoco_stable", metrics.get("stable")),
                        }
                    )
                rollout_height_history.append(
                    {
                        "ep": int(ep) + 1,
                        "released": bool(released),
                        "timeout": bool(metrics.get("timeout", False)),
                        "drop_height_mm": audio_collision.get("drop_height_mm"),
                        "placement_height_mm": audio_collision.get("drop_height_mm"),
                        "drop_height_source": audio_collision.get("drop_height_source"),
                        "gentle_touchdown_release": metrics.get("gentle_touchdown_release"),
                        "release_tilt_deg": metrics.get("release_tilt_deg"),
                    }
                )
                if len(rollout_height_history) > 5000:
                    del rollout_height_history[: len(rollout_height_history) - 5000]
                log_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                log_f.flush()

                if (
                    bool(getattr(task_cfg, "mujoco_gentle_stable_reward", False))
                    and bool(row.get("mujoco_success", False))
                ):
                    def _mujoco_best_component(name: str, default: float = 0.0) -> float:
                        try:
                            value = float(row.get(name, default) or default)
                            return value if np.isfinite(value) else default
                        except (TypeError, ValueError):
                            return default

                    mujoco_success_score = (
                        _mujoco_best_component("drop_height_mm")
                        + 3.0 * _mujoco_best_component("release_tilt_deg")
                        + 3.0 * _mujoco_best_component("final_tilt_deg")
                        + 0.5 * _mujoco_best_component("slip_distance_mm")
                    )
                    if mujoco_success_score < best_mujoco_success_score:
                        best_mujoco_success_score = float(mujoco_success_score)
                        best_path = agent.save(
                            ep + 1,
                            name="sac_best_sim.pt",
                            save_buffer=True,
                        )
                        best_row = {
                            "event": "mujoco_best_checkpoint",
                            "ep": int(ep) + 1,
                            "score": float(mujoco_success_score),
                            "drop_height_mm": row.get("drop_height_mm"),
                            "release_tilt_deg": row.get("release_tilt_deg"),
                            "final_tilt_deg": row.get("final_tilt_deg"),
                            "slip_distance_mm": row.get("slip_distance_mm"),
                            "path": str(best_path),
                            "stable_cem_best_score": row.get("stable_cem_best_score"),
                            "stable_cem_best_residual": row.get("stable_cem_best_residual"),
                        }
                        log_f.write(json.dumps(best_row, ensure_ascii=False) + "\n")
                        log_f.flush()

                if writer:
                    writer.add_scalar("train/return_process", ep_return, ep + 1)
                    if success is not None:
                        writer.add_scalar("train/success", float(success), ep + 1)
                    writer.add_scalar("train/alpha", alpha, ep + 1)
                    writer.add_scalar("train/buffer_size", replay_len, ep + 1)
                    writer.add_scalar("train/pending_audio", len(pending_audio_jobs), ep + 1)
                    for key, value in replay_stats.items():
                        writer.add_scalar(f"replay/{key}", float(value), ep + 1)
                    writer.add_scalar("loss/critic", avg_critic, ep + 1)
                    writer.add_scalar("loss/actor", avg_actor, ep + 1)
                    writer.add_scalar("loss/bc", avg_bc, ep + 1)
                    writer.add_scalar("loss/bc_zero_audio", avg_bc_zero_audio, ep + 1)
                    writer.add_scalar("loss/bc_batch_count", avg_bc_count, ep + 1)
                    writer.add_scalar("policy/det_release_gate_mean", avg_det_gate, ep + 1)
                    writer.add_scalar("policy/det_release_gate_zero_audio_mean", avg_det_gate_zero_audio, ep + 1)
                    writer.add_scalar("policy/det_release_gate_demo", avg_demo_gate, ep + 1)
                    writer.add_scalar("policy/det_release_gate_demo_zero_audio", avg_demo_gate_zero_audio, ep + 1)
                    writer.add_scalar("policy/demo_release_target", avg_demo_target_gate, ep + 1)
                    writer.add_scalar("policy/height_frozen", float(agent.height_frozen), ep + 1)
                    writer.add_scalar("policy/flat_refine_only", float(agent.flat_refine_frozen), ep + 1)
                    writer.add_scalar("train/scripted_prob", scripted_prob, ep + 1)
                    writer.add_scalar("train/start_height", start_height, ep + 1)
                    for key, value in reward_components.items():
                        writer.add_scalar(f"reward_process/{key}", float(value), ep + 1)
                    writer.add_scalar("metrics/released", float(released), ep + 1)
                    writer.add_scalar("metrics/timeout", float(row["timeout"]), ep + 1)

                result_tag = "released" if released else "fail"
                audio_tag = "aud" if args.audio_reward else "phy"
                fail_note = f" fail={row['reset_failure_reason']}" if row.get("reset_failure_reason") else ""
                print(
                    f"[ep {ep + 1:4d}] ret={ep_return:7.2f} {result_tag:7s} {audio_tag} "
                    f"| src={row['action_source'][:3]} pS={scripted_prob:.2f} "
                    f"h={start_height:.3f}/s{row.get('curriculum_stage')} "
                    f"| buf={replay_len:6d} pend={len(pending_audio_jobs):2d} alpha={alpha:.4f} "
                    f"| cl={avg_critic:.4f} al={avg_actor:.4f} "
                    f"bc={avg_bc:.4f}/{avg_bc_zero_audio:.4f} "
                    f"g0={avg_demo_gate_zero_audio:.2f}{fail_note} | {elapsed:.1f}s"
                )

                if (ep + 1) % sac_cfg.checkpoint_every == 0:
                    with replay_lock:
                        agent.save(ep + 1)

                if sac_cfg.eval_every > 0 and (ep + 1) % sac_cfg.eval_every == 0:
                    eval_stats = evaluate_policy(
                        agent,
                        _task_cfg_for_episode(task_cfg, batch_sac_cfg, ep),
                        episodes=sac_cfg.eval_episodes,
                        ep=ep + 1,
                        record_video=True,
                    )
                    print(
                        f"  [eval] return={eval_stats['eval_return']:.2f} "
                        f"release_rate={eval_stats['eval_release_rate']:.2f} "
                        f"step={eval_stats['eval_mean_release_step']:.1f} "
                        f"drop={eval_stats['eval_mean_drop_height_mm']:.1f}mm "
                        f"act_gate={eval_stats['eval_mean_terminal_gate']:.2f} "
                        f"proc_gate={eval_stats['eval_mean_gate_level']:.2f} "
                        "(zero-audio deterministic)"
                    )
                    if writer:
                        for k, v in eval_stats.items():
                            writer.add_scalar(f"eval/{k}", v, ep + 1)

            ep_cursor += len(results)

        while pending_audio_jobs:
            submit_audio_jobs(force=True)
        for slot, thread in enumerate(audio_threads):
            if thread is not None:
                thread.join()
                audio_threads[slot] = None
                print(f"  [ReCAudio:{slot}] final background batch finished")
        consume_audio_results()
        for slot, worker in enumerate(audio_workers):
            if worker is not None:
                worker.close()
                audio_workers[slot] = None

        if final_audio:
            audio_log_path = Path(task_cfg.log_dir) / f"{run_name}_audio_rewards.jsonl"
            with audio_log_path.open("w", encoding="utf-8") as audio_f:
                for ep, payload in sorted(final_audio.items()):
                    audio_f.write(json.dumps({"ep": ep + 1, **payload}, ensure_ascii=False) + "\n")
            print(f"audio reward log -> {audio_log_path}")

    if args.parallel_mujoco:
        close_mujoco_workers(mujoco_workers)
    else:
        for env in envs:
            env.close()
    with replay_lock:
        final_save_ep = (
            int(stop_row["ep"])
            if stop_row is not None and stop_row.get("ep") is not None
            else int(last_completed_ep)
        )
        agent.save(final_save_ep)
    plot_metrics(agent, Path(task_cfg.video_dir) / "training_curves.png")
    if writer:
        writer.close()
    print(f"training log -> {log_path}")


def _scripted_mix_prob(ep: int, sac_cfg: SACConfig) -> float:
    if ep < sac_cfg.warmup_episodes:
        return 1.0
    progress = min(
        1.0,
        max(0.0, (ep - sac_cfg.warmup_episodes) / max(1, sac_cfg.scripted_mix_decay_episodes)),
    )
    return float(
        sac_cfg.scripted_mix_start * (1.0 - progress)
        + sac_cfg.scripted_mix_final * progress
    )


def plot_metrics(agent: SACAgent, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    def smooth(x, w=20):
        arr = np.asarray(x, dtype=np.float64)
        if arr.size < w:
            return arr
        return np.convolve(arr, np.ones(w) / w, mode="valid")

    axes[0, 0].plot(agent.ep_rewards, alpha=0.35, label="return")
    if len(agent.ep_rewards) >= 20:
        axes[0, 0].plot(smooth(agent.ep_rewards), label="smoothed")
    axes[0, 0].set_title("Episode Return")
    axes[0, 0].legend()

    axes[0, 1].plot(agent.successes, alpha=0.35, label="success")
    if len(agent.successes) >= 20:
        axes[0, 1].plot(smooth(agent.successes), label="smoothed")
    axes[0, 1].set_title("Success Rate")
    axes[0, 1].legend()

    axes[1, 0].plot(agent.critic_losses, label="critic")
    axes[1, 0].plot(agent.actor_losses, label="actor")
    axes[1, 0].set_title("Loss")
    axes[1, 0].legend()

    axes[1, 1].plot(agent.alpha_vals, label="alpha")
    axes[1, 1].set_title("Entropy Temperature")
    axes[1, 1].legend()

    plt.tight_layout()
    plt.savefig(str(out_path), dpi=150)
    plt.close(fig)
    print(f"[plot] saved -> {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=SAC_CFG.total_episodes)
    parser.add_argument("--warmup-episodes", type=int, default=SAC_CFG.warmup_episodes)
    parser.add_argument("--batch-size", type=int, default=SAC_CFG.batch_size)
    parser.add_argument("--replay-capacity", type=int, default=SAC_CFG.replay_capacity)
    parser.add_argument("--updates-per-episode", type=int, default=SAC_CFG.updates_per_episode)
    parser.add_argument("--lr-alpha", type=float, default=SAC_CFG.lr_alpha)
    parser.add_argument("--target-entropy-scale", type=float, default=SAC_CFG.target_entropy_scale)
    parser.add_argument("--initial-alpha", type=float, default=getattr(SAC_CFG, "initial_alpha", 1.0))
    parser.add_argument("--min-alpha", type=float, default=SAC_CFG.min_alpha)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument(
        "--resume-reset-flat-refine",
        action="store_true",
        help="Load weights/buffer from --resume but clear height/flat frozen state so flat refine must be re-entered.",
    )
    parser.add_argument(
        "--resume-buffer",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Load the replay buffer next to --resume. Use --no-resume-buffer for policy-only fine-tuning.",
    )
    parser.add_argument("--seed", type=int, default=SAC_CFG.seed)
    parser.add_argument("--num-envs", type=int, default=SAC_CFG.num_envs)
    parser.add_argument(
        "--max-num-envs",
        type=int,
        default=8,
        help="Safety cap for MuJoCo rollout workers. Large values can oversubscribe EGL/CPU and slow training.",
    )
    parser.add_argument(
        "--parallel-mujoco",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Step MuJoCo benches in separate worker processes.",
    )
    parser.add_argument(
        "--input-modality",
        choices=("vision_audio", "vision_only", "audio_only"),
        default=getattr(SAC_CFG, "input_modality", "vision_audio"),
        help=(
            "SAC observation modality. vision_audio is the main setting; "
            "vision_only zeros audio observations; audio_only zeros visual observations."
        ),
    )
    parser.add_argument("--checkpoint-dir", type=str, default=TASK_CFG.checkpoint_dir)
    parser.add_argument("--video-dir", type=str, default=TASK_CFG.video_dir)
    parser.add_argument("--run-dir", type=str, default=TASK_CFG.run_dir)
    parser.add_argument("--log-dir", type=str, default=TASK_CFG.log_dir)
    parser.add_argument("--audio-tmp-dir", type=str, default=TASK_CFG.audio_tmp_dir)
    parser.add_argument("--mmaudio-output-dir", type=str, default=TASK_CFG.mmaudio_output_dir)
    parser.add_argument("--mujoco-device", type=str, default=os.environ.get("MUJOCO_CUDA_DEVICE", "0"))
    parser.add_argument("--mujoco-devices", type=str, default=os.environ.get("MUJOCO_CUDA_DEVICES", "auto"))
    parser.add_argument("--audio-batch-size", type=int, default=SAC_CFG.audio_batch_size)
    parser.add_argument("--audio-workers", type=int, default=SAC_CFG.audio_workers)
    parser.add_argument("--audio-fail-sample-n", type=int, default=SAC_CFG.audio_fail_sample_n)
    parser.add_argument("--audio-credit-sample-n", type=int, default=TASK_CFG.audio_credit_sample_n)
    parser.add_argument("--audio-credit-success-reward", type=float, default=TASK_CFG.audio_credit_success_reward)
    parser.add_argument(
        "--audio-credit-success-min-fraction",
        type=float,
        default=TASK_CFG.audio_credit_success_min_fraction,
        help="Minimum success credit fraction in bootstrap G5 mode.",
    )
    parser.add_argument(
        "--audio-credit-success-min-fraction-refine",
        type=float,
        default=TASK_CFG.audio_credit_success_min_fraction_refine,
        help="Minimum success credit fraction when --gate-g5-refine is enabled.",
    )
    parser.add_argument("--audio-credit-loud-penalty", type=float, default=TASK_CFG.audio_credit_loud_penalty)
    parser.add_argument(
        "--audio-credit-multi-event-penalty",
        type=float,
        default=TASK_CFG.audio_credit_multi_event_penalty,
    )
    parser.add_argument(
        "--audio-credit-release-gate-weighted",
        action=argparse.BooleanOptionalAction,
        default=TASK_CFG.audio_credit_release_gate_weighted,
        help="Weight audio credit by the real transition release_gate action; this is RL reward shaping, not BC.",
    )
    parser.add_argument("--audio-credit-release-gate-floor", type=float, default=TASK_CFG.audio_credit_release_gate_floor)
    parser.add_argument("--audio-credit-release-gate-power", type=float, default=TASK_CFG.audio_credit_release_gate_power)
    parser.add_argument("--no-release-credit-sample-n", type=int, default=TASK_CFG.no_release_credit_sample_n)
    parser.add_argument("--no-release-credit-penalty", type=float, default=TASK_CFG.no_release_credit_penalty)
    parser.add_argument("--no-release-replay-sample-n", type=int, default=TASK_CFG.no_release_replay_sample_n)
    parser.add_argument(
        "--pre-release-contact-credit-penalty",
        type=float,
        default=TASK_CFG.pre_release_contact_credit_penalty,
    )
    parser.add_argument(
        "--pre-release-contact-descent-penalty",
        type=float,
        default=TASK_CFG.pre_release_contact_descent_penalty,
    )
    parser.add_argument("--valid-release-credit-sample-n", type=int, default=TASK_CFG.valid_release_credit_sample_n)
    parser.add_argument("--valid-release-credit-reward", type=float, default=TASK_CFG.valid_release_credit_reward)
    parser.add_argument("--valid-release-credit-min-time-s", type=float, default=TASK_CFG.valid_release_credit_min_time_s)
    parser.add_argument("--valid-release-credit-time-ramp-s", type=float, default=TASK_CFG.valid_release_credit_time_ramp_s)
    parser.add_argument("--audio-credit-loud-descent-reward", type=float, default=TASK_CFG.audio_credit_loud_descent_reward)
    parser.add_argument("--audio-credit-descent-action-min", type=float, default=TASK_CFG.audio_credit_descent_action_min)
    parser.add_argument("--audio-credit-descent-max-time-s", type=float, default=TASK_CFG.audio_credit_descent_max_time_s)
    parser.add_argument(
        "--audio-credit-descent-late-fade-s",
        type=float,
        default=TASK_CFG.audio_credit_descent_late_fade_s,
    )
    parser.add_argument("--audio-credit-early-loud-penalty", type=float, default=TASK_CFG.audio_credit_early_loud_penalty)
    parser.add_argument("--audio-credit-early-release-time-s", type=float, default=TASK_CFG.audio_credit_early_release_time_s)
    parser.add_argument("--audio-credit-early-release-ramp-s", type=float, default=TASK_CFG.audio_credit_early_release_ramp_s)
    parser.add_argument("--flat-refine-release-gate-margin", type=float, default=TASK_CFG.flat_refine_release_gate_margin)
    parser.add_argument(
        "--log-mujoco-diagnostics",
        action=argparse.BooleanOptionalAction,
        default=TASK_CFG.log_mujoco_diagnostics,
        help="Write simulator pose/velocity diagnostics to jsonl. Default false for audio-only training.",
    )
    parser.add_argument("--mujoco-flat-credit-sample-n", type=int, default=TASK_CFG.mujoco_flat_credit_sample_n)
    parser.add_argument("--mujoco-flat-credit-penalty", type=float, default=TASK_CFG.mujoco_flat_credit_penalty)
    parser.add_argument(
        "--mujoco-flat-credit-success-reward",
        type=float,
        default=TASK_CFG.mujoco_flat_credit_success_reward,
    )
    parser.add_argument(
        "--mujoco-flat-credit-pose-weight",
        type=float,
        default=TASK_CFG.mujoco_flat_credit_pose_weight,
        help="How much release-tilt credit is weighted by commanded roll/pitch pose in the terminal window.",
    )
    parser.add_argument("--mujoco-flat-credit-near-deg", type=float, default=TASK_CFG.mujoco_flat_credit_near_deg)
    parser.add_argument(
        "--mujoco-flat-credit-near-reward",
        type=float,
        default=TASK_CFG.mujoco_flat_credit_near_reward,
    )
    parser.add_argument(
        "--mujoco-flat-credit-near-penalty-scale",
        type=float,
        default=TASK_CFG.mujoco_flat_credit_near_penalty_scale,
    )
    parser.add_argument(
        "--contact-guided-placement",
        action=argparse.BooleanOptionalAction,
        default=TASK_CFG.contact_guided_placement,
        help="Require low-force table touchdown before release; uses contact force/action shaping, not height/tilt/event-count targets.",
    )
    parser.add_argument("--pre-contact-descent-reward", type=float, default=TASK_CFG.pre_contact_descent_reward)
    parser.add_argument("--pre-contact-release-penalty", type=float, default=TASK_CFG.pre_contact_release_penalty)
    parser.add_argument("--gentle-contact-hold-reward", type=float, default=TASK_CFG.gentle_contact_hold_reward)
    parser.add_argument("--gentle-contact-release-reward", type=float, default=TASK_CFG.gentle_contact_release_reward)
    parser.add_argument("--contact-force-penalty", type=float, default=TASK_CFG.contact_force_penalty)
    parser.add_argument(
        "--mujoco-gentle-stable-reward",
        action=argparse.BooleanOptionalAction,
        default=TASK_CFG.mujoco_gentle_stable_reward,
        help="Optional privileged-physics baseline: use MuJoCo drop/tilt/slip terminal labels instead of ReCAudio.",
    )
    parser.add_argument("--mujoco-gentle-drop-mm", type=float, default=TASK_CFG.mujoco_gentle_drop_mm)
    parser.add_argument(
        "--mujoco-stable-release-tilt-deg",
        type=float,
        default=TASK_CFG.mujoco_stable_release_tilt_deg,
    )
    parser.add_argument(
        "--mujoco-stable-final-tilt-deg",
        type=float,
        default=TASK_CFG.mujoco_stable_final_tilt_deg,
    )
    parser.add_argument("--mujoco-stable-slip-mm", type=float, default=TASK_CFG.mujoco_stable_slip_mm)
    parser.add_argument("--mujoco-reward-invalid", type=float, default=TASK_CFG.mujoco_reward_invalid)
    parser.add_argument("--mujoco-reward-released-base", type=float, default=TASK_CFG.mujoco_reward_released_base)
    parser.add_argument("--mujoco-reward-gentle-base", type=float, default=TASK_CFG.mujoco_reward_gentle_base)
    parser.add_argument("--mujoco-reward-success-base", type=float, default=TASK_CFG.mujoco_reward_success_base)
    parser.add_argument("--mujoco-reward-drop-weight", type=float, default=TASK_CFG.mujoco_reward_drop_weight)
    parser.add_argument("--mujoco-reward-tilt-weight", type=float, default=TASK_CFG.mujoco_reward_tilt_weight)
    parser.add_argument("--mujoco-reward-slip-weight", type=float, default=TASK_CFG.mujoco_reward_slip_weight)
    parser.add_argument("--mujoco-reward-motion-weight", type=float, default=TASK_CFG.mujoco_reward_motion_weight)
    parser.add_argument("--audio-loud-failure-repeat", type=int, default=SAC_CFG.audio_loud_failure_repeat)
    parser.add_argument(
        "--audio-multi-event-failure-repeat",
        type=int,
        default=SAC_CFG.audio_multi_event_failure_repeat,
    )
    parser.add_argument("--audio-anti-release-sample-n", type=int, default=SAC_CFG.audio_anti_release_sample_n)
    parser.add_argument(
        "--height-curriculum",
        action=argparse.BooleanOptionalAction,
        default=getattr(SAC_CFG, "height_curriculum", True),
        help="Policy-only reset-height curriculum. The policy still controls descent, tilt, and release.",
    )
    parser.add_argument(
        "--height-curriculum-heights",
        type=str,
        default=getattr(SAC_CFG, "height_curriculum_heights", "0.115,0.12"),
        help="Comma-separated TCP start heights above the table in meters.",
    )
    parser.add_argument(
        "--height-curriculum-stage-episodes",
        type=int,
        default=getattr(SAC_CFG, "height_curriculum_stage_episodes", 1000),
        help="Fallback number of episodes per height curriculum stage when adaptive curriculum is disabled.",
    )
    parser.add_argument(
        "--height-curriculum-adaptive",
        action=argparse.BooleanOptionalAction,
        default=getattr(SAC_CFG, "height_curriculum_adaptive", True),
        help="Advance reset-height curriculum only after recent ReCAudio success clears the threshold.",
    )
    parser.add_argument(
        "--height-curriculum-success-window",
        type=int,
        default=getattr(SAC_CFG, "height_curriculum_success_window", 400),
    )
    parser.add_argument(
        "--height-curriculum-success-threshold",
        type=float,
        default=getattr(SAC_CFG, "height_curriculum_success_threshold", 0.60),
    )
    parser.add_argument(
        "--height-curriculum-min-stage-episodes",
        type=int,
        default=getattr(SAC_CFG, "height_curriculum_min_stage_episodes", 400),
    )
    parser.add_argument(
        "--height-curriculum-rehearsal-fraction",
        type=float,
        default=getattr(SAC_CFG, "height_curriculum_rehearsal_fraction", 0.25),
    )
    parser.add_argument("--her-k", type=int, default=SAC_CFG.her_k)
    parser.add_argument("--her-terminal-window", type=int, default=SAC_CFG.her_terminal_window)
    parser.add_argument(
        "--success-replay-repeat",
        type=int,
        default=SAC_CFG.success_replay_repeat,
        help="Replay insertion multiplier for ReCAudio-confirmed G5 trajectories. This repeats RL samples, not BC targets.",
    )
    parser.add_argument("--flat-refine-replay-retain-recent", type=int, default=SAC_CFG.flat_refine_replay_retain_recent)
    parser.add_argument("--flat-refine-success-replay-repeat", type=int, default=SAC_CFG.flat_refine_success_replay_repeat)
    parser.add_argument("--flat-refine-her-k", type=int, default=SAC_CFG.flat_refine_her_k)
    parser.add_argument(
        "--flat-refine-success-sample-fraction",
        type=float,
        default=SAC_CFG.flat_refine_success_sample_fraction,
    )
    parser.add_argument(
        "--flat-refine-near-flat-replay-repeat",
        type=int,
        default=SAC_CFG.flat_refine_near_flat_replay_repeat,
    )
    parser.add_argument(
        "--flat-refine-near-flat-deg",
        type=float,
        default=SAC_CFG.flat_refine_near_flat_deg,
    )
    parser.add_argument("--cem-refine-enable", action=argparse.BooleanOptionalAction, default=SAC_CFG.cem_refine_enable)
    parser.add_argument("--cem-refine-after-best", action=argparse.BooleanOptionalAction, default=SAC_CFG.cem_refine_after_best)
    parser.add_argument("--gentle-cem-enable", action=argparse.BooleanOptionalAction, default=SAC_CFG.gentle_cem_enable)
    parser.add_argument("--gentle-cem-update-every", type=int, default=SAC_CFG.gentle_cem_update_every)
    parser.add_argument("--gentle-cem-elite-frac", type=float, default=SAC_CFG.gentle_cem_elite_frac)
    parser.add_argument("--gentle-cem-init-std", type=float, default=SAC_CFG.gentle_cem_init_std)
    parser.add_argument("--gentle-cem-min-std", type=float, default=SAC_CFG.gentle_cem_min_std)
    parser.add_argument("--gentle-cem-max-std", type=float, default=SAC_CFG.gentle_cem_max_std)
    parser.add_argument("--gentle-cem-max-residual", type=float, default=SAC_CFG.gentle_cem_max_residual)
    parser.add_argument("--gentle-cem-smoothing", type=float, default=SAC_CFG.gentle_cem_smoothing)
    parser.add_argument("--gentle-cem-bad-penalty", type=float, default=SAC_CFG.gentle_cem_bad_penalty)
    parser.add_argument("--gentle-cem-archive-size", type=int, default=SAC_CFG.gentle_cem_archive_size)
    parser.add_argument("--gentle-cem-global-sample-prob", type=float, default=SAC_CFG.gentle_cem_global_sample_prob)
    parser.add_argument("--gentle-cem-archive-sample-prob", type=float, default=SAC_CFG.gentle_cem_archive_sample_prob)
    parser.add_argument("--gentle-cem-archive-local-std", type=float, default=SAC_CFG.gentle_cem_archive_local_std)
    parser.add_argument("--gentle-cem-best-jump-improve-db", type=float, default=SAC_CFG.gentle_cem_best_jump_improve_db)
    parser.add_argument("--gentle-cem-best-jump-improve-score", type=float, default=SAC_CFG.gentle_cem_best_jump_improve_score)
    parser.add_argument("--gentle-cem-gentle-db-threshold", type=float, default=SAC_CFG.gentle_cem_gentle_db_threshold)
    parser.add_argument("--gentle-cem-gentle-bonus", type=float, default=SAC_CFG.gentle_cem_gentle_bonus)
    parser.add_argument("--gentle-cem-target-drop-height-mm", type=float, default=SAC_CFG.gentle_cem_target_drop_height_mm)
    parser.add_argument("--gentle-cem-min-valid-drop-height-mm", type=float, default=SAC_CFG.gentle_cem_min_valid_drop_height_mm)
    parser.add_argument("--gentle-cem-low-drop-lock-mm", type=float, default=SAC_CFG.gentle_cem_low_drop_lock_mm)
    parser.add_argument("--gentle-cem-near-low-drop-lock-mm", type=float, default=SAC_CFG.gentle_cem_near_low_drop_lock_mm)
    parser.add_argument("--gentle-cem-low-drop-bonus", type=float, default=SAC_CFG.gentle_cem_low_drop_bonus)
    parser.add_argument("--gentle-cem-drop-penalty-per-mm", type=float, default=SAC_CFG.gentle_cem_drop_penalty_per_mm)
    parser.add_argument("--gentle-cem-best-local-sample-prob", type=float, default=SAC_CFG.gentle_cem_best_local_sample_prob)
    parser.add_argument("--gentle-cem-best-local-std", type=float, default=SAC_CFG.gentle_cem_best_local_std)
    parser.add_argument("--gentle-cem-hard-lock-sample-prob", type=float, default=SAC_CFG.gentle_cem_hard_lock_sample_prob)
    parser.add_argument("--gentle-cem-hard-lock-std", type=float, default=SAC_CFG.gentle_cem_hard_lock_std)
    parser.add_argument("--gentle-cem-hard-lock-episodes", type=int, default=SAC_CFG.gentle_cem_hard_lock_episodes)
    parser.add_argument("--gentle-cem-lock-std", type=float, default=SAC_CFG.gentle_cem_lock_std)
    parser.add_argument("--gentle-cem-deactivate-gentle-rate", type=float, default=SAC_CFG.gentle_cem_deactivate_gentle_rate)
    parser.add_argument("--gentle-cem-deactivate-low-drop-rate", type=float, default=SAC_CFG.gentle_cem_deactivate_low_drop_rate)
    parser.add_argument("--gentle-cem-deactivate-max-drop-height-mm", type=float, default=SAC_CFG.gentle_cem_deactivate_max_drop_height_mm)
    parser.add_argument("--gentle-cem-deactivate-window", type=int, default=SAC_CFG.gentle_cem_deactivate_window)
    parser.add_argument("--stable-cem-enable", action=argparse.BooleanOptionalAction, default=SAC_CFG.stable_cem_enable)
    parser.add_argument("--stable-cem-start-after-flat-lock", action=argparse.BooleanOptionalAction, default=SAC_CFG.stable_cem_start_after_flat_lock)
    parser.add_argument("--stable-cem-init-std", type=float, default=SAC_CFG.stable_cem_init_std)
    parser.add_argument("--stable-cem-min-std", type=float, default=SAC_CFG.stable_cem_min_std)
    parser.add_argument("--stable-cem-max-std", type=float, default=SAC_CFG.stable_cem_max_std)
    parser.add_argument("--stable-cem-max-residual", type=float, default=SAC_CFG.stable_cem_max_residual)
    parser.add_argument("--stable-cem-global-sample-prob", type=float, default=SAC_CFG.stable_cem_global_sample_prob)
    parser.add_argument("--stable-cem-archive-sample-prob", type=float, default=SAC_CFG.stable_cem_archive_sample_prob)
    parser.add_argument("--stable-cem-archive-local-std", type=float, default=SAC_CFG.stable_cem_archive_local_std)
    parser.add_argument("--stable-cem-prelock-global-sample-prob", type=float, default=SAC_CFG.stable_cem_prelock_global_sample_prob)
    parser.add_argument("--stable-cem-prelock-best-local-sample-prob", type=float, default=SAC_CFG.stable_cem_prelock_best_local_sample_prob)
    parser.add_argument("--stable-cem-prelock-best-local-std", type=float, default=SAC_CFG.stable_cem_prelock_best_local_std)
    parser.add_argument("--stable-cem-prelock-jump-std", type=float, default=SAC_CFG.stable_cem_prelock_jump_std)
    parser.add_argument("--stable-cem-prelock-anchor-pull", type=float, default=SAC_CFG.stable_cem_prelock_anchor_pull)
    parser.add_argument("--stable-cem-best-local-sample-prob", type=float, default=SAC_CFG.stable_cem_best_local_sample_prob)
    parser.add_argument("--stable-cem-best-local-std", type=float, default=SAC_CFG.stable_cem_best_local_std)
    parser.add_argument("--stable-cem-best-jump-std", type=float, default=SAC_CFG.stable_cem_best_jump_std)
    parser.add_argument("--stable-cem-best-anchor-pull", type=float, default=SAC_CFG.stable_cem_best_anchor_pull)
    parser.add_argument("--stable-cem-hard-lock-after-best", action=argparse.BooleanOptionalAction, default=SAC_CFG.stable_cem_hard_lock_after_best)
    parser.add_argument("--stable-cem-hard-lock-std", type=float, default=SAC_CFG.stable_cem_hard_lock_std)
    parser.add_argument("--stable-cem-hard-lock-confirm-n", type=int, default=SAC_CFG.stable_cem_hard_lock_confirm_n)
    parser.add_argument(
        "--stable-cem-hard-lock-confirm-success-n",
        type=int,
        default=SAC_CFG.stable_cem_hard_lock_confirm_success_n,
    )
    parser.add_argument("--stable-cem-hard-lock-confirm-dist", type=float, default=SAC_CFG.stable_cem_hard_lock_confirm_dist)
    parser.add_argument("--stable-cem-hard-unlock-window", type=int, default=SAC_CFG.stable_cem_hard_unlock_window)
    parser.add_argument("--stable-cem-hard-unlock-bad-n", type=int, default=SAC_CFG.stable_cem_hard_unlock_bad_n)
    parser.add_argument("--stable-cem-hard-unlock-std", type=float, default=SAC_CFG.stable_cem_hard_unlock_std)
    parser.add_argument("--stable-cem-best-jump-improve-score", type=float, default=SAC_CFG.stable_cem_best_jump_improve_score)
    parser.add_argument("--stable-cem-initial-accept-score", type=float, default=SAC_CFG.stable_cem_initial_accept_score)
    parser.add_argument("--stable-cem-best-accept-score", type=float, default=SAC_CFG.stable_cem_best_accept_score)
    parser.add_argument("--stable-cem-update-every", type=int, default=SAC_CFG.stable_cem_update_every)
    parser.add_argument("--stable-cem-audio-weight", type=float, default=SAC_CFG.stable_cem_audio_weight)
    parser.add_argument("--stable-cem-stable-weight", type=float, default=SAC_CFG.stable_cem_stable_weight)
    parser.add_argument("--stable-cem-angvel-weight", type=float, default=SAC_CFG.stable_cem_angvel_weight)
    parser.add_argument("--stable-cem-slip-weight", type=float, default=SAC_CFG.stable_cem_slip_weight)
    parser.add_argument("--stable-cem-bounce-weight", type=float, default=SAC_CFG.stable_cem_bounce_weight)
    parser.add_argument("--stable-cem-contact-weight", type=float, default=SAC_CFG.stable_cem_contact_weight)
    parser.add_argument("--stable-cem-late-energy-weight", type=float, default=SAC_CFG.stable_cem_late_energy_weight)
    parser.add_argument("--stable-cem-secondary-peak-weight", type=float, default=SAC_CFG.stable_cem_secondary_peak_weight)
    parser.add_argument("--stable-cem-score-version", type=int, default=SAC_CFG.stable_cem_score_version)
    parser.add_argument(
        "--mujoco-height-lock-max-release-tilt-deg",
        type=float,
        default=SAC_CFG.mujoco_height_lock_max_release_tilt_deg,
    )
    parser.add_argument(
        "--mujoco-height-lock-max-final-tilt-deg",
        type=float,
        default=SAC_CFG.mujoco_height_lock_max_final_tilt_deg,
    )
    parser.add_argument("--mujoco-height-lock-max-slip-mm", type=float, default=SAC_CFG.mujoco_height_lock_max_slip_mm)
    parser.add_argument("--cem-refine-update-every", type=int, default=SAC_CFG.cem_refine_update_every)
    parser.add_argument("--cem-refine-elite-frac", type=float, default=SAC_CFG.cem_refine_elite_frac)
    parser.add_argument("--cem-refine-init-std", type=float, default=SAC_CFG.cem_refine_init_std)
    parser.add_argument("--cem-refine-min-std", type=float, default=SAC_CFG.cem_refine_min_std)
    parser.add_argument("--cem-refine-max-std", type=float, default=SAC_CFG.cem_refine_max_std)
    parser.add_argument("--cem-refine-max-residual", type=float, default=SAC_CFG.cem_refine_max_residual)
    parser.add_argument("--cem-refine-smoothing", type=float, default=SAC_CFG.cem_refine_smoothing)
    parser.add_argument("--cem-refine-tilt-weight", type=float, default=SAC_CFG.cem_refine_tilt_weight)
    parser.add_argument("--cem-refine-angvel-weight", type=float, default=SAC_CFG.cem_refine_angvel_weight)
    parser.add_argument("--cem-refine-slip-weight", type=float, default=SAC_CFG.cem_refine_slip_weight)
    parser.add_argument("--cem-refine-bad-penalty", type=float, default=SAC_CFG.cem_refine_bad_penalty)
    parser.add_argument("--cem-refine-archive-size", type=int, default=SAC_CFG.cem_refine_archive_size)
    parser.add_argument(
        "--cem-refine-archive-sample-frac",
        type=float,
        default=SAC_CFG.cem_refine_archive_sample_frac,
    )
    parser.add_argument(
        "--cem-refine-archive-tilt-margin-deg",
        type=float,
        default=SAC_CFG.cem_refine_archive_tilt_margin_deg,
    )
    parser.add_argument(
        "--cem-refine-bad-window-tilt-deg",
        type=float,
        default=SAC_CFG.cem_refine_bad_window_tilt_deg,
    )
    parser.add_argument("--cem-refine-archive-pull", type=float, default=SAC_CFG.cem_refine_archive_pull)
    parser.add_argument(
        "--cem-refine-archive-sample-prob",
        type=float,
        default=SAC_CFG.cem_refine_archive_sample_prob,
    )
    parser.add_argument("--cem-refine-archive-local-std", type=float, default=SAC_CFG.cem_refine_archive_local_std)
    parser.add_argument(
        "--cem-refine-archive-local-std-min",
        type=float,
        default=SAC_CFG.cem_refine_archive_local_std_min,
    )
    parser.add_argument("--cem-refine-target-tilt-deg", type=float, default=SAC_CFG.cem_refine_target_tilt_deg)
    parser.add_argument("--cem-refine-stall-window", type=int, default=SAC_CFG.cem_refine_stall_window)
    parser.add_argument("--cem-refine-stall-improve-deg", type=float, default=SAC_CFG.cem_refine_stall_improve_deg)
    parser.add_argument("--cem-refine-stall-std-boost", type=float, default=SAC_CFG.cem_refine_stall_std_boost)
    parser.add_argument("--cem-refine-global-sample-prob", type=float, default=SAC_CFG.cem_refine_global_sample_prob)
    parser.add_argument(
        "--cem-refine-best-jump-improve-deg",
        type=float,
        default=SAC_CFG.cem_refine_best_jump_improve_deg,
    )
    parser.add_argument("--cem-refine-best-jump-std", type=float, default=SAC_CFG.cem_refine_best_jump_std)
    parser.add_argument("--cem-refine-lock-tilt-deg", type=float, default=SAC_CFG.cem_refine_lock_tilt_deg)
    parser.add_argument("--cem-refine-locked-max-std", type=float, default=SAC_CFG.cem_refine_locked_max_std)
    parser.add_argument(
        "--cem-refine-use-frozen-baseline",
        action=argparse.BooleanOptionalAction,
        default=SAC_CFG.cem_refine_use_frozen_baseline,
        help="Evaluate CEM roll/pitch residuals on the frozen best actor so residual meaning does not drift.",
    )
    parser.add_argument("--cem-refine-reset-on-best", action=argparse.BooleanOptionalAction, default=SAC_CFG.cem_refine_reset_on_best)
    parser.add_argument(
        "--flat-refine-absolute-tool-tilt",
        action=argparse.BooleanOptionalAction,
        default=SAC_CFG.flat_refine_absolute_tool_tilt,
        help=(
            "During post-best flat CEM, interpret roll/pitch actions as an episode-level "
            "target tool pose instead of per-step angular increments."
        ),
    )
    parser.add_argument(
        "--flat-refine-absolute-tool-tilt-max-deg",
        type=float,
        default=SAC_CFG.flat_refine_absolute_tool_tilt_max_deg,
    )
    parser.add_argument(
        "--flat-cem-use-mujoco-release-tilt",
        action=argparse.BooleanOptionalAction,
        default=SAC_CFG.flat_cem_use_mujoco_release_tilt,
    )
    parser.add_argument("--flat-cem-event-weight", type=float, default=SAC_CFG.flat_cem_event_weight)
    parser.add_argument("--flat-cem-ring-weight", type=float, default=SAC_CFG.flat_cem_ring_weight)
    parser.add_argument("--flat-cem-late-energy-weight", type=float, default=SAC_CFG.flat_cem_late_energy_weight)
    parser.add_argument("--flat-cem-secondary-peak-weight", type=float, default=SAC_CFG.flat_cem_secondary_peak_weight)
    parser.add_argument("--flat-cem-decay-weight", type=float, default=SAC_CFG.flat_cem_decay_weight)
    parser.add_argument("--flat-cem-settle-weight", type=float, default=SAC_CFG.flat_cem_settle_weight)
    parser.add_argument("--flat-cem-post-contact-weight", type=float, default=SAC_CFG.flat_cem_post_contact_weight)
    parser.add_argument("--flat-cem-angvel-weight", type=float, default=SAC_CFG.flat_cem_angvel_weight)
    parser.add_argument("--flat-cem-slip-weight", type=float, default=SAC_CFG.flat_cem_slip_weight)
    parser.add_argument("--flat-cem-bounce-weight", type=float, default=SAC_CFG.flat_cem_bounce_weight)
    parser.add_argument("--flat-cem-score-epsilon", type=float, default=SAC_CFG.flat_cem_score_epsilon)
    parser.add_argument("--flat-cem-score-version", type=int, default=SAC_CFG.flat_cem_score_version)
    parser.add_argument("--flat-cem-best-confirm-n", type=int, default=SAC_CFG.flat_cem_best_confirm_n)
    parser.add_argument(
        "--flat-cem-best-confirm-residual-dist",
        type=float,
        default=SAC_CFG.flat_cem_best_confirm_residual_dist,
    )
    parser.add_argument(
        "--flat-cem-best-confirm-score-gap",
        type=float,
        default=SAC_CFG.flat_cem_best_confirm_score_gap,
    )
    parser.add_argument("--flat-cem-release-tilt-bad-deg", type=float, default=SAC_CFG.flat_cem_release_tilt_bad_deg)
    parser.add_argument("--flat-cem-release-angvel-max", type=float, default=SAC_CFG.flat_cem_release_angvel_max)
    parser.add_argument("--flat-cem-slip-max", type=float, default=SAC_CFG.flat_cem_slip_max)
    parser.add_argument("--flat-cem-target-score", type=float, default=SAC_CFG.flat_cem_target_score)
    parser.add_argument("--flat-cem-lock-score", type=float, default=SAC_CFG.flat_cem_lock_score)
    parser.add_argument("--flat-cem-bad-window-score", type=float, default=SAC_CFG.flat_cem_bad_window_score)
    parser.add_argument(
        "--flat-cem-best-jump-improve-score",
        type=float,
        default=SAC_CFG.flat_cem_best_jump_improve_score,
    )
    parser.add_argument("--flat-refine-train-release-gate", action=argparse.BooleanOptionalAction, default=SAC_CFG.flat_refine_train_release_gate)
    parser.add_argument("--audio-best-window", type=int, default=SAC_CFG.audio_best_window)
    parser.add_argument("--audio-best-min-labels", type=int, default=SAC_CFG.audio_best_min_labels)
    parser.add_argument("--audio-best-min-g5-rate", type=float, default=SAC_CFG.audio_best_min_g5_rate)
    parser.add_argument("--audio-best-min-delta", type=float, default=SAC_CFG.audio_best_min_delta)
    parser.add_argument(
        "--audio-best-min-low-drop-count",
        type=int,
        default=SAC_CFG.audio_best_min_low_drop_count,
        help="Enter flat refinement when this many recent audio-labeled releases have drop_height_mm below the threshold.",
    )
    parser.add_argument(
        "--audio-best-max-drop-height-mm",
        type=float,
        default=SAC_CFG.audio_best_max_drop_height_mm,
        help="Low placement threshold used only for height-best/flat-refine entry.",
    )
    parser.add_argument("--audio-best-max-impact-db", type=float, default=SAC_CFG.audio_best_max_impact_db)
    parser.add_argument(
        "--audio-best-single-good-lock-enable",
        action=argparse.BooleanOptionalAction,
        default=SAC_CFG.audio_best_single_good_lock_enable,
        help="Immediately enter flat refinement after one credible quiet low-drop gentle placement.",
    )
    parser.add_argument(
        "--audio-best-single-good-max-drop-height-mm",
        type=float,
        default=SAC_CFG.audio_best_single_good_max_drop_height_mm,
    )
    parser.add_argument(
        "--audio-best-single-good-max-impact-db",
        type=float,
        default=SAC_CFG.audio_best_single_good_max_impact_db,
    )
    parser.add_argument("--audio-collapse-warn-drop", type=float, default=SAC_CFG.audio_collapse_warn_drop)
    parser.add_argument("--audio-collapse-warn-cooldown", type=int, default=SAC_CFG.audio_collapse_warn_cooldown)
    parser.add_argument(
        "--audio-collapse-recovery-max-count",
        type=int,
        default=SAC_CFG.audio_collapse_recovery_max_count,
    )
    parser.add_argument("--audio-refine-collapse-window", type=int, default=SAC_CFG.audio_refine_collapse_window)
    parser.add_argument(
        "--audio-refine-collapse-min-labels",
        type=int,
        default=SAC_CFG.audio_refine_collapse_min_labels,
    )
    parser.add_argument(
        "--audio-refine-collapse-g5-rate",
        type=float,
        default=SAC_CFG.audio_refine_collapse_g5_rate,
    )
    parser.add_argument(
        "--audio-refine-collapse-gentle-rate",
        type=float,
        default=SAC_CFG.audio_refine_collapse_gentle_rate,
    )
    parser.add_argument(
        "--audio-refine-collapse-grace-labels",
        type=int,
        default=SAC_CFG.audio_refine_collapse_grace_labels,
    )
    parser.add_argument(
        "--audio-refine-collapse-cooldown",
        type=int,
        default=SAC_CFG.audio_refine_collapse_cooldown,
    )
    parser.add_argument("--audio-collapse-g0-rate", type=float, default=SAC_CFG.audio_collapse_g0_rate)
    parser.add_argument("--audio-collapse-g0-min-labels", type=int, default=SAC_CFG.audio_collapse_g0_min_labels)
    parser.add_argument(
        "--audio-best-refine-actor-lr-factor",
        type=float,
        default=SAC_CFG.audio_best_refine_actor_lr_factor,
    )
    parser.add_argument(
        "--audio-best-refine-min-actor-lr",
        type=float,
        default=SAC_CFG.audio_best_refine_min_actor_lr,
    )
    parser.add_argument(
        "--audio-best-save-buffer",
        action=argparse.BooleanOptionalAction,
        default=SAC_CFG.audio_best_save_buffer,
    )
    parser.add_argument(
        "--audio-collapse-restore-buffer",
        action=argparse.BooleanOptionalAction,
        default=SAC_CFG.audio_collapse_restore_buffer,
    )
    parser.add_argument(
        "--audio-stop-on-g5",
        action=argparse.BooleanOptionalAction,
        default=SAC_CFG.audio_stop_on_g5,
        help="Stop training once the recent ReCAudio gate window reaches the requested G5 count.",
    )
    parser.add_argument("--audio-stop-min-episode", type=int, default=SAC_CFG.audio_stop_min_episode)
    parser.add_argument("--audio-stop-window", type=int, default=SAC_CFG.audio_stop_window)
    parser.add_argument("--audio-stop-min-labels", type=int, default=SAC_CFG.audio_stop_min_labels)
    parser.add_argument("--audio-stop-min-g5-count", type=int, default=SAC_CFG.audio_stop_min_g5_count)
    parser.add_argument("--audio-stop-min-refine-labels", type=int, default=SAC_CFG.audio_stop_min_refine_labels)
    parser.add_argument("--audio-stop-max-tilt-deg", type=float, default=SAC_CFG.audio_stop_max_tilt_deg)
    parser.add_argument("--audio-stop-max-flat-audio-score", type=float, default=SAC_CFG.audio_stop_max_flat_audio_score)
    parser.add_argument("--audio-stop-max-impact-db", type=float, default=SAC_CFG.audio_stop_max_impact_db)
    parser.add_argument("--audio-stop-max-drop-height-mm", type=float, default=SAC_CFG.audio_stop_max_drop_height_mm)
    parser.add_argument("--audio-stop-checkpoint-name", type=str, default=SAC_CFG.audio_stop_checkpoint_name)
    parser.add_argument("--bc-loss-weight", type=float, default=SAC_CFG.bc_loss_weight)
    parser.add_argument("--bc-dim-weights", type=str, default=getattr(SAC_CFG, "bc_dim_weights", "1.0,1.0,1.0,1.0"))
    parser.add_argument("--success-sample-fraction", type=float, default=getattr(SAC_CFG, "success_sample_fraction", 0.25))
    parser.add_argument("--bc-sample-fraction", type=float, default=getattr(SAC_CFG, "bc_sample_fraction", 0.35))
    parser.add_argument("--audio-dropout-fraction", type=float, default=getattr(SAC_CFG, "audio_dropout_fraction", 0.35))
    parser.add_argument(
        "--bc-zero-audio-loss-weight",
        type=float,
        default=getattr(SAC_CFG, "bc_zero_audio_loss_weight", 1.0),
    )
    parser.add_argument("--actor-distill-weight", type=float, default=getattr(SAC_CFG, "actor_distill_weight", 0.0))
    parser.add_argument("--alpha-warmup-episodes", type=int, default=getattr(SAC_CFG, "alpha_warmup_episodes", 500))
    parser.add_argument(
        "--provisional-replay",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Insert released trajectories into replay before ReCAudio finishes. Disabled by default for strict audio-reward training.",
    )
    parser.add_argument("--scripted-mix-start", type=float, default=SAC_CFG.scripted_mix_start)
    parser.add_argument("--scripted-mix-final", type=float, default=SAC_CFG.scripted_mix_final)
    parser.add_argument(
        "--scripted-mix-decay-episodes",
        type=int,
        default=SAC_CFG.scripted_mix_decay_episodes,
    )
    parser.add_argument(
        "--audio-reward",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use ReCAudio audio analysis for the terminal reward.",
    )
    parser.add_argument(
        "--paper-audio-reward",
        action=argparse.BooleanOptionalAction,
        default=TASK_CFG.use_paper_audio_reward,
        help="Use the additive Sound2Place terminal reward instead of the legacy gate reward.",
    )
    parser.add_argument(
        "--paper-g2s-curriculum",
        action=argparse.BooleanOptionalAction,
        default=TASK_CFG.paper_g2s_curriculum,
        help="Use the paper's restricted-to-full action curriculum and 18/20 transition rule.",
    )
    parser.add_argument("--audio-camera", type=str, default="third_person")
    parser.add_argument(
        "--recaudio-device", "--mmaudio-device",
        dest="mmaudio_device",
        type=str,
        default=os.environ.get("RECAUDIO_CUDA_DEVICE", os.environ.get("MMAUDIO_CUDA_DEVICE", "0")),
    )
    parser.add_argument(
        "--recaudio-devices", "--mmaudio-devices",
        dest="mmaudio_devices",
        type=str,
        default=os.environ.get("RECAUDIO_CUDA_DEVICES", os.environ.get("MMAUDIO_CUDA_DEVICES", "auto")),
    )
    parser.add_argument(
        "--audio-persistent-worker",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep one ReCAudio worker alive across audio batches to avoid reloading weights every batch.",
    )
    parser.add_argument(
        "--recaudio-checkpoint", "--mmaudio-checkpoint",
        dest="mmaudio_checkpoint",
        type=str,
        default=TASK_CFG.mmaudio_checkpoint,
    )
    parser.add_argument("--recaudio-elc-checkpoint", type=str, default=TASK_CFG.recaudio_elc_checkpoint)
    parser.add_argument(
        "--recaudio-model", "--mmaudio-model",
        dest="mmaudio_model",
        type=str,
        default=TASK_CFG.mmaudio_model,
    )
    parser.add_argument(
        "--recaudio-prompt", "--mmaudio-prompt",
        dest="mmaudio_prompt",
        type=str,
        default=TASK_CFG.mmaudio_prompt,
    )
    parser.add_argument(
        "--recaudio-cfg-strength", "--mmaudio-cfg-strength",
        dest="mmaudio_cfg_strength",
        type=float,
        default=TASK_CFG.mmaudio_cfg_strength,
    )
    parser.add_argument(
        "--recaudio-num-steps", "--mmaudio-num-steps",
        dest="mmaudio_num_steps",
        type=int,
        default=TASK_CFG.mmaudio_num_steps,
    )
    parser.add_argument(
        "--recaudio-use-real-video-features", "--mmaudio-use-real-video-features",
        dest="mmaudio_use_real_video_features",
        action=argparse.BooleanOptionalAction,
        default=TASK_CFG.mmaudio_use_real_video_features,
    )
    parser.add_argument("--keep-audio-artifacts", action="store_true")
    parser.add_argument("--audio-reward-scale", type=float, default=TASK_CFG.audio_reward_scale)
    parser.add_argument("--audio-gentle-db", type=float, default=TASK_CFG.audio_gentle_db)
    parser.add_argument("--audio-hard-db", type=float, default=TASK_CFG.audio_hard_db)
    parser.add_argument("--audio-min-valid-impact-db", type=float, default=TASK_CFG.audio_min_valid_impact_db)
    parser.add_argument("--audio-tail-quiet-db", type=float, default=TASK_CFG.audio_tail_quiet_db)
    parser.add_argument("--audio-tail-loud-db", type=float, default=TASK_CFG.audio_tail_loud_db)
    parser.add_argument("--audio-event-floor-db", type=float, default=TASK_CFG.audio_event_floor_db)
    parser.add_argument("--audio-event-rel-db", type=float, default=TASK_CFG.audio_event_rel_db)
    parser.add_argument(
        "--audio-event-min-separation-sec",
        type=float,
        default=TASK_CFG.audio_event_min_separation_sec,
    )
    parser.add_argument("--audio-loudness-window-sec", type=float, default=TASK_CFG.audio_loudness_window_sec)
    parser.add_argument("--audio-tail-offset-sec", type=float, default=TASK_CFG.audio_tail_offset_sec)
    parser.add_argument("--audio-tail-window-sec", type=float, default=TASK_CFG.audio_tail_window_sec)
    parser.add_argument("--audio-stability-reward", type=float, default=TASK_CFG.audio_stability_reward)
    parser.add_argument("--audio-flatness-reward", type=float, default=None)
    parser.add_argument("--audio-gentleness-reward", type=float, default=TASK_CFG.audio_gentleness_reward)
    parser.add_argument("--audio-contact-reward", type=float, default=TASK_CFG.audio_contact_reward)
    parser.add_argument("--audio-hard-penalty", type=float, default=TASK_CFG.audio_hard_penalty)
    parser.add_argument("--audio-count-decay", type=float, default=TASK_CFG.audio_count_decay)
    parser.add_argument("--audio-extra-event-penalty", type=float, default=TASK_CFG.audio_extra_event_penalty)
    parser.add_argument("--audio-silence-penalty", type=float, default=TASK_CFG.audio_silence_penalty)
    parser.add_argument(
        "--gate-gentle-loudness-min",
        type=float,
        default=TASK_CFG.gate_gentle_loudness_min,
        help="Minimum normalized impact loudness score for G2+ gentle pass; 0.50 is about impact_db <= -14.5 dB with the default dB anchors.",
    )
    parser.add_argument("--gate-no-release-penalty", type=float, default=TASK_CFG.gate_no_release_penalty)
    parser.add_argument("--gate-timeout-penalty", type=float, default=TASK_CFG.gate_timeout_penalty)
    parser.add_argument("--gate-max-release-time-s", type=float, default=TASK_CFG.gate_max_release_time_s)
    parser.add_argument("--gate-late-release-penalty", type=float, default=TASK_CFG.gate_late_release_penalty)
    parser.add_argument(
        "--gate-g5-refine",
        action=argparse.BooleanOptionalAction,
        default=TASK_CFG.gate_g5_refine,
        help="Fine-tune already high-G5 checkpoints by spreading G5 reward over success-zone loudness.",
    )
    parser.add_argument(
        "--gate-g5-auto-refine",
        action=argparse.BooleanOptionalAction,
        default=TASK_CFG.gate_g5_auto_refine,
        help="Automatically enable G5 refine after the recent ReCAudio G5 rate clears the threshold.",
    )
    parser.add_argument(
        "--gate-g5-auto-refine-window",
        type=int,
        default=TASK_CFG.gate_g5_auto_refine_window,
    )
    parser.add_argument(
        "--gate-g5-auto-refine-threshold",
        type=float,
        default=TASK_CFG.gate_g5_auto_refine_threshold,
    )
    parser.add_argument("--gate-g5-loudness-margin-max", type=float, default=TASK_CFG.gate_g5_loudness_margin_max)
    parser.add_argument("--gate-g5-refine-base", type=float, default=TASK_CFG.gate_g5_refine_base)
    parser.add_argument(
        "--gate-g5-refine-loudness-margin-max",
        type=float,
        default=TASK_CFG.gate_g5_refine_loudness_margin_max,
    )
    parser.add_argument(
        "--gate-audio-event-dedup",
        action=argparse.BooleanOptionalAction,
        default=TASK_CFG.gate_audio_event_dedup,
        help="Deduplicate close/weak secondary audio peaks before the flatness gate.",
    )
    parser.add_argument(
        "--gate-event-dedup-max-raw-events",
        type=int,
        default=TASK_CFG.gate_event_dedup_max_raw_events,
    )
    parser.add_argument(
        "--gate-event-dedup-max-gap-sec",
        type=float,
        default=TASK_CFG.gate_event_dedup_max_gap_sec,
    )
    parser.add_argument(
        "--gate-event-dedup-settle-window-sec",
        type=float,
        default=TASK_CFG.gate_event_dedup_settle_window_sec,
    )
    parser.add_argument(
        "--gate-event-dedup-secondary-drop-db",
        type=float,
        default=TASK_CFG.gate_event_dedup_secondary_drop_db,
    )
    parser.add_argument("--gate-dedup-success-penalty", type=float, default=TASK_CFG.gate_dedup_success_penalty)
    parser.add_argument(
        "--gate-disable-flat-reward",
        action=argparse.BooleanOptionalAction,
        default=TASK_CFG.gate_disable_flat_reward,
        help="Optional (disabled by default): keep flat diagnostics but cap terminal reward at the gentle-contact gate.",
    )
    parser.add_argument(
        "--gate-flat-source",
        choices=("audio", "mujoco"),
        default=TASK_CFG.gate_flat_source,
        help="Flatness gate source before best checkpoint discovery.",
    )
    parser.add_argument(
        "--gate-best-switch-flat-source",
        choices=("audio", "mujoco", "none"),
        default=TASK_CFG.gate_best_switch_flat_source,
        help="Flatness gate source after a short-window best checkpoint is saved.",
    )
    parser.add_argument("--gate-audio-flat-score-start", type=float, default=TASK_CFG.gate_audio_flat_score_start)
    parser.add_argument("--gate-audio-flat-score-target", type=float, default=TASK_CFG.gate_audio_flat_score_target)
    parser.add_argument("--gate-audio-flat-tighten-labels", type=int, default=TASK_CFG.gate_audio_flat_tighten_labels)
    parser.add_argument("--gate-mujoco-flat-tilt-deg", type=float, default=TASK_CFG.gate_mujoco_flat_tilt_deg)
    parser.add_argument(
        "--gate-mujoco-flat-tilt-start-deg",
        type=float,
        default=TASK_CFG.gate_mujoco_flat_tilt_start_deg,
    )
    parser.add_argument(
        "--gate-mujoco-flat-release-tilt-deg",
        type=float,
        default=TASK_CFG.gate_mujoco_flat_release_tilt_deg,
    )
    parser.add_argument(
        "--gate-mujoco-flat-release-tilt-start-deg",
        type=float,
        default=TASK_CFG.gate_mujoco_flat_release_tilt_start_deg,
    )
    parser.add_argument(
        "--gate-mujoco-flat-tighten-labels",
        type=int,
        default=TASK_CFG.gate_mujoco_flat_tighten_labels,
    )
    parser.add_argument(
        "--gate-mujoco-flat-release-tilt-bad-deg",
        type=float,
        default=TASK_CFG.gate_mujoco_flat_release_tilt_bad_deg,
    )
    parser.add_argument(
        "--gate-mujoco-flat-release-weight",
        type=float,
        default=TASK_CFG.gate_mujoco_flat_release_weight,
    )
    parser.add_argument(
        "--gate-mujoco-flat-motion-weight",
        type=float,
        default=TASK_CFG.gate_mujoco_flat_motion_weight,
    )
    parser.add_argument(
        "--gate-mujoco-flat-slip-weight",
        type=float,
        default=TASK_CFG.gate_mujoco_flat_slip_weight,
    )
    parser.add_argument(
        "--gate-mujoco-flat-g5-margin",
        type=float,
        default=TASK_CFG.gate_mujoco_flat_g5_margin,
    )
    parser.add_argument(
        "--gate-mujoco-flat-g5-tilt-penalty",
        type=float,
        default=TASK_CFG.gate_mujoco_flat_g5_tilt_penalty,
    )
    parser.add_argument("--gate-mujoco-flat-angvel-max", type=float, default=TASK_CFG.gate_mujoco_flat_angvel_max)
    parser.add_argument("--gate-mujoco-flat-linvel-max", type=float, default=TASK_CFG.gate_mujoco_flat_linvel_max)
    parser.add_argument("--gate-mujoco-flat-slip-max", type=float, default=TASK_CFG.gate_mujoco_flat_slip_max)
    parser.add_argument(
        "--gate-collapse-recovery-lr-factor",
        type=float,
        default=TASK_CFG.gate_collapse_recovery_lr_factor,
    )
    parser.add_argument(
        "--gate-collapse-recovery-min-actor-lr",
        type=float,
        default=TASK_CFG.gate_collapse_recovery_min_actor_lr,
    )
    parser.add_argument(
        "--freeze-height-after-best",
        action=argparse.BooleanOptionalAction,
        default=TASK_CFG.freeze_height_after_best,
        help=(
            "Enter the stable action stage after the gentleness criterion. "
            "Paper mode keeps all four dimensions trainable; legacy mode freezes delta_z."
        ),
    )
    parser.add_argument(
        "--gate-g2-soft-event-loudness-margin",
        type=float,
        default=TASK_CFG.gate_g2_soft_event_loudness_margin,
    )
    parser.add_argument(
        "--gate-g2-soft-event-tail-margin",
        type=float,
        default=TASK_CFG.gate_g2_soft_event_tail_margin,
    )
    parser.add_argument("--min-release-time-s", type=float, default=TASK_CFG.min_release_time_s)
    parser.add_argument("--release-linvel-max", type=float, default=TASK_CFG.release_linvel_max)
    parser.add_argument("--release-angvel-max", type=float, default=TASK_CFG.release_angvel_max)
    parser.add_argument("--gate-early-release-penalty", type=float, default=TASK_CFG.gate_early_release_penalty)
    parser.add_argument("--gate-release-speed-penalty", type=float, default=TASK_CFG.gate_release_speed_penalty)
    parser.add_argument(
        "--gate-use-drop-height-limits",
        action="store_true",
        default=TASK_CFG.gate_use_drop_height_limits,
        help="Optional (disabled by default): use simulator drop height to cap gate level.",
    )
    parser.add_argument(
        "--gate-use-height-gradient",
        action="store_true",
        default=TASK_CFG.gate_use_height_gradient,
        help="Optional (disabled by default): shape low-gate rewards with simulator drop height.",
    )
    parser.add_argument("--gate-target-drop-height-mm", type=float, default=TASK_CFG.gate_target_drop_height_mm)
    parser.add_argument("--gate-max-flat-drop-height-mm", type=float, default=TASK_CFG.gate_max_flat_drop_height_mm)
    parser.add_argument("--gate-invalid-drop-height-mm", type=float, default=TASK_CFG.gate_invalid_drop_height_mm)
    parser.add_argument("--gate-height-gradient-upper-mm", type=float, default=TASK_CFG.gate_height_gradient_upper_mm)
    parser.add_argument("--gate-g0-height-margin-max", type=float, default=TASK_CFG.gate_g0_height_margin_max)
    parser.add_argument("--gate-g0-height-penalty-max", type=float, default=TASK_CFG.gate_g0_height_penalty_max)
    parser.add_argument("--gate-g2-height-margin-max", type=float, default=TASK_CFG.gate_g2_height_margin_max)
    parser.add_argument("--gate-g2-height-penalty-max", type=float, default=TASK_CFG.gate_g2_height_penalty_max)
    parser.add_argument("--release-contact-force-max", type=float, default=TASK_CFG.release_contact_force_max)
    parser.add_argument(
        "--release-contact-penetration-max",
        type=float,
        default=TASK_CFG.release_contact_penetration_max,
    )
    parser.add_argument(
        "--enforce-contact-before-release",
        action=argparse.BooleanOptionalAction,
        default=TASK_CFG.enforce_contact_before_release,
    )
    parser.add_argument(
        "--single-placement-attempt",
        action=argparse.BooleanOptionalAction,
        default=TASK_CFG.single_placement_attempt,
    )
    parser.add_argument(
        "--suppress-release-above-root-gap",
        action=argparse.BooleanOptionalAction,
        default=TASK_CFG.suppress_release_above_root_gap,
    )
    parser.add_argument("--release-guard-root-gap-max", type=float, default=TASK_CFG.release_guard_root_gap_max)
    parser.add_argument(
        "--use-dubbed-audio-observation",
        action=argparse.BooleanOptionalAction,
        default=TASK_CFG.use_dubbed_audio_observation,
        help="Use causal current-and-past ReCAudio mel frames in replay observations.",
    )
    parser.add_argument(
        "--pre-release-shaping",
        action=argparse.BooleanOptionalAction,
        default=TASK_CFG.pre_release_shaping,
        help="Optional; disabled by default. Uses simulator pose/contact costs, so keep disabled for strict audio-reward training.",
    )
    parser.add_argument("--pre-release-time-penalty", type=float, default=TASK_CFG.pre_release_time_penalty)
    parser.add_argument("--pre-release-action-penalty", type=float, default=TASK_CFG.pre_release_action_penalty)
    parser.add_argument("--pre-release-height-target", type=float, default=TASK_CFG.pre_release_height_target)
    parser.add_argument("--pre-release-height-tolerance", type=float, default=TASK_CFG.pre_release_height_tolerance)
    parser.add_argument("--pre-release-height-penalty", type=float, default=TASK_CFG.pre_release_height_penalty)
    parser.add_argument("--pre-release-descent-bonus", type=float, default=TASK_CFG.pre_release_descent_bonus)
    parser.add_argument("--pre-release-high-gate-penalty", type=float, default=TASK_CFG.pre_release_high_gate_penalty)
    parser.add_argument(
        "--pre-release-tilt-tolerance-deg",
        type=float,
        default=TASK_CFG.pre_release_tilt_tolerance_deg,
    )
    parser.add_argument("--pre-release-tilt-penalty", type=float, default=TASK_CFG.pre_release_tilt_penalty)
    parser.add_argument("--pre-release-contact-penalty", type=float, default=TASK_CFG.pre_release_contact_penalty)
    parser.add_argument("--release-process-reward", type=float, default=TASK_CFG.release_process_reward)
    parser.add_argument("--release-height-penalty", type=float, default=TASK_CFG.release_height_penalty)
    parser.add_argument("--release-tilt-penalty", type=float, default=TASK_CFG.release_tilt_penalty)
    parser.add_argument("--start-tcp-height-above-table", type=float, default=TASK_CFG.start_tcp_height_above_table)
    parser.add_argument("--start-tcp-height-noise", type=float, default=TASK_CFG.start_tcp_height_noise)
    parser.add_argument(
        "--min-start-tcp-height-above-table",
        type=float,
        default=TASK_CFG.min_start_tcp_height_above_table,
        help="Lower guard for reset TCP height; values below this make the grasped object fail reset.",
    )
    parser.add_argument("--max-lift-above-start-m", type=float, default=TASK_CFG.max_lift_above_start_m)
    parser.add_argument("--transfer-held-root-gap-min", type=float, default=TASK_CFG.transfer_held_root_gap_min)
    parser.add_argument(
        "--nominal-tool-roll-deg",
        type=float,
        default=TASK_CFG.nominal_tool_roll_deg,
        help="Scripted transfer tool roll before policy handoff. Default 0 keeps the tool vertical.",
    )
    parser.add_argument(
        "--nominal-tool-pitch-deg",
        type=float,
        default=TASK_CFG.nominal_tool_pitch_deg,
        help="Scripted transfer tool pitch before policy handoff. Default 0 keeps the tool vertical.",
    )
    parser.add_argument(
        "--initial-tool-tilt-deg",
        type=float,
        default=TASK_CFG.initial_tool_tilt_deg,
        help="Reset roll/pitch randomization around the nominal handoff pose.",
    )
    parser.add_argument(
        "--reset-auto-descent",
        action=argparse.BooleanOptionalAction,
        default=TASK_CFG.reset_auto_descent,
        help="Optional warm-start. Scriptedly moves the held object near the table before RL starts.",
    )
    parser.add_argument(
        "--auto-descent-target-root-gap",
        type=float,
        default=TASK_CFG.auto_descent_target_root_gap,
    )
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
