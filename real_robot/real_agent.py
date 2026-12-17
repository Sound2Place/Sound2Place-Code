"""Self-contained SAC agent for real-robot fine-tuning (no MuJoCo).

Why not import SACAgent from train_sac.py? Because train_sac imports env.py,
which imports `mujoco`. The robot host has torch but no mujoco. So we rebuild
the agent from networks.py (SharedEncoder / GaussianActor / TwinQNetwork) and
faithfully reproduce the twin-Q SAC update, a frozen nominal actor, bounded
stage-dependent residual actions, and CEM-guided proposals. Legacy frozen-height
checkpoint helpers remain for backward compatibility.

The CEM refiners (LocalCEMRefiner / GentleCEMRefiner) are re-used verbatim via
real_cem.py (pure numpy, extracted from train_sac.py with zero torch/mujoco
dependencies). The checkpoint key layout matches train_sac.SACAgent.save/load.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

import real_paths  # noqa: F401  (puts sac_train on sys.path)
from cem import LocalCEMRefiner, GentleCEMRefiner
from networks import (
    GaussianActor,
    SharedEncoder,
    TwinQNetwork,
    init_weights,
    obs_to_tensors,
)
from replay_buffer import ReplayBuffer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _strip_module_prefix(state: dict) -> dict:
    """Tolerate checkpoints saved through nn.DataParallel ('module.' prefix)."""
    if not isinstance(state, dict):
        return state
    if any(k.startswith("module.") for k in state):
        return {k[len("module."):] if k.startswith("module.") else k: v for k, v in state.items()}
    return state


def _load_state(module: torch.nn.Module, state: dict) -> None:
    module.load_state_dict(_strip_module_prefix(state))


def _actor_sample(actor, feat, log_prob_dims=None):
    """Squashed-Gaussian sample (verbatim from train_sac._actor_sample)."""
    mean, log_std = actor(feat)
    std = log_std.exp()
    normal = torch.distributions.Normal(mean, std)
    x_t = normal.rsample()
    action = torch.tanh(x_t)
    log_prob = normal.log_prob(x_t) - torch.log(1.0 - action.pow(2) + 1e-6)
    if log_prob_dims is not None:
        dim_idx = torch.as_tensor(log_prob_dims, dtype=torch.long, device=log_prob.device)
        log_prob = log_prob.index_select(-1, dim_idx)
    log_prob = log_prob.sum(dim=-1, keepdim=True)
    deterministic = torch.tanh(mean)
    return action, log_prob, deterministic


class RealSACAgent:
    """SAC agent rebuilt from networks.py for real-robot fine-tuning."""

    def __init__(self, task_cfg, sac_cfg):
        self.task_cfg = task_cfg
        self.sac_cfg = sac_cfg

        self.actor_encoder = SharedEncoder().to(DEVICE)
        self.actor = GaussianActor(self.actor_encoder.feat_dim, task_cfg.action_dim).to(DEVICE)
        self.nominal_actor_encoder: torch.nn.Module | None = None
        self.nominal_actor: torch.nn.Module | None = None
        self.critic_encoder = SharedEncoder().to(DEVICE)
        self.critic = TwinQNetwork(self.critic_encoder.feat_dim, task_cfg.action_dim).to(DEVICE)
        self.target_critic_encoder = SharedEncoder().to(DEVICE)
        self.target_critic = TwinQNetwork(self.target_critic_encoder.feat_dim, task_cfg.action_dim).to(DEVICE)

        for m in (self.actor_encoder, self.actor, self.critic_encoder, self.critic):
            m.apply(init_weights)
        self.target_critic_encoder.load_state_dict(self.critic_encoder.state_dict())
        self.target_critic.load_state_dict(self.critic.state_dict())

        initial_alpha = max(float(getattr(sac_cfg, "initial_alpha", 1.0)), 1e-8)
        self.log_alpha = torch.tensor([float(np.log(initial_alpha))], requires_grad=True, device=DEVICE)
        self.alpha_warmup_updates = int(getattr(sac_cfg, "alpha_warmup_episodes", 0)) * int(sac_cfg.updates_per_episode)

        self.opt_actor = optim.Adam(
            list(self.actor_encoder.parameters()) + list(self.actor.parameters()), lr=sac_cfg.lr_actor
        )
        self.opt_critic = optim.Adam(
            list(self.critic_encoder.parameters()) + list(self.critic.parameters()), lr=sac_cfg.lr_critic
        )
        self.opt_alpha = optim.Adam([self.log_alpha], lr=sac_cfg.lr_alpha)

        self.replay = ReplayBuffer(sac_cfg.replay_capacity, sac_cfg)
        self.total_updates = 0
        self.ep_rewards: list[float] = []
        self.actor_losses: list[float] = []
        self.critic_losses: list[float] = []
        self.alpha_vals: list[float] = []
        self.successes: list[float] = []

        # frozen-height / flat-refine state (mirrors train_sac.SACAgent defaults)
        self.flat_refine_frozen = False
        self.flat_refine_train_dims = (1, 2)
        self.flat_refine_frozen_dims = (0, 3)
        self._configure_flat_refine_dims()
        self.flat_refine_release_gate_margin = float(getattr(task_cfg, "flat_refine_release_gate_margin", 0.0))
        self.height_frozen = False
        self.frozen_height_actor_encoder: torch.nn.Module | None = None
        self.frozen_height_actor: torch.nn.Module | None = None
        self.frozen_height_bias = np.zeros(2, dtype=np.float32)
        self.frozen_height_dz_override: float | None = None
        # Dual CEM refiners - reused verbatim from sim (pure numpy, no mujoco)
        self.cem_refiner = LocalCEMRefiner(sac_cfg)     # stable: all four actions in paper mode
        self.gentle_cem = GentleCEMRefiner(sac_cfg)     # gentle: dz/gate

    # ---- entropy / alpha -----------------------------------------------------
    def _configure_flat_refine_dims(self) -> None:
        if bool(getattr(self.task_cfg, "paper_g2s_curriculum", False)):
            self.flat_refine_train_dims = (0, 1, 2, 3)
            self.flat_refine_frozen_dims = ()
            return
        if bool(getattr(self.sac_cfg, "flat_refine_train_release_gate", False)):
            self.flat_refine_train_dims = (1, 2, 3)
            self.flat_refine_frozen_dims = (0,)
        else:
            self.flat_refine_train_dims = (1, 2)
            self.flat_refine_frozen_dims = (0, 3)

    def _active_log_prob_dims(self):
        if bool(getattr(self.task_cfg, "paper_g2s_curriculum", False)):
            return (0, 1, 2, 3) if self.flat_refine_frozen else (0, 3)
        return self.flat_refine_train_dims if self.flat_refine_frozen else None

    @staticmethod
    def _downward_only_z_torch(action: torch.Tensor) -> torch.Tensor:
        z = -torch.abs(action[:, :1])
        return torch.cat((z, action[:, 1:]), dim=-1)

    @staticmethod
    def _downward_only_z_numpy(action: np.ndarray) -> np.ndarray:
        action[:, 0] = -np.abs(action[:, 0])
        return action

    def _flat_ry_residual_negative_torch(self, action: torch.Tensor) -> torch.Tensor:
        if self.flat_refine_frozen and bool(getattr(self.sac_cfg, "flat_refine_ry_negative_only", False)):
            ry = torch.minimum(action[:, 1:2], torch.zeros_like(action[:, 1:2]))
            if action.shape[-1] > 2:
                return torch.cat((action[:, :1], ry, torch.zeros_like(action[:, 2:3]), action[:, 3:]), dim=-1)
            return torch.cat((action[:, :1], ry), dim=-1)
        return action

    def _target_entropy(self) -> float:
        if bool(getattr(self.task_cfg, "paper_g2s_curriculum", False)):
            return -2.0 if self.flat_refine_frozen else -4.0
        n = len(self.flat_refine_train_dims) if self.flat_refine_frozen else int(self.task_cfg.action_dim)
        return -float(n) * float(self.sac_cfg.target_entropy_scale)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp().clamp_min(float(self.sac_cfg.min_alpha))

    # ---- checkpoint I/O ------------------------------------------------------
    def load(self, ckpt_path: str | Path) -> int:
        ckpt = torch.load(str(ckpt_path), map_location=DEVICE, weights_only=False)
        _load_state(self.actor_encoder, ckpt["actor_encoder"])
        _load_state(self.actor, ckpt["actor"])
        self.nominal_actor_encoder = copy.deepcopy(self.actor_encoder).to(DEVICE).eval()
        self.nominal_actor = copy.deepcopy(self.actor).to(DEVICE).eval()
        nominal_encoder_state = ckpt.get("nominal_actor_encoder")
        nominal_actor_state = ckpt.get("nominal_actor")
        if nominal_encoder_state is not None and nominal_actor_state is not None:
            _load_state(self.nominal_actor_encoder, nominal_encoder_state)
            _load_state(self.nominal_actor, nominal_actor_state)
        for module in (self.nominal_actor_encoder, self.nominal_actor):
            for p in module.parameters():
                p.requires_grad_(False)
        self.height_frozen = bool(ckpt.get("height_frozen", False))
        self.flat_refine_frozen = bool(ckpt.get("flat_refine_frozen", self.height_frozen))
        self.flat_refine_train_dims = tuple(int(x) for x in ckpt.get("flat_refine_train_dims", (1, 2, 3)))
        self.flat_refine_frozen_dims = tuple(int(x) for x in ckpt.get("flat_refine_frozen_dims", (0,)))
        self.flat_refine_release_gate_margin = float(ckpt.get("flat_refine_release_gate_margin", 0.0))
        bias = ckpt.get("frozen_height_bias")
        self.frozen_height_bias = (
            np.asarray(bias, dtype=np.float32).reshape(-1)[:2] if bias is not None else np.zeros(2, dtype=np.float32)
        )
        if self.frozen_height_bias.size < 2:
            self.frozen_height_bias = np.zeros(2, dtype=np.float32)
        dz_override = ckpt.get("frozen_height_dz_override")
        self.frozen_height_dz_override = (
            None if dz_override is None else float(np.clip(float(dz_override), -1.0, 0.0))
        )

        # Restore CEM refiners from checkpoint (verbatim state_dict layout)
        self.cem_refiner.load_state_dict(ckpt.get("cem_refiner"))
        self.gentle_cem.load_state_dict(ckpt.get("gentle_cem"))
        self.cem_refiner.enabled = bool(getattr(self.sac_cfg, "cem_refine_enable", self.cem_refiner.enabled))
        self.gentle_cem.enabled = bool(getattr(self.sac_cfg, "gentle_cem_enable", self.gentle_cem.enabled))

        # Rebuild the frozen height actor (copies of actor modules, weights loaded).
        fenc, fact = ckpt.get("frozen_height_actor_encoder"), ckpt.get("frozen_height_actor")
        paper_stage2 = bool(getattr(self.task_cfg, "paper_g2s_curriculum", False)) and self.flat_refine_frozen
        if (self.height_frozen or paper_stage2) and fenc is not None and fact is not None:
            self.frozen_height_actor_encoder = copy.deepcopy(self.actor_encoder).to(DEVICE).eval()
            self.frozen_height_actor = copy.deepcopy(self.actor).to(DEVICE).eval()
            _load_state(self.frozen_height_actor_encoder, fenc)
            _load_state(self.frozen_height_actor, fact)
            for mod in (self.frozen_height_actor_encoder, self.frozen_height_actor):
                for p in mod.parameters():
                    p.requires_grad_(False)
        else:
            self.height_frozen = False
            self.flat_refine_frozen = False
            self.frozen_height_actor_encoder = None
            self.frozen_height_actor = None

        _load_state(self.critic_encoder, ckpt["critic_encoder"])
        _load_state(self.critic, ckpt["critic"])
        _load_state(self.target_critic_encoder, ckpt["target_critic_encoder"])
        _load_state(self.target_critic, ckpt["target_critic"])
        self.log_alpha.data = ckpt["log_alpha"].to(DEVICE)
        for optimizer, key, lr in (
            (self.opt_actor, "opt_actor", self.sac_cfg.lr_actor),
            (self.opt_critic, "opt_critic", self.sac_cfg.lr_critic),
            (self.opt_alpha, "opt_alpha", self.sac_cfg.lr_alpha),
        ):
            if ckpt.get(key) is not None:
                optimizer.load_state_dict(ckpt[key])
                for group in optimizer.param_groups:
                    group["lr"] = float(lr)

        ckpt_path = Path(ckpt_path)
        buffer_candidates = [
            ckpt_path.with_name(f"buffer_{ckpt_path.stem}.pkl"),
        ]
        if ckpt_path.stem.startswith("sac_ep"):
            suffix = ckpt_path.stem.removeprefix("sac_ep")
            buffer_candidates.append(ckpt_path.with_name(f"buffer_sac_ep{suffix}.pkl"))
        for buffer_path in buffer_candidates:
            if buffer_path.exists():
                self.replay.load(str(buffer_path))
                break
        self.total_updates = int(ckpt.get("total_updates", 0))
        self.ep_rewards = list(ckpt.get("ep_rewards", []))
        self.actor_losses = list(ckpt.get("actor_losses", []))
        self.critic_losses = list(ckpt.get("critic_losses", []))
        self.alpha_vals = list(ckpt.get("alpha_vals", []))
        self.successes = list(ckpt.get("successes", []))
        if self.flat_refine_frozen:
            self._configure_flat_refine_dims()
            self.replay.enter_flat_refine_mode(0)
        return int(ckpt.get("ep", 0))

    # ---- frozen-height action mix (verbatim semantics of train_sac) ----------
    def _compose_bounded_residual(self, action, visual, audio, state, gripper):
        """Frozen nominal action plus a bounded learned residual.

        The live actor is initialized from the nominal actor. Parameterizing the
        residual as their action difference makes the initial residual exactly
        zero while retaining the simulation optimizer/critic initialization.
        """
        if self.nominal_actor_encoder is None or self.nominal_actor is None:
            return action
        with torch.no_grad():
            nominal_feat = self.nominal_actor_encoder(visual, audio, state, gripper)
            nominal_mean, _ = self.nominal_actor(nominal_feat)
            nominal_action = torch.tanh(nominal_mean)
        if self.flat_refine_frozen:
            bound_vals = getattr(self.sac_cfg, "stage2_residual_bound", (0.5, 1.0, 1.0, 0.5))
        elif bool(getattr(self.task_cfg, "paper_g2s_curriculum", False)):
            bound_vals = getattr(self.sac_cfg, "stage1_residual_bound", (1.0, 0.0, 0.0, 1.0))
        else:
            bound_vals = (1.0, 1.0, 1.0, 1.0)
        bound = torch.as_tensor(bound_vals, dtype=action.dtype, device=action.device).view(1, -1)
        residual = torch.clamp(action - nominal_action, -bound, bound)
        return torch.clamp(nominal_action + residual, -1.0, 1.0)

    @torch.no_grad()
    def _frozen_reference_action(self, visual, audio, state, gripper):
        if (
            (not self.height_frozen and not bool(getattr(self.task_cfg, "paper_g2s_curriculum", False)))
            or self.frozen_height_actor_encoder is None
            or self.frozen_height_actor is None
        ):
            return None
        feat = self.frozen_height_actor_encoder(visual, audio, state, gripper)
        mean, _ = self.frozen_height_actor(feat)
        ref = torch.tanh(mean)
        bias = self.frozen_height_bias
        if bias is not None and ref.shape[-1] >= 4 and (float(bias[0]) != 0.0 or float(bias[1]) != 0.0):
            ref = ref.clone()
            ref[:, 0] = torch.clamp(ref[:, 0] + float(bias[0]), -1.0, 1.0)
            ref[:, 3] = torch.clamp(ref[:, 3] + float(bias[1]), -1.0, 1.0)
        if self.frozen_height_dz_override is not None and ref.shape[-1] >= 1:
            ref = ref.clone()
            ref[:, 0] = torch.clamp(
                torch.full_like(ref[:, 0], float(self.frozen_height_dz_override)),
                -1.0,
                0.0,
            )
        return ref

    def _apply_frozen_height_action(self, action, visual, audio, state, gripper):
        frozen = self._frozen_reference_action(visual, audio, state, gripper)
        if frozen is None:
            return action
        frozen = frozen.to(action.device, dtype=action.dtype)
        if self.flat_refine_frozen:
            if bool(getattr(self.sac_cfg, "flat_refine_ry_negative_only", False)):
                action = self._flat_ry_residual_negative_torch(action)
            frozen_dims = set(int(x) for x in self.flat_refine_frozen_dims)
            a0 = frozen[:, 0:1] if 0 in frozen_dims else action[:, 0:1]
            a1 = frozen[:, 1:2] if 1 in frozen_dims else action[:, 1:2]
            a2 = frozen[:, 2:3] if 2 in frozen_dims else action[:, 2:3]
            a3 = frozen[:, 3:4] if 3 in frozen_dims else action[:, 3:4]
            margin = max(0.0, float(self.flat_refine_release_gate_margin))
            if margin > 0.0 and 3 in frozen_dims and action.shape[-1] >= 4:
                a3 = torch.minimum(a3, frozen[:, 3:4] + margin)
            return torch.cat((a0, a1, a2, a3), dim=-1)
        return torch.cat([frozen[:, :1], action[:, 1:]], dim=-1)

    # ---- inference -----------------------------------------------------------
    @torch.no_grad()
    def select_action(
        self,
        obs: dict,
        deterministic: bool = False,
        cem_residual: np.ndarray | None = None,
        gentle_cem_residual: np.ndarray | None = None,
    ) -> np.ndarray:
        """Single-observation inference with phase-appropriate CEM residuals."""
        residuals = (
            None
            if cem_residual is None
            else np.asarray(cem_residual, dtype=np.float32).reshape(1, self.cem_refiner.action_dim)
        )
        gentle_residuals = (
            None
            if gentle_cem_residual is None
            else np.asarray(gentle_cem_residual, dtype=np.float32).reshape(1, 2)
        )
        return self.select_actions(
            [obs], deterministic=deterministic,
            cem_residuals=residuals, gentle_cem_residuals=gentle_residuals,
        )[0]

    @torch.no_grad()
    def select_actions(
        self,
        obs_list: list[dict],
        deterministic: bool = False,
        cem_residuals: np.ndarray | None = None,
        gentle_cem_residuals: np.ndarray | None = None,
    ) -> np.ndarray:
        """Batched inference with full dual-CEM residuals (verbatim sim path)."""
        if not obs_list:
            return np.empty((0, self.task_cfg.action_dim), dtype=np.float32)
        obs_batch = {
            "visual": np.stack([obs["visual"] for obs in obs_list]),
            "audio": np.stack([obs["audio"] for obs in obs_list]),
            "state": np.stack([obs["state"] for obs in obs_list]),
            "gripper": np.stack([obs["gripper"] for obs in obs_list]),
        }
        visual, audio, state, gripper = obs_to_tensors(obs_batch, DEVICE)
        feat = self.actor_encoder(visual, audio, state, gripper)
        if deterministic:
            _, _, action = _actor_sample(self.actor, feat)
        else:
            action, _, _ = _actor_sample(self.actor, feat)
        action = self._compose_bounded_residual(action, visual, audio, state, gripper)
        action = self._apply_frozen_height_action(action, visual, audio, state, gripper)
        action = self._downward_only_z_torch(action)
        action_np = action.cpu().numpy().astype(np.float32)

        # Flat CEM, active when flat_refine_frozen.
        # Default sim mapping: residual = [roll, pitch].
        # Real ry-only mapping: residual = [height_trim, ry_tilt] so flat can
        # jointly search a local height/orientation combination around gentle.
        if cem_residuals is not None and self.flat_refine_frozen:
            if bool(getattr(self.sac_cfg, "cem_refine_use_frozen_baseline", True)):
                frozen_action = self._frozen_reference_action(visual, audio, state, gripper)
                if frozen_action is not None:
                    frozen_np = frozen_action.cpu().numpy().astype(np.float32)
                    action_np[:, :3] = frozen_np[:, :3]
                    if bool(getattr(self.sac_cfg, "flat_refine_neutral_tilt_baseline", False)):
                        action_np[:, 1] = 0.0
                        action_np[:, 2] = 0.0
            residuals = np.asarray(cem_residuals, dtype=np.float32)
            expected_dim = 4 if bool(getattr(self.task_cfg, "paper_g2s_curriculum", False)) else 2
            if residuals.shape != (len(obs_list), expected_dim):
                raise ValueError(
                    f"cem_residuals must have shape {(len(obs_list), expected_dim)}, got {residuals.shape}"
                )
            if bool(getattr(self.task_cfg, "paper_g2s_curriculum", False)):
                action_np = np.clip(action_np + residuals, -1.0, 1.0)
            elif bool(getattr(self.sac_cfg, "flat_cem_tune_height", False)):
                dz_min = float(getattr(self.sac_cfg, "flat_cem_height_trim_min_action", -0.12))
                dz_max = float(getattr(self.sac_cfg, "flat_cem_height_trim_max_action", 0.18))
                tilt_min = float(getattr(self.sac_cfg, "flat_cem_tilt_trim_min_action", -0.55))
                tilt_max = float(getattr(self.sac_cfg, "flat_cem_tilt_trim_max_action", 0.55))
                dz_trim = np.clip(residuals[:, 0], dz_min, dz_max)
                ry_trim = np.clip(residuals[:, 1], tilt_min, tilt_max)
                action_np[:, 0] = np.clip(action_np[:, 0] + dz_trim, -1.0, 1.0)
                action_np[:, 1] = np.clip(action_np[:, 1] + ry_trim, -1.0, 1.0)
                action_np[:, 2] = 0.0
            else:
                action_np[:, 1:3] = np.clip(action_np[:, 1:3] + residuals, -1.0, 1.0)

        # During flat CEM, keep the gentle-discovered release timing/gate bias.
        # Height is already reproduced by frozen_height_dz_override; this only
        # prevents flat from reverting to the actor's immediate positive gate.
        if (
            gentle_cem_residuals is not None
            and self.flat_refine_frozen
            and bool(getattr(self.sac_cfg, "flat_refine_apply_gentle_gate_bias", False))
        ):
            gz = np.asarray(gentle_cem_residuals, dtype=np.float32).reshape(-1, 2)
            action_np[:, 3] = np.clip(action_np[:, 3] + gz[:, 1], -1.0, 1.0)

        # Gentle CEM: dz/gate residual (dims 0,3), active when NOT flat_refine_frozen
        if gentle_cem_residuals is not None and not self.flat_refine_frozen:
            gz = np.asarray(gentle_cem_residuals, dtype=np.float32).reshape(-1, 2)
            gz[:, 0] = np.minimum(gz[:, 0], 0.0)  # dz_bias: never lift, only descend
            action_np[:, 0] = np.clip(action_np[:, 0] + gz[:, 0], -1.0, 1.0)
            gate_mode = str(getattr(self.sac_cfg, "gentle_cem_gate_apply_mode", "additive"))
            if gate_mode == "additive":
                action_np[:, 3] = np.clip(action_np[:, 3] + gz[:, 1], -1.0, 1.0)
        # Real hardware should never let the learned policy command upward Z
        # during placement. Upward moves are handled only by reset/retreat code.
        action_np = self._downward_only_z_numpy(action_np)
        return action_np

    # ---- curriculum ----------------------------------------------------------
    def set_phase(self, phase: str) -> None:
        """Switch the gentle<->flat curriculum on real data.

        In paper mode, gentle residuals use dz/gate and the stable stage keeps
        all four residual dimensions trainable while retaining a frozen Stage-1
        actor reference. Legacy checkpoint behavior remains available otherwise.
        """
        if bool(getattr(self.task_cfg, "paper_g2s_curriculum", False)):
            if phase == "flat":
                self.frozen_height_actor_encoder = copy.deepcopy(self.actor_encoder).to(DEVICE).eval()
                self.frozen_height_actor = copy.deepcopy(self.actor).to(DEVICE).eval()
                for module in (self.frozen_height_actor_encoder, self.frozen_height_actor):
                    for p in module.parameters():
                        p.requires_grad_(False)
                self.frozen_height_bias = np.zeros(2, dtype=np.float32)
                self.frozen_height_dz_override = None
                self.flat_refine_frozen = True
                self.height_frozen = False
                self._configure_flat_refine_dims()
                self.replay.enter_flat_refine_mode(
                    int(getattr(self.sac_cfg, "flat_refine_replay_retain_recent", 2500))
                )
                self.gentle_cem.deactivate()
                self.gentle_cem.pending.clear()
                self.cem_refiner.activate(reset=False)
                return
            if phase == "gentle":
                self.flat_refine_frozen = False
                self.height_frozen = False
                self.replay.flat_refine_mode = False
                self.gentle_cem.active = self.gentle_cem.enabled
                return
            raise ValueError(f"unknown phase {phase!r}")

        if phase == "flat":
            already_flat = (
                self.flat_refine_frozen
                and self.height_frozen
                and self.frozen_height_actor_encoder is not None
                and self.frozen_height_actor is not None
            )
            if not already_flat:
                self.frozen_height_actor_encoder = copy.deepcopy(self.actor_encoder).to(DEVICE).eval()
                self.frozen_height_actor = copy.deepcopy(self.actor).to(DEVICE).eval()
                for mod in (self.frozen_height_actor_encoder, self.frozen_height_actor):
                    for p in mod.parameters():
                        p.requires_grad_(False)
                if bool(getattr(self.sac_cfg, "gentle_cem_enable", True)):
                    best_residual = getattr(self.gentle_cem, "best_residual", None)
                    best_action_bias = getattr(self.gentle_cem, "best_action_bias", None)
                    best_action_mean = getattr(self.gentle_cem, "best_action_mean", None)
                    used_action_mean = False
                    if best_action_mean is not None:
                        try:
                            action_mean = np.asarray(best_action_mean, dtype=np.float32).reshape(2)
                            if np.all(np.isfinite(action_mean)):
                                self.frozen_height_dz_override = float(np.clip(float(action_mean[0]), -1.0, 0.0))
                                self.frozen_height_bias = np.zeros(2, dtype=np.float32)
                                used_action_mean = True
                        except (TypeError, ValueError):
                            pass
                    if not used_action_mean:
                        source = best_residual if best_residual is not None else self.gentle_cem.mean
                        source = np.asarray(source, dtype=np.float32).reshape(2)
                        # Carry only the learned descent bias into flat refinement.
                        # Prefer the actual action bias from the audio-best rollout
                        # over the CEM residual for old checkpoints that do not yet
                        # store the executed action mean.
                        if best_action_bias is not None:
                            try:
                                source = np.asarray(best_action_bias, dtype=np.float32).reshape(2)
                            except (TypeError, ValueError):
                                pass
                        # The gentle CEM gate residual is often negative to delay
                        # release; freezing it in flat can drive the arm to the
                        # floor and timeout.
                        scale = float(getattr(self.sac_cfg, "flat_height_bias_scale", 1.0))
                        lift = float(getattr(self.sac_cfg, "flat_height_bias_lift_action", 0.0))
                        min_bias = float(getattr(self.sac_cfg, "flat_height_bias_min_action", -1.0))
                        max_bias = float(getattr(self.sac_cfg, "flat_height_bias_max_action", 0.0))
                        dz_bias = float(np.clip(float(source[0]) * scale + lift, min_bias, max_bias))
                        self.frozen_height_bias = np.array([dz_bias, 0.0], dtype=np.float32)
                        self.frozen_height_dz_override = None
            self.gentle_cem.deactivate()
            self.gentle_cem.pending.clear()
            self.flat_refine_frozen = True
            self.height_frozen = True
            self._configure_flat_refine_dims()
            self.replay.enter_flat_refine_mode(0)
            if (not already_flat) and bool(getattr(self.sac_cfg, "flat_cem_tune_height", False)):
                self.cem_refiner.reset()
            self.cem_refiner.activate(reset=False)
        elif phase == "gentle":
            self.flat_refine_frozen = False
            self.height_frozen = False
            self.frozen_height_dz_override = None
            self.replay.flat_refine_mode = False
            self.gentle_cem.active = self.gentle_cem.enabled
        else:
            raise ValueError(f"unknown phase {phase!r}")

    # ---- SAC update ----------------------------------------------------------
    def update(self) -> dict | None:
        if len(self.replay) < self.sac_cfg.batch_size:
            return None
        batch = self.replay.sample(self.sac_cfg.batch_size)
        visual, audio, state, gripper = obs_to_tensors(batch["obs"], DEVICE)
        next_visual, next_audio, next_state, next_gripper = obs_to_tensors(batch["next_obs"], DEVICE)
        actions = torch.as_tensor(batch["action"], dtype=torch.float32, device=DEVICE)
        actions = self._downward_only_z_torch(actions)
        rewards = torch.as_tensor(batch["reward"], dtype=torch.float32, device=DEVICE).unsqueeze(-1)
        dones = torch.as_tensor(batch["done"], dtype=torch.float32, device=DEVICE).unsqueeze(-1)

        # ---- critic target ----
        with torch.no_grad():
            next_actor_feat = self.actor_encoder(next_visual, next_audio, next_state, next_gripper)
            next_action, next_log_prob, _ = _actor_sample(
                self.actor, next_actor_feat, log_prob_dims=self._active_log_prob_dims()
            )
            next_action = self._compose_bounded_residual(
                next_action, next_visual, next_audio, next_state, next_gripper
            )
            next_action = self._apply_frozen_height_action(
                next_action, next_visual, next_audio, next_state, next_gripper
            )
            next_action = self._downward_only_z_torch(next_action)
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

        # ---- actor ----
        for p in self.critic.parameters():
            p.requires_grad_(False)
        actor_feat = self.actor_encoder(visual, audio, state, gripper)
        sampled_action, log_prob, _ = _actor_sample(
            self.actor, actor_feat, log_prob_dims=self._active_log_prob_dims()
        )
        mean, _ = self.actor(actor_feat)
        bare_deterministic_action = torch.tanh(mean)
        sampled_action = self._compose_bounded_residual(
            sampled_action, visual, audio, state, gripper
        )
        sampled_action = self._apply_frozen_height_action(sampled_action, visual, audio, state, gripper)
        sampled_action = self._downward_only_z_torch(sampled_action)
        with torch.no_grad():
            critic_feat_detached = self.critic_encoder(visual, audio, state, gripper)
        q1_pi, q2_pi = self.critic(critic_feat_detached, sampled_action)
        min_q_pi = torch.min(q1_pi, q2_pi)
        sac_actor_loss = (self.alpha.detach() * log_prob - min_q_pi).mean()
        distill_weight = float(getattr(self.sac_cfg, "actor_distill_weight", 0.0))
        if distill_weight > 0.0:
            distill_loss = ((bare_deterministic_action - actions.detach()) ** 2).mean()
        else:
            distill_loss = torch.zeros((), device=DEVICE)
        actor_loss = sac_actor_loss + distill_weight * distill_loss

        self.opt_actor.zero_grad(set_to_none=True)
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.actor_encoder.parameters()) + list(self.actor.parameters()),
            self.sac_cfg.grad_clip_norm,
        )
        self.opt_actor.step()
        for p in self.critic.parameters():
            p.requires_grad_(True)

        # ---- alpha (auto-entropy) ----
        if self.total_updates >= self.alpha_warmup_updates:
            alpha_loss = -(self.log_alpha * (log_prob.detach() + self._target_entropy())).mean()
            self.opt_alpha.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.opt_alpha.step()
            self.log_alpha.data.clamp_(min=float(np.log(max(float(self.sac_cfg.min_alpha), 1e-8))))
        else:
            alpha_loss = torch.zeros((), device=DEVICE)

        self._soft_update()
        self.total_updates += 1
        return {
            "critic_loss": float(critic_loss.detach().cpu()),
            "actor_loss": float(actor_loss.detach().cpu()),
            "sac_actor_loss": float(sac_actor_loss.detach().cpu()),
            "distill_loss": float(distill_loss.detach().cpu()),
            "alpha_loss": float(alpha_loss.detach().cpu()),
            "alpha": float(self.alpha.detach().cpu()),
            "flat_refine_frozen": float(self.flat_refine_frozen),
        }

    def _soft_update(self) -> None:
        tau = self.sac_cfg.tau
        for p, pt in zip(self.critic_encoder.parameters(), self.target_critic_encoder.parameters()):
            pt.data.copy_(tau * p.data + (1.0 - tau) * pt.data)
        for p, pt in zip(self.critic.parameters(), self.target_critic.parameters()):
            pt.data.copy_(tau * p.data + (1.0 - tau) * pt.data)

    # ---- save (key layout compatible with train_sac.SACAgent.load) ----------
    def save(self, ep: int, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        ckpt = {
            "actor_encoder": self.actor_encoder.state_dict(),
            "actor": self.actor.state_dict(),
            "nominal_actor_encoder": (
                self.nominal_actor_encoder.state_dict() if self.nominal_actor_encoder is not None else None
            ),
            "nominal_actor": self.nominal_actor.state_dict() if self.nominal_actor is not None else None,
            "height_frozen": bool(self.height_frozen),
            "flat_refine_frozen": bool(self.flat_refine_frozen),
            "flat_refine_train_dims": tuple(int(x) for x in self.flat_refine_train_dims),
            "flat_refine_frozen_dims": tuple(int(x) for x in self.flat_refine_frozen_dims),
            "flat_refine_release_gate_margin": float(self.flat_refine_release_gate_margin),
            "frozen_height_bias": np.asarray(self.frozen_height_bias, dtype=np.float32).tolist(),
            "frozen_height_dz_override": self.frozen_height_dz_override,
            "cem_refiner": self.cem_refiner.state_dict(),
            "gentle_cem": self.gentle_cem.state_dict(),
            "frozen_height_actor_encoder": (
                self.frozen_height_actor_encoder.state_dict() if self.frozen_height_actor_encoder is not None else None
            ),
            "frozen_height_actor": (
                self.frozen_height_actor.state_dict() if self.frozen_height_actor is not None else None
            ),
            "critic_encoder": self.critic_encoder.state_dict(),
            "critic": self.critic.state_dict(),
            "target_critic_encoder": self.target_critic_encoder.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "opt_actor": self.opt_actor.state_dict(),
            "opt_critic": self.opt_critic.state_dict(),
            "opt_alpha": self.opt_alpha.state_dict(),
            "ep": int(ep),
            "total_updates": int(self.total_updates),
            "ep_rewards": self.ep_rewards,
            "actor_losses": self.actor_losses,
            "critic_losses": self.critic_losses,
            "alpha_vals": self.alpha_vals,
            "successes": self.successes,
            "task_cfg": self.task_cfg.to_dict(),
            "sac_cfg": self.sac_cfg.to_dict(),
        }
        torch.save(ckpt, path)
        self.replay.save(str(path.with_name(f"buffer_{path.stem}.pkl")))
        return path


__all__ = ["RealSACAgent", "DEVICE"]
