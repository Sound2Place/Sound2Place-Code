from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .config import SAC_CFG, TASK_CFG
except ImportError:
    from config import SAC_CFG, TASK_CFG


LOG_STD_MIN = -2.0
LOG_STD_MAX = 0.0


class VisualEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int = 3 * TASK_CFG.frame_stack,
        feat_dim: int = SAC_CFG.visual_feat_dim,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, 8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        dummy = torch.zeros(1, in_channels, TASK_CFG.vis_h, TASK_CFG.vis_w)
        flat_dim = self.net(dummy).shape[-1]
        self.proj = nn.Linear(flat_dim, feat_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.proj(self.net(x)))


class StateEncoder(nn.Module):
    def __init__(
        self,
        in_dim: int = TASK_CFG.frame_stack * TASK_CFG.state_dim,
        feat_dim: int = SAC_CFG.state_feat_dim,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(),
            nn.Linear(256, feat_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.flatten(start_dim=1)
        return self.net(x)


class AudioEncoder(nn.Module):
    def __init__(
        self,
        in_dim: int = TASK_CFG.frame_stack * TASK_CFG.audio_obs_dim,
        feat_dim: int = SAC_CFG.audio_feat_dim,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, feat_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.flatten(start_dim=1)
        return self.net(x)


class SharedEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = VisualEncoder()
        self.audio = AudioEncoder() if TASK_CFG.audio_obs_dim > 0 else None
        self.state = StateEncoder() if TASK_CFG.state_dim > 0 else None
        self.gripper_dim = TASK_CFG.gripper_obs_dim
        self.feat_dim = SAC_CFG.visual_feat_dim
        if self.audio is not None:
            self.feat_dim += SAC_CFG.audio_feat_dim
        if self.state is not None:
            self.feat_dim += SAC_CFG.state_feat_dim
        self.feat_dim += self.gripper_dim

    def forward(
        self,
        visual: torch.Tensor,
        audio: torch.Tensor,
        state: torch.Tensor,
        gripper: torch.Tensor,
    ) -> torch.Tensor:
        feats = [self.visual(visual)]
        if self.audio is not None:
            feats.append(self.audio(audio))
        if self.state is not None:
            feats.append(self.state(state))
        if self.gripper_dim > 0:
            feats.append(gripper)
        return torch.cat(feats, dim=-1)


class GaussianActor(nn.Module):
    def __init__(
        self,
        feat_dim: int,
        action_dim: int = TASK_CFG.action_dim,
        hidden_dim: int = SAC_CFG.hidden_dim,
    ):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mean = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Linear(hidden_dim, action_dim)

    def forward(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(feat)
        mean = self.mean(h)
        log_std = torch.clamp(self.log_std(h), LOG_STD_MIN, LOG_STD_MAX)
        return mean, log_std

    def sample(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std = self(feat)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        x_t = normal.rsample()
        action = torch.tanh(x_t)
        log_prob = normal.log_prob(x_t) - torch.log(1.0 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        deterministic = torch.tanh(mean)
        return action, log_prob, deterministic


class QNetwork(nn.Module):
    def __init__(
        self,
        feat_dim: int,
        action_dim: int = TASK_CFG.action_dim,
        hidden_dim: int = SAC_CFG.hidden_dim,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, feat: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([feat, action], dim=-1))


class TwinQNetwork(nn.Module):
    def __init__(self, feat_dim: int, action_dim: int = TASK_CFG.action_dim):
        super().__init__()
        self.q1 = QNetwork(feat_dim, action_dim)
        self.q2 = QNetwork(feat_dim, action_dim)

    def forward(self, feat: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.q1(feat, action), self.q2(feat, action)


def obs_to_tensors(
    obs_batch: dict,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    visual = torch.as_tensor(obs_batch["visual"], dtype=torch.float32, device=device) / 255.0
    audio = torch.as_tensor(obs_batch["audio"], dtype=torch.float32, device=device)
    state = torch.as_tensor(obs_batch["state"], dtype=torch.float32, device=device)
    gripper = torch.as_tensor(obs_batch["gripper"], dtype=torch.float32, device=device)
    return visual, audio, state, gripper


def init_weights(module: nn.Module):
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=math.sqrt(2))
        nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Conv2d):
        nn.init.orthogonal_(module.weight, gain=math.sqrt(2))
        nn.init.zeros_(module.bias)


def action_to_numpy(action: torch.Tensor) -> np.ndarray:
    return action.detach().cpu().numpy().astype(np.float32)
