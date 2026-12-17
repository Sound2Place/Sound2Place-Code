"""Real-camera observation builder.

Produces the exact obs dict the sim policy consumes (see env._make_obs):
    visual : uint8  (3*frame_stack, 84, 84)  == (30, 84, 84)
    audio  : float32 (frame_stack, audio_obs_dim) == (10, 64), ZERO during live
             rollout (impact audio does not exist until after release; it is
             filled back into the replay transitions post-episode, exactly as
             ReCAudio features are in sim).
    state  : float32 (frame_stack, state_dim) -> (10, 0) empty (state_dim==0)
    gripper: float32 (gripper_obs_dim,) -> (0,) empty

Visual pipeline mirrors env._get_visual_obs:
    grab frame -> resize to (vis_h, vis_w) -> RGB -> push into a deque(maxlen=
    frame_stack) -> concat on channel axis -> transpose to (C, H, W) uint8.
On the first frame the buffer is primed by repeating that frame frame_stack
times (same as sim).

NOTE on the visual domain gap: the policy was trained on MuJoCo "egocentric"
84x84 renders. Use the real placement/table camera for the closest analogue.
Fine-tuning adapts the conv encoder, but you should frame the real camera so the object/surface
roughly fill the view as in sim renders. See README for guidance.
"""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np


class RealObservationBuilder:
    def __init__(self, task_cfg, *, bgr_input: bool = True):
        self.cfg = task_cfg
        self.frame_stack = int(task_cfg.frame_stack)
        self.vis_h = int(task_cfg.vis_h)
        self.vis_w = int(task_cfg.vis_w)
        self.audio_obs_dim = int(task_cfg.audio_obs_dim)
        self.state_dim = int(task_cfg.state_dim)
        self.gripper_obs_dim = int(task_cfg.gripper_obs_dim)
        self.bgr_input = bgr_input
        self.frame_buf: deque[np.ndarray] = deque(maxlen=self.frame_stack)
        self.zero_audio = np.zeros((self.frame_stack, self.audio_obs_dim), dtype=np.float32)

    def reset(self) -> None:
        self.frame_buf.clear()

    def _preprocess(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Raw camera frame -> (vis_h, vis_w, 3) uint8 RGB, matching the sim render."""
        if frame_bgr is None:
            return np.zeros((self.vis_h, self.vis_w, 3), dtype=np.uint8)
        img = frame_bgr
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif self.bgr_input:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # OpenCV is BGR; sim is RGB
        if img.shape[0] != self.vis_h or img.shape[1] != self.vis_w:
            img = cv2.resize(img, (self.vis_w, self.vis_h), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(img[:, :, :3], dtype=np.uint8)

    def push_visual(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Add a frame, return the stacked (3*frame_stack, vis_h, vis_w) uint8 tensor."""
        frame = self._preprocess(frame_bgr)
        if not self.frame_buf:
            for _ in range(self.frame_stack):
                self.frame_buf.append(frame)
        else:
            self.frame_buf.append(frame)
        stacked = np.concatenate(list(self.frame_buf), axis=-1)  # (H, W, 3*stack)
        return stacked.transpose(2, 0, 1).astype(np.uint8)        # (3*stack, H, W)

    def make_obs(self, frame_bgr: np.ndarray) -> dict:
        return {
            "visual": self.push_visual(frame_bgr),
            "audio": self.zero_audio.copy(),
            "state": np.zeros((self.frame_stack, self.state_dim), dtype=np.float32),
            "gripper": np.empty((self.gripper_obs_dim,), dtype=np.float32),
        }


__all__ = ["RealObservationBuilder"]


