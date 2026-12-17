from __future__ import annotations

import pickle
import random
from collections import deque
from typing import Any

import numpy as np

try:
    from .config import SAC_CFG, TASK_CFG
except ImportError:
    from config import SAC_CFG, TASK_CFG


class ReplayBuffer:
    def __init__(self, capacity: int = 10_000, sac_cfg=SAC_CFG):
        self.buffer: deque[dict[str, Any]] = deque(maxlen=capacity)
        self.capacity = capacity
        self.sac_cfg = sac_cfg
        self.flat_refine_mode = False

    def __len__(self) -> int:
        return len(self.buffer)

    def add(
        self,
        obs: dict,
        action: np.ndarray,
        reward: float,
        next_obs: dict,
        done: bool,
        info: dict | None = None,
    ):
        self.buffer.append(
            {
                "obs": _copy_obs(obs),
                "action": np.asarray(action, dtype=np.float32).copy(),
                "reward": float(reward),
                "next_obs": _copy_obs(next_obs),
                "done": bool(done),
                "info": info or {},
                "demo": bool((info or {}).get("demo", False)),
            }
        )

    def add_trajectory(
        self,
        trajectory: list[dict[str, Any]],
        *,
        success: bool,
        fail_sample_n: int = SAC_CFG.audio_fail_sample_n,
        anti_release_sample_n: int = SAC_CFG.audio_anti_release_sample_n,
        terminal_window: int = SAC_CFG.her_terminal_window,
        use_her: bool = True,
        her_k: int = SAC_CFG.her_k,
    ) -> int:
        if not trajectory:
            return 0
        added = 0

        def add_item(t: dict[str, Any]):
            nonlocal added
            self.add(t["obs"], t["action"], t["reward"], t["next_obs"], t["done"], t.get("info"))
            added += 1

        use_audio_bc = self._audio_bc_enabled()
        if success and use_audio_bc:
            self._mark_success_demo_trajectory(trajectory)
        if success:
            if self.flat_refine_mode:
                repeat_n = max(1, int(getattr(self.sac_cfg, "flat_refine_success_replay_repeat", 1)))
                effective_her_k = int(getattr(self.sac_cfg, "flat_refine_her_k", 0))
            else:
                repeat_n = max(1, int(getattr(self.sac_cfg, "success_replay_repeat", 1)))
                effective_her_k = int(her_k)
            for _ in range(repeat_n):
                terminal_idx = len(trajectory) - 1
                lo = max(0, terminal_idx - terminal_window)
                for t in trajectory[lo:]:
                    add_item(t)
                if use_her and effective_her_k > 0:
                    for t in self._make_hindsight_release_samples(
                        trajectory,
                        her_k=effective_her_k,
                        terminal_window=terminal_window,
                        mark_bc=use_audio_bc,
                    ):
                        add_item(t)
        else:
            sampled = self._sample_failure_with_terminal(trajectory, fail_sample_n)
            repeat_n = self._failure_repeat(trajectory[-1])
            for _ in range(repeat_n):
                for t in sampled:
                    add_item(t)
            if use_audio_bc:
                for t in self._make_audio_anti_release_samples(trajectory, anti_release_sample_n):
                    add_item(t)
        return added

    def enter_flat_refine_mode(self, retain_recent: int = 0) -> int:
        self.flat_refine_mode = True
        retain = max(0, int(retain_recent))
        if retain <= 0 or len(self.buffer) <= retain:
            return len(self.buffer)
        recent = list(self.buffer)[-retain:]
        self.buffer = deque(recent, maxlen=self.capacity)
        return len(self.buffer)

    def _audio_bc_enabled(self) -> bool:
        return (
            float(getattr(self.sac_cfg, "bc_loss_weight", 0.0)) > 0.0
            and float(getattr(self.sac_cfg, "bc_sample_fraction", 0.0)) > 0.0
        )

    def _sample_failure_with_terminal(
        self,
        trajectory: list[dict[str, Any]],
        fail_sample_n: int,
    ) -> list[dict[str, Any]]:
        sample_n = max(1, int(fail_sample_n))
        lo = max(0, len(trajectory) - sample_n)
        return list(trajectory[lo:])

    def _failure_repeat(self, terminal: dict[str, Any]) -> int:
        gate_level = _gate_level(terminal)
        fail_reason = _gate_fail_reason(terminal.get("info") or {})
        if gate_level == 2 and str(fail_reason or "").startswith("impact_"):
            if str(fail_reason) == "impact_very_loud":
                return max(1, int(getattr(self.sac_cfg, "audio_loud_failure_repeat", 1)))
            return max(1, min(2, int(getattr(self.sac_cfg, "audio_loud_failure_repeat", 1))))
        if gate_level == 3 and str(fail_reason or "") in {
            "two_audio_events",
            "three_audio_events",
            "many_audio_events",
        }:
            return max(1, int(getattr(self.sac_cfg, "audio_multi_event_failure_repeat", 1)))
        return 1

    def _mark_success_demo_trajectory(self, trajectory: list[dict[str, Any]]):
        terminal = trajectory[-1]
        info = terminal.get("info") or {}
        copied = dict(info)
        copied["bc_demo"] = True
        copied["demo_success"] = True
        copied["bc_role"] = "audio_success_release"
        copied["bc_target_action"] = np.asarray(terminal["action"], dtype=np.float32).copy()
        terminal["info"] = copied

    def _make_hindsight_release_samples(
        self,
        trajectory: list[dict[str, Any]],
        *,
        her_k: int,
        terminal_window: int,
        mark_bc: bool = False,
    ) -> list[dict[str, Any]]:
        """Add release-now hindsight samples after an audio-labeled good outcome.

        This object task has a fixed visual target rather than an explicit goal
        vector, so HER is used narrowly: when the post-dubbed terminal outcome
        is a clean gentle single impact, late pre-release states are relabeled
        as "release now" transitions to the achieved terminal outcome.
        """
        if len(trajectory) < 2 or her_k <= 0:
            return []

        terminal = trajectory[-1]
        term_info = terminal.get("info") or {}
        term_gate = _gate_level(terminal)
        if term_gate is not None:
            if term_gate < 4:
                return []
        else:
            audio = term_info.get("audio_reward") or {}
            audio_good = (
                bool(audio.get("stable", audio.get("flat", False)))
                and bool(audio.get("gentle", False))
                and int(audio.get("event_count", 0)) == 1
            )
            metrics = term_info.get("placement_metrics") or {}
            stable = bool(metrics.get("mujoco_stable", metrics.get("stable", False)))
            if not audio_good or not stable:
                return []
        audio = term_info.get("audio_reward") or {}

        lo = max(0, len(trajectory) - 1 - max(1, terminal_window))
        candidates = trajectory[lo:-1]
        if not candidates:
            return []
        candidates = random.sample(candidates, min(int(her_k), len(candidates)))

        terminal_reward = float(terminal.get("reward", 0.0))
        samples: list[dict[str, Any]] = []
        for item in candidates:
            action = np.asarray(item["action"], dtype=np.float32).copy()
            if action.size > 0:
                action[-1] = 1.0
            info = dict(item.get("info") or {})
            info["her"] = True
            info["demo"] = False
            if mark_bc:
                info["bc_demo"] = True
                info["demo_success"] = True
                info["bc_role"] = "audio_success_release_her"
                info["bc_target_action"] = action.copy()
            info["audio_reward"] = dict(audio)
            info["placement_metrics"] = dict(term_info.get("placement_metrics") or {})
            if term_info.get("gate_reward"):
                info["gate_reward"] = dict(term_info.get("gate_reward") or {})
            if term_gate is not None:
                info["gate_level"] = int(term_gate)
                info["gate_name"] = term_info.get("gate_name", "success")
                info["gate_fail_reason"] = term_info.get("gate_fail_reason")
            info["her_source"] = "audio_release_now"
            info["her_terminal_reward"] = terminal_reward
            samples.append(
                {
                    "obs": item["obs"],
                    "action": action,
                    "reward": terminal_reward,
                    "next_obs": terminal["next_obs"],
                    "done": True,
                    "info": info,
                }
            )
        return samples

    def _make_audio_anti_release_samples(
        self,
        trajectory: list[dict[str, Any]],
        sample_n: int,
    ) -> list[dict[str, Any]]:
        """Teach the actor not to release at states that ReCAudio judged too loud.

        The critic still sees the original transition/action.  Only the BC
        target action is relabeled to keep the gripper closed, so this does not
        invent a fake no-release environment transition.
        """
        if len(trajectory) < 1 or int(sample_n) <= 0:
            return []
        terminal = trajectory[-1]
        term_info = terminal.get("info") or {}
        gate_level = _gate_level(terminal)
        fail_reason = _gate_fail_reason(term_info)
        if gate_level != 3 or not str(fail_reason or "").startswith("impact_"):
            return []

        lo = max(0, len(trajectory) - int(sample_n))
        samples: list[dict[str, Any]] = []
        for item in trajectory[lo:]:
            action = np.asarray(item["action"], dtype=np.float32).copy()
            bc_target = action.copy()
            if bc_target.size > 0:
                bc_target[-1] = -1.0
            info = dict(item.get("info") or {})
            info["bc_demo"] = True
            info["demo_success"] = False
            info["bc_role"] = "audio_anti_release_loud"
            info["bc_target_action"] = bc_target
            info["audio_anti_release_reason"] = str(fail_reason)
            if term_info.get("audio_reward"):
                info["audio_reward"] = dict(term_info.get("audio_reward") or {})
            if term_info.get("gate_reward"):
                info["gate_reward"] = dict(term_info.get("gate_reward") or {})
            if gate_level is not None:
                info["gate_level"] = int(gate_level)
                info["gate_name"] = term_info.get("gate_name", "contact_not_gentle")
                info["gate_fail_reason"] = fail_reason
            samples.append(
                {
                    "obs": item["obs"],
                    "action": action,
                    "reward": item["reward"],
                    "next_obs": item["next_obs"],
                    "done": item["done"],
                    "info": info,
                }
            )
        return samples

    def sample(self, batch_size: int) -> dict[str, Any]:
        items = list(self.buffer)
        k = min(batch_size, len(items))
        positives = [item for item in items if _is_audio_positive(item)]
        bc_items = [item for item in items if _is_bc_demo(item)]
        n_bc = min(len(bc_items), int(round(float(self.sac_cfg.bc_sample_fraction) * k)))
        success_fraction = (
            float(getattr(self.sac_cfg, "flat_refine_success_sample_fraction", 0.25))
            if self.flat_refine_mode
            else float(self.sac_cfg.success_sample_fraction)
        )
        n_pos = min(
            len(positives),
            max(0, int(round(success_fraction * k)) - n_bc),
        )
        batch = []
        selected_ids: set[int] = set()
        if n_bc > 0:
            chosen = random.sample(bc_items, n_bc)
            batch.extend(chosen)
            selected_ids.update(id(item) for item in chosen)
        if n_pos > 0:
            pool = [item for item in positives if id(item) not in selected_ids]
            chosen = random.sample(pool, min(n_pos, len(pool))) if pool else []
            batch.extend(chosen)
            selected_ids.update(id(item) for item in chosen)
        remaining_pool = [item for item in items if id(item) not in selected_ids]
        if len(batch) < k:
            if len(remaining_pool) >= k - len(batch):
                batch.extend(random.sample(remaining_pool, k - len(batch)))
            else:
                batch.extend(remaining_pool)
                batch.extend(random.choices(items, k=k - len(batch)))
        return _collate(batch)

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(list(self.buffer), f)
        print(f"  [buffer] saved {len(self.buffer)} transitions -> {path}")

    def load(self, path: str):
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.buffer = deque(data, maxlen=self.capacity)
        print(f"  [buffer] loaded {len(self.buffer)} transitions <- {path}")

    def stats(self) -> dict[str, float]:
        items = list(self.buffer)
        n = len(items)
        if n == 0:
            return {
                "replay_positive_fraction": 0.0,
                "replay_gate4plus_fraction": 0.0,
                "replay_gate5_fraction": 0.0,
                "replay_gate_level_mean": 0.0,
                "replay_bc_fraction": 0.0,
                "replay_bc_success_fraction": 0.0,
                "replay_bc_anti_release_fraction": 0.0,
                "replay_terminal_fraction": 0.0,
                "replay_release_action_fraction": 0.0,
                "replay_mean_reward": 0.0,
                "replay_bc_zero_audio_fraction": 0.0,
                "replay_flat_refine_mode": float(self.flat_refine_mode),
            }
        positive_n = sum(1 for item in items if _is_audio_positive(item))
        gate_levels = [_gate_level(item) for item in items if _gate_level(item) is not None]
        gate4plus_n = sum(1 for level in gate_levels if level >= 4)
        gate5_n = sum(1 for level in gate_levels if level >= 5)
        bc_n = sum(1 for item in items if _is_bc_demo(item))
        bc_success_n = sum(1 for item in items if _is_bc_success(item))
        bc_anti_release_n = sum(1 for item in items if _is_bc_anti_release(item))
        terminal_n = sum(1 for item in items if bool(item.get("done", False)))
        release_n = sum(
            1
            for item in items
            if np.asarray(item.get("action", []), dtype=np.float32).size > 0
            and float(np.asarray(item["action"], dtype=np.float32)[-1]) > 0.0
        )
        bc_zero_audio_n = sum(
            1
            for item in items
            if _is_bc_demo(item)
            and float(np.max(np.abs(item.get("obs", {}).get("audio", 0.0)))) < 1e-6
        )
        rewards = [float(item.get("reward", 0.0)) for item in items]
        return {
            "replay_positive_fraction": float(positive_n / n),
            "replay_gate4plus_fraction": float(gate4plus_n / max(1, len(gate_levels))),
            "replay_gate5_fraction": float(gate5_n / max(1, len(gate_levels))),
            "replay_gate_level_mean": float(np.mean(gate_levels)) if gate_levels else 0.0,
            "replay_bc_fraction": float(bc_n / n),
            "replay_bc_success_fraction": float(bc_success_n / max(1, bc_n)),
            "replay_bc_anti_release_fraction": float(bc_anti_release_n / max(1, bc_n)),
            "replay_terminal_fraction": float(terminal_n / n),
            "replay_release_action_fraction": float(release_n / n),
            "replay_mean_reward": float(np.mean(rewards)),
            "replay_bc_zero_audio_fraction": float(bc_zero_audio_n / max(1, bc_n)),
            "replay_flat_refine_mode": float(self.flat_refine_mode),
        }


def _copy_obs(obs: dict) -> dict:
    return {
        "visual": np.asarray(obs["visual"], dtype=np.uint8).copy(),
        "audio": np.asarray(
            obs.get("audio", np.zeros((TASK_CFG.frame_stack, TASK_CFG.audio_obs_dim), dtype=np.float32)),
            dtype=np.float32,
        ).copy(),
        "state": np.asarray(obs["state"], dtype=np.float32).copy(),
        "gripper": np.asarray(obs["gripper"], dtype=np.float32).copy(),
    }


def _is_audio_positive(item: dict[str, Any]) -> bool:
    gate_level = _gate_level(item)
    if gate_level is not None:
        return gate_level >= 4
    info = item.get("info") or {}
    metrics = info.get("placement_metrics") or {}
    if bool(metrics.get("success", False)):
        return True
    audio = info.get("audio_reward") or {}
    return (
        bool(audio.get("stable", audio.get("flat", False)))
        and bool(audio.get("gentle", False))
        and int(audio.get("event_count", 0) or 0) == 1
        and bool(metrics.get("mujoco_stable", metrics.get("stable", False)))
    )


def _gate_level(item: dict[str, Any]) -> int | None:
    info = item.get("info") or {}
    for source in (
        info,
        info.get("placement_metrics") or {},
        info.get("gate_reward") or {},
        info.get("audio_reward") or {},
    ):
        if "gate_level" not in source:
            continue
        try:
            return int(source.get("gate_level"))
        except (TypeError, ValueError):
            return None
    return None


def _gate_fail_reason(info: dict[str, Any]) -> str | None:
    for source in (
        info,
        info.get("placement_metrics") or {},
        info.get("gate_reward") or {},
        info.get("audio_reward") or {},
    ):
        reason = source.get("gate_fail_reason") if isinstance(source, dict) else None
        if reason:
            return str(reason)
    return None


def _is_bc_demo(item: dict[str, Any]) -> bool:
    info = item.get("info") or {}
    return bool(info.get("bc_demo", False))


def _is_bc_success(item: dict[str, Any]) -> bool:
    info = item.get("info") or {}
    return bool(info.get("bc_demo", False)) and bool(info.get("demo_success", False))


def _is_bc_anti_release(item: dict[str, Any]) -> bool:
    info = item.get("info") or {}
    return bool(info.get("bc_demo", False)) and str(info.get("bc_role", "")).startswith("audio_anti_release")


def _bc_target_action(item: dict[str, Any]) -> np.ndarray:
    info = item.get("info") or {}
    target = info.get("bc_target_action")
    if target is None:
        target = item["action"]
    return np.asarray(target, dtype=np.float32).copy()


def _collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    obs_batch = {
        "visual": np.stack([b["obs"]["visual"] for b in batch]),
        "audio": np.stack(
            [
                b["obs"].get(
                    "audio",
                    np.zeros((TASK_CFG.frame_stack, TASK_CFG.audio_obs_dim), dtype=np.float32),
                )
                for b in batch
            ]
        ).astype(np.float32),
        "state": np.stack([b["obs"]["state"] for b in batch]),
        "gripper": np.stack([b["obs"]["gripper"] for b in batch]),
    }
    next_obs_batch = {
        "visual": np.stack([b["next_obs"]["visual"] for b in batch]),
        "audio": np.stack(
            [
                b["next_obs"].get(
                    "audio",
                    np.zeros((TASK_CFG.frame_stack, TASK_CFG.audio_obs_dim), dtype=np.float32),
                )
                for b in batch
            ]
        ).astype(np.float32),
        "state": np.stack([b["next_obs"]["state"] for b in batch]),
        "gripper": np.stack([b["next_obs"]["gripper"] for b in batch]),
    }
    return {
        "obs": obs_batch,
        "action": np.stack([b["action"] for b in batch]).astype(np.float32),
        "bc_action": np.stack([_bc_target_action(b) for b in batch]).astype(np.float32),
        "reward": np.array([b["reward"] for b in batch], dtype=np.float32),
        "next_obs": next_obs_batch,
        "done": np.array([b["done"] for b in batch], dtype=np.float32),
        "demo": np.array([_is_bc_demo(b) for b in batch], dtype=np.float32),
        "her": np.array([bool((b.get("info") or {}).get("her", False)) for b in batch], dtype=np.float32),
    }
