"""Shared pure-NumPy CEM refiners for simulation (sac_train) and real-robot adaptation.

Provides:
- GentleCEMRefiner: Stage-1 2D (delta_z, release_gate) residual search.
- LocalCEMRefiner: Stage-2 4D (delta_z, roll, pitch, release_gate) residual search.
"""

from __future__ import annotations

import math
import random

import numpy as np

__all__ = ["LocalCEMRefiner", "GentleCEMRefiner"]


class LocalCEMRefiner:
    """Episode-level active-action residual search for stable-stage refinement.

    Flatness is scored from generated placement audio plus indirect
    post-release stability signals. Direct simulator pose angles are diagnostic
    only and are not used by this refiner.
    """

    def __init__(self, cfg: SACConfig):
        self.cfg = cfg
        self.action_dim = max(1, int(getattr(cfg, "cem_refine_action_dim", 4)))
        self.enabled = bool(getattr(cfg, "cem_refine_enable", False))
        self.active = False
        self.mean = np.zeros(self.action_dim, dtype=np.float32)
        init_std = float(getattr(cfg, "cem_refine_init_std", 0.20))
        self.std = np.full(self.action_dim, init_std, dtype=np.float32)
        self.pending: dict[int, np.ndarray] = {}
        self.history: list[dict] = []
        self.archive: list[dict] = []
        self.best_residual: np.ndarray | None = None
        self.best_score = float("inf")
        self.best_candidate: dict | None = None
        self.best_candidate_hits = 0
        self.best_attempt_window: list[bool] = []
        self.explore_boost = 1.0
        self.update_count = 0

    def reset(self):
        self.active = False
        self.mean[:] = 0.0
        init_std = float(getattr(self.cfg, "cem_refine_init_std", 0.20))
        self.std[:] = np.clip(
            init_std,
            float(getattr(self.cfg, "cem_refine_min_std", 0.03)),
            float(getattr(self.cfg, "cem_refine_max_std", 0.35)),
        )
        self.pending.clear()
        self.history.clear()
        self.archive.clear()
        self.best_residual = None
        self.best_score = float("inf")
        self.best_candidate = None
        self.best_candidate_hits = 0
        self.best_attempt_window.clear()
        self.explore_boost = 1.0
        self.update_count = 0

    def activate(self, *, reset: bool = False):
        if not self.enabled:
            return
        if reset:
            self.reset()
        self.active = True

    def sample(self, ep: int, count: int) -> np.ndarray | None:
        if not self.enabled or not self.active or count <= 0:
            return None
        max_residual = float(getattr(self.cfg, "cem_refine_max_residual", 0.50))
        residuals = self._sample_mixture(count, max_residual)
        for offset, residual in enumerate(residuals):
            self.pending[int(ep) + offset] = residual.copy()
        return residuals

    def sample_for_episodes(self, episodes: list[int]) -> dict[int, np.ndarray]:
        if not episodes:
            return {}
        if not self.enabled or not self.active:
            return {}
        max_residual = float(getattr(self.cfg, "cem_refine_max_residual", 0.50))
        residuals = self._sample_mixture(len(episodes), max_residual)
        out: dict[int, np.ndarray] = {}
        for ep, residual in zip(episodes, residuals):
            ep_i = int(ep)
            self.pending[ep_i] = residual.copy()
            out[ep_i] = residual.copy()
        return out

    def get(self, ep: int) -> np.ndarray | None:
        residual = self.pending.get(int(ep))
        return None if residual is None else residual.astype(np.float32, copy=True)

    def shift_residuals(self, delta_residual: np.ndarray) -> None:
        """Shift CEM residuals inversely to actor updates so actor + residual stays invariant."""
        if not self.enabled or not self.active:
            return
        delta = np.asarray(delta_residual, dtype=np.float32).reshape(-1)
        if delta.size != self.action_dim or not np.all(np.isfinite(delta)):
            return
        if float(np.max(np.abs(delta))) < 1e-8:
            return
        max_residual = float(getattr(self.cfg, "cem_refine_max_residual", 0.50))
        self.mean = np.clip(self.mean - delta, -max_residual, max_residual).astype(np.float32)
        if self.best_residual is not None:
            self.best_residual = np.clip(
                self.best_residual - delta, -max_residual, max_residual
            ).astype(np.float32)
        for ep_key in list(self.pending.keys()):
            self.pending[ep_key] = np.clip(
                self.pending[ep_key] - delta, -max_residual, max_residual
            ).astype(np.float32)
        for entry in self.archive:
            if isinstance(entry.get("residual"), np.ndarray):
                entry["residual"] = np.clip(
                    entry["residual"] - delta, -max_residual, max_residual
                ).astype(np.float32)
        for entry in self.history[-32:]:
            if isinstance(entry.get("residual"), np.ndarray):
                entry["residual"] = np.clip(
                    entry["residual"] - delta, -max_residual, max_residual
                ).astype(np.float32)

    def _coerce_residual(self, value) -> np.ndarray:
        src = np.asarray(value, dtype=np.float32).reshape(-1)
        out = np.zeros(self.action_dim, dtype=np.float32)
        out[:min(len(src), self.action_dim)] = src[:self.action_dim]
        return out

    def update_from_audio_result(self, ep: int, payload: dict) -> dict | None:
        residual = self.pending.pop(int(ep), None)
        if residual is None or not self.enabled or not self.active:
            return None
        components = self._score_components(payload)
        if bool(getattr(self.cfg, "cem_rank_by_audio_reward", True)):
            reward = payload.get("terminal_reward", payload.get("reward"))
            if reward is not None and np.isfinite(float(reward)):
                score = -float(reward)
                # Pure-audio tie-breaker once clipped reward saturates near 20.0
                # (1 valid event, gentle & stable): prefer quieter impact/tail.
                if (
                    float(reward) >= 19.5
                    and self._event_count(payload) == 1
                    and bool(payload.get("gentle", False))
                    and bool(payload.get("stable", False))
                ):
                    imp = components.get("impact_db")
                    tail = payload.get("tail_db")
                    if imp is not None and np.isfinite(float(imp)):
                        score += 0.05 * max(-12.0, min(0.0, float(imp) + 16.2))
                    if tail is not None and np.isfinite(float(tail)):
                        score += 0.005 * max(-40.0, min(0.0, float(tail) + 20.0))
                    # Soft joint-limit avoidance barrier on the saturated R_audio=20
                    # plateau (uses only robot-own wrist angle and action norm, zero
                    # object pose): pulls commands off the +-30 deg stop into the
                    # safe interior (<= 21.5 deg, effort <= 0.35), then flattens to
                    # zero slope so acoustics govern interior refinement without
                    # pushing trajectories onto the under-leveled cliff edge.
                    wrist_deg = payload.get("commanded_wrist_tilt_deg")
                    if wrist_deg is not None and np.isfinite(float(wrist_deg)):
                        wrist_excess = max(0.0, float(wrist_deg) - 21.5) / 8.5
                        score -= 0.25 * max(0.0, 1.0 - min(1.0, wrist_excess))
                    effort = payload.get("mean_tilt_action_norm")
                    if effort is not None and np.isfinite(float(effort)):
                        effort_excess = max(0.0, float(effort) - 0.35) / 0.65
                        score -= 0.20 * max(0.0, 1.0 - min(1.0, effort_excess))
            else:
                score = self._score_from_components(components)
        else:
            score = self._score_from_components(components)
        item = {
            "ep": int(ep),
            "residual": residual.astype(np.float32, copy=True),
            "score": float(score),
            "flat_score": float(score),
            "event_count": self._event_count(payload),
            "tail_ring": self._tail_ring(payload),
            "late_energy_ratio": components["late_energy_ratio"],
            "secondary_peak_score": components["secondary_peak_score"],
            "tail_decay_score": components["tail_decay_score"],
            "settle_time_score": components["settle_time_score"],
            "post_contact_extra": components["post_contact_extra"],
            "final_angvel": components["final_angvel"],
            "xy_slip": components["xy_slip"],
            "post_release_bounce_mm": components["post_release_bounce_mm"],
            "flat_audio_score": components["flat_audio_score"],
            "impact_db": components["impact_db"],
            "gentle_ok": bool(components["gentle_ok"]),
            "score_components": components,
            "released": bool(payload.get("released", False)),
            "has_contact": bool(self._event_count(payload) > 0),
        }
        ignore_reason = self._ignore_reason(item)
        if ignore_reason is not None:
            item["cem_ignored"] = True
            item["cem_ignore_reason"] = ignore_reason
            item["cem_updated"] = False
            item["cem_jumped_to_best"] = False
            if self.best_residual is not None and ignore_reason in {
                "no_release",
                "no_contact",
                "impact_abnormally_quiet",
            }:
                if float(np.linalg.norm(item["residual"] - self.best_residual)) <= 0.25:
                    self.best_attempt_window.append(False)
                    if len(self.best_attempt_window) > 8:
                        self.best_attempt_window = self.best_attempt_window[-8:]
                    if (
                        len(self.best_attempt_window) >= 6
                        and sum(not ok for ok in self.best_attempt_window) >= 4
                    ):
                        self._demote_best(item)
            item["cem_archive_size"] = int(len(self.archive))
            item["cem_best_flat_score"] = self.best_score_value()
            return item
        if self.best_residual is not None:
            dist_to_best = float(np.linalg.norm(item["residual"] - self.best_residual))
            if dist_to_best <= 0.25:
                reward_ranked = bool(getattr(self.cfg, "cem_rank_by_audio_reward", True))
                if reward_ranked and np.isfinite(self.best_score) and float(self.best_score) <= -19.5:
                    attempt_ok = float(item.get("score", 0.0)) <= -18.0
                else:
                    attempt_ok = not (reward_ranked and float(item.get("score", 0.0)) >= 10.0)
                self.best_attempt_window.append(bool(attempt_ok))
                if len(self.best_attempt_window) > 8:
                    self.best_attempt_window = self.best_attempt_window[-8:]
                if (
                    len(self.best_attempt_window) >= 6
                    and sum(not ok for ok in self.best_attempt_window) >= 4
                ):
                    self._demote_best(item)
                elif (
                    reward_ranked
                    and dist_to_best <= 0.06
                    and attempt_ok
                    and np.isfinite(self.best_score)
                    and float(item["score"]) <= -19.5
                    and float(item["score"]) > float(self.best_score)
                ):
                    # Gently refresh plateau score on close plateau re-evals without
                    # allowing a single outlier to wipe out an optimal basin.
                    self.best_score = float(0.85 * float(self.best_score) + 0.15 * float(item["score"]))
        self.history.append(item)
        self._maybe_add_archive(item)
        jumped_to_best = self._maybe_jump_to_best(item)
        update_every = max(2, int(getattr(self.cfg, "cem_refine_update_every", 8)))
        if jumped_to_best or len(self.history) < update_every:
            if jumped_to_best:
                self.update_count += 1
                item["cem_updated"] = True
                item["cem_archive_size"] = int(len(self.archive))
                item["cem_best_flat_score"] = self.best_score_value()
            item["cem_jumped_to_best"] = bool(jumped_to_best)
            return item

        recent = self.history[-update_every:]
        elite_n = max(1, int(np.ceil(len(recent) * float(getattr(self.cfg, "cem_refine_elite_frac", 0.35)))))
        recent_elites = sorted(recent, key=lambda x: float(x["score"]))[:elite_n]
        archive_n = int(round(elite_n * float(np.clip(getattr(self.cfg, "cem_refine_archive_sample_frac", 0.35), 0.0, 2.0))))
        archive_elites = sorted(self.archive, key=lambda x: float(x["score"]))[:archive_n]
        elites = sorted(recent_elites + archive_elites, key=lambda x: float(x["score"]))[: max(1, elite_n + archive_n)]
        elite_residuals = np.stack([x["residual"] for x in elites]).astype(np.float32)
        elite_mean = elite_residuals.mean(axis=0)
        elite_std = elite_residuals.std(axis=0)
        min_std = float(getattr(self.cfg, "cem_refine_min_std", 0.03))
        max_std = float(getattr(self.cfg, "cem_refine_max_std", 0.35))
        elite_std = np.clip(elite_std, min_std, max_std).astype(np.float32)
        smoothing = float(np.clip(getattr(self.cfg, "cem_refine_smoothing", 0.45), 0.0, 1.0))
        max_residual = float(getattr(self.cfg, "cem_refine_max_residual", 0.50))
        self.mean = np.clip(
            (1.0 - smoothing) * self.mean + smoothing * elite_mean,
            -max_residual,
            max_residual,
        ).astype(np.float32)
        self.std = np.clip((1.0 - smoothing) * self.std + smoothing * elite_std, min_std, max_std).astype(np.float32)
        self._pull_back_to_archive_if_bad_window(recent)
        self._boost_std_if_stalled()
        self._clamp_locked_std()
        self._anchor_to_best()
        self.update_count += 1
        item["cem_updated"] = True
        item["cem_jumped_to_best"] = bool(jumped_to_best)
        item["cem_elite_score"] = float(np.mean([x["score"] for x in elites]))
        item["cem_archive_size"] = int(len(self.archive))
        item["cem_best_flat_score"] = self.best_score_value()
        return item

    def _progressive_reward_std(self, score: float | None = None) -> float:
        """Progressively tighten local search radius around best_residual as R_audio improves."""
        val = self.best_score_value() if score is None else float(score)
        if not np.isfinite(val):
            return float(getattr(self.cfg, "cem_refine_init_std", 0.30))
        best_r = -float(val)
        if best_r < 12.0:
            return 0.24
        if best_r < 16.5:
            return 0.14
        if best_r < 19.5:
            return 0.08
        return 0.055

    def _sample_mixture(self, count: int, max_residual: float) -> np.ndarray:
        residuals = np.empty((count, self.action_dim), dtype=np.float32)
        reward_ranked = bool(getattr(self.cfg, "cem_rank_by_audio_reward", True))
        if reward_ranked and self.best_residual is not None:
            # Progressive best-centered stratified search: rapidly move the search
            # region to the best sample and probe tightly + locally around it so
            # every 4-candidate batch climbs monotonically toward R_audio = 20.
            best_r = -float(self.best_score_value()) if np.isfinite(self.best_score_value()) else -12.0
            base_std = self._progressive_reward_std() * float(max(1.0, self.explore_boost))
            base_std = float(np.clip(base_std, 0.015, 0.32))
            locked = self._best_is_locked()
            if best_r < 12.0:
                multipliers = (0.50, 0.90, 1.25, 1.80)
            elif best_r < 19.5:
                multipliers = (0.45, 0.85, 1.10, 1.60)
            else:
                multipliers = (0.40, 1.80, 1.00, 1.60)
            for idx in range(count):
                if best_r >= 19.0 and count >= 4 and idx == count - 2:
                    # Half-shrunk probe: lets CEM smoothly shrink best_residual
                    # toward zero as the SAC actor absorbs the learned policy.
                    residuals[idx] = np.random.normal(
                        0.5 * self.best_residual,
                        max(base_std, 0.05),
                        size=self.action_dim,
                    ).astype(np.float32)
                elif best_r >= 19.0 and count >= 4 and idx == count - 1:
                    # Exact zero-residual probe: evaluates the bare actor directly
                    # so CEM snaps to zero once the actor achieves the same optimum.
                    residuals[idx] = np.zeros(self.action_dim, dtype=np.float32)
                elif not locked and idx == count - 1 and self.archive and random.random() < 0.30:
                    residuals[idx] = self._sample_archive_residual()
                else:
                    scale = multipliers[idx % len(multipliers)]
                    residuals[idx] = np.random.normal(
                        self.best_residual,
                        base_std * scale,
                        size=self.action_dim,
                    ).astype(np.float32)
            self.explore_boost = 1.0
            return np.clip(residuals, -max_residual, max_residual).astype(np.float32)

        global_prob = float(np.clip(getattr(self.cfg, "cem_refine_global_sample_prob", 0.25), 0.0, 1.0))
        archive_prob = float(np.clip(getattr(self.cfg, "cem_refine_archive_sample_prob", 0.65), 0.0, 1.0))
        best_prob = 0.0
        if self.best_residual is not None:
            locked = self._best_is_locked()
            best_prob_key = (
                "cem_refine_best_local_sample_prob"
                if locked
                else "cem_refine_prelock_best_local_sample_prob"
            )
            best_prob = float(np.clip(getattr(self.cfg, best_prob_key, 0.0), 0.0, 1.0))
            if not locked:
                global_prob = max(
                    global_prob,
                    float(np.clip(getattr(self.cfg, "cem_refine_prelock_global_sample_prob", 0.10), 0.0, 1.0)),
                )
            global_prob = min(global_prob, max(0.0, 1.0 - best_prob))
        archive_prob = min(archive_prob, max(0.0, 1.0 - best_prob - global_prob))
        global_std = float(getattr(self.cfg, "cem_refine_max_residual", 0.50)) * 0.75
        current_std = self.std * float(max(1.0, self.explore_boost))
        for idx in range(count):
            u = random.random()
            if self.best_residual is not None and u < best_prob:
                local_std_key = (
                    "cem_refine_best_local_std"
                    if self._best_is_locked()
                    else "cem_refine_prelock_best_local_std"
                )
                local_std = float(getattr(self.cfg, local_std_key, 0.025))
                residuals[idx] = np.random.normal(self.best_residual, local_std, size=self.action_dim).astype(np.float32)
            elif u < best_prob + global_prob:
                residuals[idx] = np.random.normal(0.0, global_std, size=self.action_dim).astype(np.float32)
            elif self.archive and u < best_prob + global_prob + archive_prob:
                residuals[idx] = self._sample_archive_residual()
            else:
                residuals[idx] = np.random.normal(self.mean, current_std, size=self.action_dim).astype(np.float32)
        self.explore_boost = 1.0
        return np.clip(residuals, -max_residual, max_residual).astype(np.float32)

    def _sample_archive_residual(self) -> np.ndarray:
        ranked = sorted(self.archive, key=lambda x: float(x["score"]))
        pool = ranked[: max(1, min(len(ranked), 8))]
        best_score = self.best_score_value()
        target = float(getattr(self.cfg, "flat_cem_target_score", 0.15))
        base_std = float(getattr(self.cfg, "cem_refine_archive_local_std", 0.075))
        min_local_std = float(getattr(self.cfg, "cem_refine_archive_local_std_min", 0.035))
        if np.isfinite(best_score):
            progress = float(np.clip((best_score - target) / max(1e-6, 2.0 - target), 0.0, 1.0))
            local_std = min_local_std + progress * max(0.0, base_std - min_local_std)
        else:
            local_std = base_std
        center = self.best_residual if self.best_residual is not None and random.random() < 0.90 else random.choice(pool)["residual"]
        return np.random.normal(center, local_std, size=self.action_dim).astype(np.float32)

    def _maybe_add_archive(self, item: dict):
        if self._ignore_reason(item) is not None:
            return
        score = float(item.get("flat_score", 1e9))
        if not np.isfinite(score):
            return
        if bool(getattr(self.cfg, "cem_rank_by_audio_reward", True)):
            margin = float(getattr(self.cfg, "cem_refine_reward_archive_margin", 6.0))
        else:
            margin = float(getattr(self.cfg, "cem_refine_archive_tilt_margin_deg", 2.0))
        best = self.best_score_value()
        if np.isfinite(best) and score > best + margin:
            return
        stored = dict(item)
        stored["residual"] = item["residual"].astype(np.float32, copy=True)
        self.archive.append(stored)
        max_size = max(1, int(getattr(self.cfg, "cem_refine_archive_size", 48)))
        self.archive = sorted(self.archive, key=lambda x: float(x["score"]))[:max_size]

    def _maybe_jump_to_best(self, item: dict) -> bool:
        if self._ignore_reason(item) is not None:
            return False
        score = float(item.get("flat_score", 1e9))
        if not np.isfinite(score):
            return False
        improve = float(getattr(self.cfg, "flat_cem_best_jump_improve_score", 0.10))
        is_zero_probe = (
            bool(getattr(self.cfg, "cem_rank_by_audio_reward", True))
            and float(np.linalg.norm(item["residual"])) < 1e-6
            and np.isfinite(self.best_score)
            and float(self.best_score) <= -19.5
            and score <= -20.0
            and score <= float(self.best_score) + 0.015
        )
        if not is_zero_probe and score >= self.best_score - improve:
            return False
        confirm_n = max(1, int(getattr(self.cfg, "flat_cem_best_confirm_n", 1)))
        if confirm_n > 1 and np.isfinite(self.best_score):
            residual = item["residual"].astype(np.float32, copy=True)
            staged = self.best_candidate
            dist_limit = float(getattr(self.cfg, "flat_cem_best_confirm_residual_dist", 0.18))
            score_gap = float(getattr(self.cfg, "flat_cem_best_confirm_score_gap", 0.20))
            if staged is None:
                self.best_candidate = dict(item)
                self.best_candidate["residual"] = residual
                self.best_candidate_hits = 1
                return False
            staged_residual = self._coerce_residual(staged.get("residual"))
            staged_score = float(staged.get("flat_score", 1e9))
            close = (
                float(np.linalg.norm(residual - staged_residual)) <= dist_limit
                and abs(float(score) - staged_score) <= score_gap
            )
            if not close:
                self.best_candidate = dict(item)
                self.best_candidate["residual"] = residual
                self.best_candidate_hits = 1
                return False
            self.best_candidate_hits += 1
            if self.best_candidate_hits < confirm_n:
                return False
        self.best_score = float(score)
        self.best_residual = item["residual"].astype(np.float32, copy=True)
        self.best_candidate = None
        self.best_candidate_hits = 0
        self.best_attempt_window.clear()
        max_residual = float(getattr(self.cfg, "cem_refine_max_residual", 0.50))
        self.mean = np.clip(self.best_residual, -max_residual, max_residual).astype(np.float32)
        locked = self._best_is_locked(score)
        if bool(getattr(self.cfg, "cem_rank_by_audio_reward", True)):
            jump_std = self._progressive_reward_std(score)
        else:
            jump_std = float(
                getattr(
                    self.cfg,
                    "cem_refine_best_jump_std" if locked else "cem_refine_prelock_jump_std",
                    0.10,
                )
            )
        min_std = float(getattr(self.cfg, "cem_refine_min_std", 0.03))
        max_std = float(getattr(self.cfg, "cem_refine_max_std", 0.35))
        if locked:
            max_std = min(max_std, float(getattr(self.cfg, "cem_refine_locked_max_std", 0.12)))
        self.std = np.full(self.action_dim, np.clip(jump_std, min_std, max_std), dtype=np.float32)
        self._anchor_to_best()
        self.explore_boost = 1.0
        return True

    def _demote_best(self, trigger_item: dict) -> None:
        """Drop a brittle best_residual when recent attempts near it repeatedly fail to release."""
        if self.best_residual is not None:
            demoted = self.best_residual.copy()
            self.archive = [
                a for a in self.archive
                if float(np.linalg.norm(a["residual"] - demoted)) > 0.25
            ]
        self.best_attempt_window.clear()
        self.best_candidate = None
        self.best_candidate_hits = 0
        if self.archive:
            promoted = min(self.archive, key=lambda x: float(x["score"]))
            self.best_residual = promoted["residual"].astype(np.float32, copy=True)
            self.best_score = float(promoted["score"])
            self.mean = self.best_residual.copy()
        else:
            self.best_residual = None
            self.best_score = float("inf")
            self.mean[:] = 0.0
        self.explore_boost = max(float(self.explore_boost), 1.5)
        trigger_item["cem_demoted_best"] = True

    def _ignore_reason(self, item: dict) -> str | None:
        if not bool(item.get("released", False)):
            return "no_release"
        if not bool(item.get("has_contact", False)):
            return "no_contact"
        impact_db = item.get("impact_db")
        if impact_db is not None and np.isfinite(float(impact_db)):
            if float(impact_db) < float(getattr(self.cfg, "audio_min_valid_impact_db", -21.0)):
                return "impact_abnormally_quiet"
        if (
            not bool(getattr(self.cfg, "cem_rank_by_audio_reward", True))
            and not bool(item.get("gentle_ok", False))
        ):
            return "not_gentle"
        score = float(item.get("flat_score", 1e9))
        if not np.isfinite(score):
            return "bad_score"
        return None

    def _pull_back_to_archive_if_bad_window(self, recent: list[dict]):
        if not self.archive or not recent:
            return
        scores = [
            float(item.get("flat_score", 1e9))
            for item in recent
            if bool(item.get("released", False)) and bool(item.get("has_contact", False))
        ]
        if not scores:
            return
        if bool(getattr(self.cfg, "cem_rank_by_audio_reward", True)):
            bad_score = float(getattr(self.cfg, "cem_refine_reward_bad_window_score", -2.0))
        else:
            bad_score = float(getattr(self.cfg, "flat_cem_bad_window_score", 1.20))
        if float(np.median(scores)) < bad_score:
            return
        best = sorted(self.archive, key=lambda x: float(x["score"]))[: max(1, min(6, len(self.archive)))]
        best_residuals = np.stack([x["residual"] for x in best]).astype(np.float32)
        best_mean = best_residuals.mean(axis=0)
        pull = float(np.clip(getattr(self.cfg, "cem_refine_archive_pull", 0.70), 0.0, 1.0))
        max_residual = float(getattr(self.cfg, "cem_refine_max_residual", 0.50))
        self.mean = np.clip((1.0 - pull) * self.mean + pull * best_mean, -max_residual, max_residual).astype(np.float32)

    def _boost_std_if_stalled(self):
        if not self.archive:
            return
        reward_ranked = bool(getattr(self.cfg, "cem_rank_by_audio_reward", True))
        if not reward_ranked and self.best_residual is not None:
            return
        window = 16 if reward_ranked else max(4, int(getattr(self.cfg, "cem_refine_stall_window", 24)))
        recent = [
            item
            for item in self.history[-window:]
            if bool(item.get("released", False)) and bool(item.get("has_contact", False))
        ]
        if len(recent) < max(4, window // 2):
            return
        if bool(getattr(self.cfg, "cem_rank_by_audio_reward", True)):
            target = float(getattr(self.cfg, "cem_refine_reward_target_score", -19.0))
            lock_threshold = float(getattr(self.cfg, "cem_refine_reward_lock_score", -18.0))
        else:
            target = float(getattr(self.cfg, "flat_cem_target_score", 0.15))
            lock_threshold = float(getattr(self.cfg, "flat_cem_lock_score", 0.50))
        best = self.best_score_value()
        if best <= target:
            return
        improve = float(getattr(self.cfg, "cem_refine_stall_improve_deg", 0.25))
        recent_best = min(float(item.get("flat_score", 1e9)) for item in recent)
        archive_best_before_recent = float("inf")
        recent_eps = {int(item.get("ep", -1)) for item in recent}
        older = [item for item in self.archive if int(item.get("ep", -2)) not in recent_eps]
        if older:
            archive_best_before_recent = min(float(item.get("flat_score", 1e9)) for item in older)
        if not np.isfinite(archive_best_before_recent):
            return
        if recent_best <= archive_best_before_recent - improve:
            return
        boost = float(getattr(self.cfg, "cem_refine_stall_std_boost", 1.45))
        if reward_ranked or best <= lock_threshold:
            self.explore_boost = min(max(self.explore_boost, boost), 2.0)
            if best <= lock_threshold:
                return
        max_std = float(getattr(self.cfg, "cem_refine_max_std", 0.35))
        self.std = np.clip(self.std * boost, float(getattr(self.cfg, "cem_refine_min_std", 0.03)), max_std).astype(np.float32)

    def _clamp_locked_std(self):
        if not self._best_is_locked():
            return
        max_std = float(getattr(self.cfg, "cem_refine_locked_max_std", 0.12))
        min_std = float(getattr(self.cfg, "cem_refine_archive_local_std_min", 0.025))
        self.std = np.clip(self.std, min_std, max_std).astype(np.float32)

    def _anchor_to_best(self):
        if self.best_residual is None:
            return
        pull_key = (
            "cem_refine_best_anchor_pull"
            if self._best_is_locked()
            else "cem_refine_prelock_anchor_pull"
        )
        pull = float(np.clip(getattr(self.cfg, pull_key, 0.90), 0.0, 1.0))
        max_residual = float(getattr(self.cfg, "cem_refine_max_residual", 0.50))
        self.mean = np.clip(
            (1.0 - pull) * self.mean + pull * self.best_residual,
            -max_residual,
            max_residual,
        ).astype(np.float32)
        if self._best_is_locked():
            max_std = float(getattr(self.cfg, "cem_refine_locked_max_std", 0.040))
            min_std = float(getattr(self.cfg, "cem_refine_archive_local_std_min", 0.025))
            self.std = np.clip(self.std, min_std, max_std).astype(np.float32)

    def _best_is_locked(self, score: float | None = None) -> bool:
        value = self.best_score_value() if score is None else float(score)
        if bool(getattr(self.cfg, "cem_rank_by_audio_reward", True)):
            lock_threshold = float(getattr(self.cfg, "cem_refine_reward_lock_score", -18.0))
        else:
            lock_threshold = float(getattr(self.cfg, "flat_cem_lock_score", 0.50))
        return bool(np.isfinite(value) and value <= lock_threshold)

    def best_score_value(self) -> float:
        if np.isfinite(self.best_score):
            return float(self.best_score)
        if not self.archive:
            return float("inf")
        return float(min(float(item.get("flat_score", 1e9)) for item in self.archive))

    def _event_count(self, payload: dict) -> int:
        """Effective placement-sound count from the audio payload (1 = flat)."""
        for key in ("effective_audio_event_count", "audio_event_count", "event_count"):
            val = payload.get(key)
            if val is not None:
                try:
                    return int(val)
                except (TypeError, ValueError):
                    continue
        return 0

    def _tail_ring(self, payload: dict) -> float:
        """Continuous tail-ring energy in [0,1]: a tilted object rocks/rolls and
        leaves a louder, longer tail. Complements the discrete event count.

        Uses flat-CEM-specific tail thresholds (the generated tail sits ~-43 dB,
        far below the global gentle tail band, which would clip this to 0)."""
        tail_db = payload.get("tail_db")
        if tail_db is None:
            return 0.0
        try:
            tail_db = float(tail_db)
        except (TypeError, ValueError):
            return 0.0
        if not np.isfinite(tail_db):
            return 0.0
        quiet = float(getattr(self.cfg, "flat_cem_tail_quiet_db", -44.0))
        loud = float(getattr(self.cfg, "flat_cem_tail_loud_db", -41.0))
        return float(np.clip((tail_db - quiet) / max(loud - quiet, 1e-6), 0.0, 1.0))

    def _score_components(self, payload: dict) -> dict[str, float | bool | None]:
        bad = float(getattr(self.cfg, "cem_refine_bad_penalty", 20.0))
        impact_db = self._float_or_missing(payload.get("impact_db"), missing=float("nan"))
        impact_db_log = float(impact_db) if np.isfinite(impact_db) else None
        quiet_db = float(getattr(self.cfg, "audio_best_max_impact_db", -15.7))
        gentle_ok = bool(np.isfinite(impact_db) and impact_db <= quiet_db)
        if not bool(payload.get("released", False)):
            return {
                "bad_penalty": bad * 2.0,
                "extra_events": 0.0,
                "tail_ring": 1.0,
                "late_energy_ratio": 1.0,
                "secondary_peak_score": 1.0,
                "tail_decay_score": 1.0,
                "settle_time_score": 1.0,
                "post_contact_extra": 1.0,
                "final_angvel": 0.0,
                "xy_slip": 0.0,
                "post_release_bounce_mm": 0.0,
                "flat_audio_score": 1.0,
                "impact_db": impact_db_log,
                "gentle_ok": False,
            }
        n = self._event_count(payload)
        if n <= 0:
            return {
                "bad_penalty": bad,
                "extra_events": 0.0,
                "tail_ring": 1.0,
                "late_energy_ratio": 1.0,
                "secondary_peak_score": 1.0,
                "tail_decay_score": 1.0,
                "settle_time_score": 1.0,
                "post_contact_extra": 1.0,
                "final_angvel": 0.0,
                "xy_slip": 0.0,
                "post_release_bounce_mm": 0.0,
                "flat_audio_score": 1.0,
                "impact_db": impact_db_log,
                "gentle_ok": False,
            }
        extra_events = max(0, n - 1)
        loud_penalty = 0.0
        if not gentle_ok:
            loud_penalty = bad + (max(0.0, impact_db - quiet_db) if np.isfinite(impact_db) else 0.0)
        flat_audio_score = self._float_or_missing(payload.get("flat_audio_score"), missing=0.0)
        if not np.isfinite(flat_audio_score):
            flat_audio_score = 0.0
        post_contact_events = self._float_or_missing(payload.get("post_release_contact_events"), missing=1.0)
        if not np.isfinite(post_contact_events):
            post_contact_events = 1.0
        return {
            "bad_penalty": float(loud_penalty),
            "extra_events": float(extra_events),
            "tail_ring": float(self._tail_ring(payload)),
            "late_energy_ratio": float(np.clip(self._float_or_missing(payload.get("late_energy_ratio"), 0.0), 0.0, 1.0)),
            "secondary_peak_score": float(np.clip(self._float_or_missing(payload.get("secondary_peak_score"), 0.0), 0.0, 1.0)),
            "tail_decay_score": float(np.clip(self._float_or_missing(payload.get("tail_decay_score"), 0.0), 0.0, 1.0)),
            "settle_time_score": float(np.clip(self._float_or_missing(payload.get("settle_time_score"), 0.0), 0.0, 1.0)),
            "post_contact_extra": float(max(0.0, post_contact_events - 1.0)),
            "final_angvel": float(self._nonnegative_scalar(payload.get("final_angvel"), missing=0.0)),
            "xy_slip": float(self._nonnegative_scalar(payload.get("xy_slip"), missing=0.0)),
            "post_release_bounce_mm": float(self._nonnegative_scalar(payload.get("post_release_bounce_mm"), missing=0.0)),
            "flat_audio_score": float(np.clip(flat_audio_score, 0.0, 1.0)),
            "impact_db": impact_db_log,
            "gentle_ok": bool(gentle_ok),
        }

    def _score_from_components(self, comp: dict[str, float | bool | None]) -> float:
        """Lower = flatter. Never reads simulator pose angle."""
        extra_events = float(comp.get("extra_events", 0.0))
        return float(
            float(comp.get("bad_penalty", 0.0))
            + float(getattr(self.cfg, "flat_cem_event_weight", 1.0)) * extra_events
            + float(getattr(self.cfg, "flat_cem_ring_weight", 0.35)) * float(comp.get("tail_ring", 0.0))
            + float(getattr(self.cfg, "flat_cem_late_energy_weight", 0.35)) * float(comp.get("late_energy_ratio", 0.0))
            + float(getattr(self.cfg, "flat_cem_secondary_peak_weight", 0.20)) * float(comp.get("secondary_peak_score", 0.0))
            + float(getattr(self.cfg, "flat_cem_decay_weight", 0.15)) * float(comp.get("tail_decay_score", 0.0))
            + float(getattr(self.cfg, "flat_cem_settle_weight", 0.10)) * float(comp.get("settle_time_score", 0.0))
            + float(getattr(self.cfg, "flat_cem_post_contact_weight", 0.0)) * float(comp.get("post_contact_extra", 0.0))
            + float(getattr(self.cfg, "flat_cem_angvel_weight", 0.0)) * float(comp.get("final_angvel", 0.0))
            + float(getattr(self.cfg, "flat_cem_slip_weight", 0.0)) * float(comp.get("xy_slip", 0.0))
            + float(getattr(self.cfg, "flat_cem_bounce_weight", 0.0)) * float(comp.get("post_release_bounce_mm", 0.0))
            + float(getattr(self.cfg, "flat_cem_score_epsilon", 0.001))
        )

    @staticmethod
    def _float_or_missing(value, missing: float = 1e9) -> float:
        if value is None:
            return float(missing)
        try:
            return float(value)
        except (TypeError, ValueError):
            return float(missing)

    @staticmethod
    def _nonnegative_scalar(value, missing: float = 0.0) -> float:
        if value is None:
            return float(missing)
        try:
            if isinstance(value, (list, tuple, np.ndarray)):
                arr = np.asarray(value, dtype=np.float32).reshape(-1)
                if arr.size == 0:
                    return float(missing)
                scalar = float(np.linalg.norm(arr))
            else:
                scalar = abs(float(value))
        except (TypeError, ValueError):
            return float(missing)
        if not np.isfinite(scalar):
            return float(missing)
        return float(max(0.0, scalar))

    def state_dict(self) -> dict:
        return {
            "enabled": bool(self.enabled),
            "active": bool(self.active),
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "best_residual": None if self.best_residual is None else self.best_residual.tolist(),
            "best_score": float(self.best_score),
            "best_candidate": None if self.best_candidate is None else {
                **{k: v for k, v in self.best_candidate.items() if k != "residual"},
                "residual": self.best_candidate["residual"].tolist(),
            },
            "best_candidate_hits": int(self.best_candidate_hits),
            "best_attempt_window": [bool(x) for x in self.best_attempt_window],
            "explore_boost": float(self.explore_boost),
            "pending": {str(k): v.tolist() for k, v in self.pending.items()},
            "history": [
                {
                    **{k: v for k, v in item.items() if k != "residual"},
                    "residual": item["residual"].tolist(),
                }
                for item in self.history
            ],
            "archive": [
                {
                    **{k: v for k, v in item.items() if k != "residual"},
                    "residual": item["residual"].tolist(),
                }
                for item in self.archive
            ],
            "update_count": int(self.update_count),
            "score_version": int(getattr(self.cfg, "flat_cem_score_version", 4)),
        }

    def load_state_dict(self, state: dict | None, *, keep_existing: bool = False):
        if not state:
            return
        if keep_existing and self.active and self.update_count > 0:
            return
        self.enabled = bool(state.get("enabled", self.enabled))
        self.active = bool(state.get("active", self.active))
        self.mean = self._coerce_residual(state.get("mean", self.mean))
        self.std = self._coerce_residual(state.get("std", self.std))
        self.std = np.maximum(
            self.std,
            float(getattr(self.cfg, "cem_refine_min_std", 0.01)),
        ).astype(np.float32)
        best_residual = state.get("best_residual")
        self.best_residual = (
            None
            if best_residual is None
            else self._coerce_residual(best_residual)
        )
        self.best_score = float(state.get("best_score", state.get("best_tilt", self.best_score)))
        self.best_candidate = None
        candidate = state.get("best_candidate")
        if isinstance(candidate, dict) and "residual" in candidate:
            self.best_candidate = dict(candidate)
            self.best_candidate["residual"] = self._coerce_residual(candidate["residual"])
        self.best_candidate_hits = int(state.get("best_candidate_hits", 0))
        self.best_attempt_window = [bool(x) for x in (state.get("best_attempt_window") or [])][-8:]
        self.explore_boost = float(state.get("explore_boost", self.explore_boost))
        self.update_count = int(state.get("update_count", self.update_count))
        self.pending = {
            int(k): self._coerce_residual(v)
            for k, v in (state.get("pending") or {}).items()
        }
        self.history = []
        for item in state.get("history") or []:
            if "residual" not in item:
                continue
            loaded = dict(item)
            loaded["residual"] = self._coerce_residual(loaded["residual"])
            self.history.append(loaded)
        self.archive = []
        for item in state.get("archive") or []:
            if "residual" not in item:
                continue
            loaded = dict(item)
            loaded["residual"] = self._coerce_residual(loaded["residual"])
            self.archive.append(loaded)
        score_version = int(state.get("score_version", 1))
        current_score_version = int(getattr(self.cfg, "flat_cem_score_version", 4))
        if score_version < current_score_version:
            # Older checkpoints used a saturating score where single-event
            # placements stored best_score=0. Reset score memory so continuous
            # audio-flat samples can become elite.
            self.history.clear()
            self.archive.clear()
            self.best_residual = None
            self.best_score = float("inf")
            self.best_candidate = None
            self.best_candidate_hits = 0
            self.explore_boost = 1.0
            self.update_count = 0


class GentleCEMRefiner:
    """Episode-level delta_z + release_gate bias search for gentle impact discovery.

    Optimizes a 2D residual: [dz_bias, gate_bias] added to action[0] and action[3].
    Negative dz_bias = descend faster. Negative gate_bias = delay release.
    Active during the gentle discovery phase before the best checkpoint is found.
    """

    def __init__(self, cfg: SACConfig):
        self.cfg = cfg
        self.enabled = bool(getattr(cfg, "gentle_cem_enable", True))
        self.active = self.enabled
        self.mean = np.array([-0.35, 0.75], dtype=np.float32)
        init_std = float(getattr(cfg, "gentle_cem_init_std", 0.30))
        self.std = np.full(2, init_std, dtype=np.float32)
        self.pending: dict[int, np.ndarray] = {}
        self.history: list[dict] = []
        self.archive: list[dict] = []
        self.best_residual: np.ndarray | None = None
        self.best_impact_db: float = 0.0
        self.best_drop_height_mm: float | None = None
        self.best_score: float = float("inf")
        self.update_count = 0
        self.jump_lock_remaining = 0
        self.hard_locked_best = False
        self.hard_lock_ep: int | None = None
        # Demotion: count consecutive non-reproducible attempts near the current
        # best so a one-shot lucky residual (that turns out to crash the policy
        # into pre_release_contact every time it is sampled) eventually loses
        # its lock instead of stalling CEM forever.
        self.best_failure_streak = 0
        self.best_attempt_window: list[bool] = []
        # Demotion bookkeeping: count consecutive failed reproductions of the
        # current best. A best that the live policy cannot reproduce (descends
        # into pre-release contact / never releases) is abandoned so the
        # distribution can resume searching instead of locking onto it.
        self.best_reproduce_fail_streak = 0

    def reset(self):
        self.active = self.enabled
        self.mean = np.array([-0.35, 0.75], dtype=np.float32)
        init_std = float(getattr(self.cfg, "gentle_cem_init_std", 0.30))
        self.std = np.full(2, init_std, dtype=np.float32)
        self.pending.clear()
        self.history.clear()
        self.archive.clear()
        self.best_residual = None
        self.best_impact_db = 0.0
        self.best_drop_height_mm = None
        self.best_score = float("inf")
        self.update_count = 0
        self.jump_lock_remaining = 0
        self.hard_locked_best = False
        self.hard_lock_ep = None
        self.best_failure_streak = 0
        self.best_attempt_window.clear()
        self.best_reproduce_fail_streak = 0

    def deactivate(self):
        self.active = False

    def sample_for_episodes(self, episodes: list[int]) -> dict[int, np.ndarray]:
        if not self.enabled or not self.active or not episodes:
            return {}
        max_res = float(getattr(self.cfg, "gentle_cem_max_residual", 0.70))
        out: dict[int, np.ndarray] = {}
        for ep in episodes:
            res = self._sample_one(max_res)
            self.pending[int(ep)] = res.copy()
            out[int(ep)] = res.copy()
        return out

    def _sample_one(self, max_res: float) -> np.ndarray:
        if bool(getattr(self.cfg, "cem_rank_by_audio_reward", True)) and self.best_residual is not None:
            # Progressive best-centered local search in Stage 1: quickly pull
            # the sampling window to the best sample and refine locally.
            hard_locked = bool(getattr(self, "hard_locked_best", False))
            if hard_locked:
                local_std = 0.025
                local_prob = 0.90
            else:
                best_r = -float(self.best_score) if np.isfinite(self.best_score) else -12.0
                if best_r < -6.0:
                    local_std = 0.18
                elif best_r < 0.0:
                    local_std = 0.12
                else:
                    local_std = 0.08
                local_prob = 0.80
            u = random.random()
            if u < local_prob:
                res = np.random.normal(self.best_residual, local_std).astype(np.float32)
            elif self.archive and u < local_prob + 0.12:
                res = self._sample_near_archive(max_res)
            else:
                res = np.random.normal(self.mean, max(local_std * 1.6, 0.22)).astype(np.float32)
            res = np.clip(res, -max_res, max_res).astype(np.float32)
            res[0] = min(float(res[0]), 0.0)
            return res

        global_prob = float(getattr(self.cfg, "gentle_cem_global_sample_prob", 0.20))
        archive_prob = float(getattr(self.cfg, "gentle_cem_archive_sample_prob", 0.50))
        best_prob = 0.0
        best_locked = self._best_is_search_locked()
        if best_locked:
            best_prob_attr = (
                "gentle_cem_hard_lock_sample_prob"
                if bool(getattr(self, "hard_locked_best", False))
                else "gentle_cem_best_local_sample_prob"
            )
            best_prob = float(np.clip(getattr(self.cfg, best_prob_attr, 0.80), 0.0, 1.0))
            global_prob = min(global_prob, max(0.0, 1.0 - best_prob))
        archive_prob = min(archive_prob, max(0.0, 1.0 - best_prob - global_prob))
        u = random.random()
        if best_locked and u < best_prob:
            local_std_attr = (
                "gentle_cem_hard_lock_std"
                if bool(getattr(self, "hard_locked_best", False))
                else "gentle_cem_best_local_std"
            )
            local_std = float(getattr(self.cfg, local_std_attr, 0.035))
            res = np.random.normal(self.best_residual, local_std).astype(np.float32)
        elif u < best_prob + global_prob:
            # Height search should not lift above the fixed 12cm reset height.
            # Positive gate residuals are allowed so a delayed policy can still
            # learn to release after it reaches the low region.
            res = np.array([random.uniform(-max_res, 0.0),
                            random.uniform(-max_res, max_res)], dtype=np.float32)
        elif self.archive and u < best_prob + global_prob + archive_prob:
            res = self._sample_near_archive(max_res)
        else:
            res = np.random.normal(self.mean, np.maximum(self.std, 1e-6)).astype(np.float32)
        res = np.clip(res, -max_res, max_res).astype(np.float32)
        res[0] = min(float(res[0]), 0.0)
        return res

    def _sample_near_archive(self, max_res: float) -> np.ndarray:
        ranked = sorted(self.archive, key=lambda x: float(x["score"]))
        pool = ranked[: max(1, min(len(ranked), 6))]
        local_std = float(getattr(self.cfg, "gentle_cem_archive_local_std", 0.08))
        if self.best_residual is not None and random.random() < 0.6:
            center = self.best_residual
        else:
            center = random.choice(pool)["residual"]
        res = np.random.normal(center, local_std).astype(np.float32)
        res = np.clip(res, -max_res, max_res).astype(np.float32)
        res[0] = min(float(res[0]), 0.0)
        return res

    def update_from_audio_result(self, ep: int, payload: dict) -> dict | None:
        residual = self.pending.pop(int(ep), None)
        if residual is None or not self.enabled or not self.active:
            return None
        score = self._score(payload)
        impact_db = self._get_impact_db(payload)
        item = {
            "ep": int(ep),
            "residual": residual.copy(),
            "score": float(score),
            "impact_db": impact_db,
            "drop_height_mm": self._get_drop_height_mm(payload),
            "gate_level": payload.get("gate_level"),
            "gate_fail_reason": payload.get("gate_fail_reason"),
            "released": bool(payload.get("released", False)),
            "gentle": bool(payload.get("gentle", False)),
            "flat": bool(payload.get("flat", False)),
            "stable": bool(payload.get("stable", False)),
        }
        ignore_reason = self._ignore_reason(item)
        if ignore_reason is not None:
            item["cem_ignored"] = True
            item["cem_ignore_reason"] = ignore_reason
            # Track repeated reproduction failures near the current best. When
            # a "best" residual no longer produces a valid release (e.g. it
            # crashes the policy into pre_release_contact every time), keep
            # counting and demote it so CEM is not stuck around an unfeasible
            # point. We only count failures that look like the agent really
            # tried to use this residual (sampled from best vicinity).
            if self.best_residual is not None and ignore_reason in {
                "no_release",
                "no_impact_db",
                "pre_release_contact",
                "release_in_contact",
                "timeout",
            }:
                near_best_radius = max(
                    0.18,
                    float(getattr(self.cfg, "gentle_cem_best_demote_radius", 0.12)),
                )
                dist = float(np.linalg.norm(item["residual"] - self.best_residual))
                if dist <= near_best_radius:
                    self.best_failure_streak += 1
                    self.best_attempt_window.append(False)
                    if len(self.best_attempt_window) > 8:
                        self.best_attempt_window = self.best_attempt_window[-8:]
                    required = max(
                        1,
                        int(getattr(self.cfg, "gentle_cem_best_demote_required_fails", 12)),
                    )
                    item["cem_best_failure_streak"] = int(self.best_failure_streak)
                    high_fail_rate = (
                        len(self.best_attempt_window) >= 6
                        and sum(not ok for ok in self.best_attempt_window) >= 4
                    )
                    if self.best_failure_streak >= required or high_fail_rate:
                        self._demote_best(item)
            return item

        # Released + has impact_db: a real reproduction → reset the failure
        # streak counter and record success in the rolling reliability window.
        self.best_failure_streak = 0
        if self.best_residual is not None:
            near_best_radius = max(
                0.18,
                float(getattr(self.cfg, "gentle_cem_best_demote_radius", 0.12)),
            )
            if float(np.linalg.norm(item["residual"] - self.best_residual)) <= near_best_radius:
                self.best_attempt_window.append(True)
                if len(self.best_attempt_window) > 8:
                    self.best_attempt_window = self.best_attempt_window[-8:]

        self.history.append(item)
        self._maybe_add_archive(item)
        jumped = self._maybe_jump_to_best(item)

        update_every = max(2, int(getattr(self.cfg, "gentle_cem_update_every", 8)))
        if jumped or len(self.history) < update_every:
            if jumped:
                self.update_count += 1
                item["cem_jumped"] = True
                if not bool(item.get("cem_hard_locked", False)):
                    self.jump_lock_remaining = int(getattr(self.cfg, "gentle_cem_jump_lock_episodes", 24))
            return item

        if getattr(self, "jump_lock_remaining", 0) > 0:
            self.jump_lock_remaining = max(0, self.jump_lock_remaining - 1)
            item["cem_locked"] = True
            return item

        recent = self.history[-update_every:]
        elite_n = max(1, int(len(recent) * float(getattr(self.cfg, "gentle_cem_elite_frac", 0.35))))
        recent_elites = sorted(recent, key=lambda x: float(x["score"]))[:elite_n]
        archive_elites = sorted(self.archive, key=lambda x: float(x["score"]))[:elite_n]
        elites = sorted(recent_elites + archive_elites, key=lambda x: float(x["score"]))[: max(1, 2 * elite_n)]

        elite_res = np.stack([x["residual"] for x in elites]).astype(np.float32)
        elite_mean = elite_res.mean(axis=0)
        elite_std = np.maximum(elite_res.std(axis=0), 1e-6)

        min_std = float(getattr(self.cfg, "gentle_cem_min_std", 0.05))
        max_std = float(getattr(self.cfg, "gentle_cem_max_std", 0.50))
        smoothing = float(getattr(self.cfg, "gentle_cem_smoothing", 0.40))
        max_res = float(getattr(self.cfg, "gentle_cem_max_residual", 0.70))

        self.mean = np.clip(
            (1.0 - smoothing) * self.mean + smoothing * elite_mean, -max_res, max_res
        ).astype(np.float32)
        self.std = np.clip(
            (1.0 - smoothing) * self.std + smoothing * elite_std, min_std, max_std
        ).astype(np.float32)
        self._anchor_to_best()
        self.update_count += 1
        item["cem_updated"] = True
        item["cem_mean"] = self.mean.tolist()
        item["cem_std"] = self.std.tolist()
        return item

    def _score(self, payload: dict) -> float:
        """Lower score = better. Sound-only: impact loudness, no height info.

        impact_db monotonically tracks release height (empirically r~0.8), so
        minimizing loudness already pushes the policy lower. We never read
        drop_height_mm here, keeping the learning signal purely acoustic.
        """
        if bool(getattr(self.cfg, "cem_rank_by_audio_reward", True)):
            reward = payload.get("terminal_reward", payload.get("reward"))
            if reward is not None and np.isfinite(float(reward)):
                return -float(reward)
        bad = float(getattr(self.cfg, "gentle_cem_bad_penalty", 50.0))
        if not bool(payload.get("released", False)):
            return bad * 2.0
        gate_level = payload.get("gate_level")
        if gate_level is not None and int(gate_level) == 0:
            return bad * 1.5
        impact_db = self._get_impact_db(payload)
        if impact_db is None or not np.isfinite(impact_db):
            return bad
        if float(impact_db) < float(getattr(self.cfg, "audio_min_valid_impact_db", -21.0)):
            return bad * 1.5
        gentle_db = float(getattr(self.cfg, "gentle_cem_gentle_db_threshold", -14.5))
        gentle_bonus = float(getattr(self.cfg, "gentle_cem_gentle_bonus", 50.0))
        score = float(impact_db)
        if float(impact_db) <= gentle_db:
            score -= gentle_bonus
        drop_height = self._get_drop_height_mm(payload)
        if drop_height is not None and np.isfinite(float(drop_height)):
            target = float(getattr(self.cfg, "gentle_cem_target_drop_height_mm", 8.0))
            min_valid = float(getattr(self.cfg, "gentle_cem_min_valid_drop_height_mm", 1e-6))
            lock_mm = float(getattr(self.cfg, "gentle_cem_low_drop_lock_mm", 10.0))
            penalty_per_mm = float(getattr(self.cfg, "gentle_cem_drop_penalty_per_mm", 0.10))
            low_drop_bonus = float(getattr(self.cfg, "gentle_cem_low_drop_bonus", 18.0))
            drop = float(drop_height)
            if drop < min_valid:
                score += bad
            else:
                score += max(0.0, drop - target) * penalty_per_mm
            if min_valid <= drop <= lock_mm:
                score -= low_drop_bonus
        return score

    def _get_impact_db(self, payload: dict) -> float | None:
        val = payload.get("impact_db")
        if val is None:
            return None
        try:
            return float(val)
        except (TypeError, ValueError):
            return None

    def _get_drop_height_mm(self, payload: dict) -> float | None:
        val = payload.get("drop_height_mm")
        if val is None:
            return None
        try:
            return float(val)
        except (TypeError, ValueError):
            return None

    def _ignore_reason(self, item: dict) -> str | None:
        if not bool(item.get("released", False)):
            return "no_release"
        impact_db = item.get("impact_db")
        if impact_db is None or not np.isfinite(float(impact_db)):
            return "no_impact_db"
        if float(impact_db) < float(getattr(self.cfg, "audio_min_valid_impact_db", -21.0)):
            return "impact_abnormally_quiet"
        gate_level = item.get("gate_level")
        try:
            gate_level_int = int(gate_level) if gate_level is not None else None
        except (TypeError, ValueError):
            gate_level_int = None
        if gate_level_int == 0:
            return "gate0_invalid"
        fail_reason = item.get("gate_fail_reason")
        if fail_reason in {"timeout", "pre_release_contact", "release_in_contact"}:
            return str(fail_reason)
        drop = item.get("drop_height_mm")
        if drop is not None:
            try:
                min_valid = float(getattr(self.cfg, "gentle_cem_min_valid_drop_height_mm", 1e-6))
                if np.isfinite(float(drop)) and float(drop) < min_valid:
                    return "drop_height_below_min_valid"
            except (TypeError, ValueError):
                pass
        return None

    def _maybe_add_archive(self, item: dict):
        if self._ignore_reason(item) is not None:
            return
        stored = dict(item)
        stored["residual"] = item["residual"].copy()
        self.archive.append(stored)
        max_size = max(1, int(getattr(self.cfg, "gentle_cem_archive_size", 32)))
        self.archive = sorted(self.archive, key=lambda x: float(x["score"]))[:max_size]

    def _maybe_jump_to_best(self, item: dict) -> bool:
        if self._ignore_reason(item) is not None:
            return False
        reward_ranked = bool(getattr(self.cfg, "cem_rank_by_audio_reward", True))
        if not reward_ranked and item.get("gate_fail_reason") == "two_audio_events":
            return False
        impact_db = item.get("impact_db")
        score = float(item.get("score", float("inf")))
        impact_improve_threshold = float(getattr(self.cfg, "gentle_cem_best_jump_improve_db", 0.0))
        current_best_impact = self.best_impact_db
        if self.best_residual is None:
            quieter_impact = True
        else:
            quieter_impact = (
                impact_db is not None
                and np.isfinite(float(impact_db))
                and float(impact_db) < float(current_best_impact) - impact_improve_threshold
            )
        score_improve_threshold = float(getattr(self.cfg, "gentle_cem_best_jump_improve_score", 0.05))
        score_improved = bool(score < float(self.best_score) - score_improve_threshold)
        good_lock = self._is_hard_lock_item(item)
        current_good_lock = bool(getattr(self, "hard_locked_best", False))
        if self.best_residual is None:
            should_jump = True
        elif good_lock and not current_good_lock:
            should_jump = True
        elif good_lock and self._is_better_hard_lock_item(item):
            should_jump = True
        elif current_good_lock and not good_lock:
            should_jump = False
        else:
            should_jump = bool(score_improved if reward_ranked else (quieter_impact or score_improved))
        if not should_jump:
            return False

        self.best_residual = item["residual"].copy()
        self.best_impact_db = float(impact_db)
        self.best_drop_height_mm = item.get("drop_height_mm")
        self.best_score = score
        self.mean = item["residual"].copy()
        # New best — give it a clean slate to prove itself before demotion
        # can fire on subsequent failures.
        self.best_failure_streak = 0
        self.best_attempt_window.clear()
        self.hard_locked_best = bool(good_lock)
        self.hard_lock_ep = int(item.get("ep")) if good_lock else self.hard_lock_ep
        base_min_std = float(getattr(self.cfg, "gentle_cem_min_std", 0.05))
        hard_std = float(getattr(self.cfg, "gentle_cem_hard_lock_std", 0.008))
        min_std = min(base_min_std, hard_std) if good_lock else base_min_std
        if good_lock:
            lock_std = float(getattr(self.cfg, "gentle_cem_hard_lock_std", 0.008))
        elif reward_ranked:
            lock_std = float(getattr(self.cfg, "gentle_cem_prelock_std", 0.15))
        else:
            lock_std = float(getattr(self.cfg, "gentle_cem_lock_std", 0.040))
        self.std = np.full(2, max(lock_std, min_std), dtype=np.float32)
        self.jump_lock_remaining = int(
            getattr(
                self.cfg,
                "gentle_cem_hard_lock_episodes" if good_lock else "gentle_cem_jump_lock_episodes",
                24,
            )
        )
        item["cem_hard_locked"] = bool(good_lock)
        self._anchor_to_best()
        return True

    def _is_hard_lock_item(self, item: dict) -> bool:
        if self._ignore_reason(item) is not None:
            return False
        if bool(getattr(self.cfg, "cem_rank_by_audio_reward", True)):
            return bool(item.get("gentle", False))
        if not self._is_gentle_item(item):
            return False
        return self._is_low_drop_item(item)

    def _is_better_hard_lock_item(self, item: dict) -> bool:
        if not self._is_hard_lock_item(item):
            return False
        if bool(getattr(self.cfg, "cem_rank_by_audio_reward", True)):
            score = float(item.get("score", float("inf")))
            margin = float(getattr(self.cfg, "gentle_cem_best_jump_improve_score", 0.05))
            return bool(np.isfinite(score) and score < float(self.best_score) - margin)
        drop = item.get("drop_height_mm")
        impact_db = item.get("impact_db")
        try:
            drop_f = float(drop)
            impact_f = float(impact_db)
        except (TypeError, ValueError):
            return False
        current_drop = self.best_drop_height_mm
        current_impact = self.best_impact_db
        drop_margin = 0.25
        impact_margin = float(getattr(self.cfg, "gentle_cem_best_jump_improve_db", 0.0))
        if current_drop is None:
            return True
        try:
            current_drop_f = float(current_drop)
        except (TypeError, ValueError):
            return True
        return bool(
            drop_f < current_drop_f - drop_margin
            or impact_f < float(current_impact) - impact_margin
        )

    def _is_gentle_item(self, item: dict) -> bool:
        impact_db = item.get("impact_db")
        if impact_db is None or not np.isfinite(float(impact_db)):
            return False
        if float(impact_db) < float(getattr(self.cfg, "audio_min_valid_impact_db", -21.0)):
            return False
        gentle_db = float(getattr(self.cfg, "gentle_cem_gentle_db_threshold", -14.5))
        return bool(float(impact_db) <= gentle_db)

    def _best_is_locked_low_drop(self) -> bool:
        if self.best_residual is None:
            return False
        return self._is_low_drop_item({"drop_height_mm": self.best_drop_height_mm})

    def _best_is_search_locked(self) -> bool:
        if self.best_residual is None:
            return False
        if bool(getattr(self.cfg, "cem_rank_by_audio_reward", True)):
            return bool(getattr(self, "hard_locked_best", False))
        return True

    def _is_low_drop_item(self, item: dict) -> bool:
        drop = item.get("drop_height_mm")
        if drop is None:
            return False
        try:
            drop_f = float(drop)
            min_valid = float(getattr(self.cfg, "gentle_cem_min_valid_drop_height_mm", 1e-6))
            lock_mm = float(getattr(self.cfg, "gentle_cem_low_drop_lock_mm", 10.0))
            return bool(min_valid <= drop_f <= lock_mm)
        except (TypeError, ValueError):
            return False

    def _is_near_low_drop_item(self, item: dict) -> bool:
        drop = item.get("drop_height_mm")
        if drop is None:
            return False
        try:
            drop_f = float(drop)
            min_valid = float(getattr(self.cfg, "gentle_cem_min_valid_drop_height_mm", 1e-6))
            near_lock_mm = float(
                getattr(
                    self.cfg,
                    "gentle_cem_near_low_drop_lock_mm",
                    getattr(self.cfg, "gentle_cem_low_drop_lock_mm", 10.0),
                )
            )
            return bool(min_valid <= drop_f <= near_lock_mm)
        except (TypeError, ValueError):
            return False

    def _anchor_to_best(self):
        if self.best_residual is None:
            return
        pull = float(np.clip(getattr(self.cfg, "gentle_cem_best_anchor_pull", 0.90), 0.0, 1.0))
        max_res = float(getattr(self.cfg, "gentle_cem_max_residual", 0.70))
        self.mean = np.clip(
            (1.0 - pull) * self.mean + pull * self.best_residual,
            -max_res,
            max_res,
        ).astype(np.float32)
        hard_locked = bool(getattr(self, "hard_locked_best", False))
        base_min_std = float(getattr(self.cfg, "gentle_cem_min_std", 0.05))
        hard_std = float(getattr(self.cfg, "gentle_cem_hard_lock_std", 0.008))
        min_std = min(base_min_std, hard_std) if hard_locked else base_min_std
        if hard_locked:
            lock_std = float(getattr(self.cfg, "gentle_cem_hard_lock_std", 0.008))
        elif bool(getattr(self.cfg, "cem_rank_by_audio_reward", True)):
            lock_std = float(getattr(self.cfg, "gentle_cem_prelock_std", 0.15))
        else:
            lock_std = float(getattr(self.cfg, "gentle_cem_lock_std", 0.040))
        self.std = np.clip(self.std, min_std, max(lock_std, min_std)).astype(np.float32)

    def _demote_best(self, trigger_item: dict) -> None:
        """Drop the current best residual after repeated reproduction failures.

        A "best" can be a one-shot lucky sample whose dz/gate combination only
        worked once for the live policy. If sampling around it keeps failing
        (no release / pre_release_contact), keep falling back to the second
        best in the archive (or the seed mean) so the CEM is free to explore
        again instead of locking on an unfeasible point.
        """
        demoted_residual = (
            None if self.best_residual is None else self.best_residual.tolist()
        )
        demoted_impact_db = float(self.best_impact_db)
        demoted_score = float(self.best_score)
        # Drop the demoted residual from the archive too so we do not re-lock on
        # it through archive sampling on the very next episode.
        if self.best_residual is not None:
            self.archive = [
                a for a in self.archive
                if float(np.linalg.norm(a["residual"] - self.best_residual))
                > float(getattr(self.cfg, "gentle_cem_best_demote_radius", 0.12))
            ]
        # Promote the surviving archive entry with the lowest score, if any,
        # otherwise fall back to the seed mean and re-open exploration.
        if self.archive:
            promoted = min(self.archive, key=lambda x: float(x["score"]))
            self.best_residual = promoted["residual"].copy()
            self.best_impact_db = float(promoted.get("impact_db", 0.0) or 0.0)
            self.best_drop_height_mm = promoted.get("drop_height_mm")
            self.best_score = float(promoted["score"])
            self.mean = self.best_residual.copy()
            self.hard_locked_best = bool(self._is_hard_lock_item(promoted))
            self.hard_lock_ep = int(promoted.get("ep")) if self.hard_locked_best else None
        else:
            self.best_residual = None
            self.best_impact_db = 0.0
            self.best_drop_height_mm = None
            self.best_score = float("inf")
            self.mean = np.array([-0.35, 0.75], dtype=np.float32)
            self.hard_locked_best = False
            self.hard_lock_ep = None
        self.best_attempt_window.clear()
        # Re-widen std so the next batch can search again instead of clinging
        # to the demoted neighborhood.
        boosted_std = float(getattr(self.cfg, "gentle_cem_demote_std", 0.18))
        max_std = float(getattr(self.cfg, "gentle_cem_max_std", 0.50))
        self.std = np.full(
            2, min(max(boosted_std, float(self.std.max())), max_std), dtype=np.float32
        )
        self.best_failure_streak = 0
        self.jump_lock_remaining = 0
        trigger_item["cem_best_demoted"] = True
        trigger_item["cem_best_demoted_residual"] = demoted_residual
        trigger_item["cem_best_demoted_impact_db"] = demoted_impact_db
        trigger_item["cem_best_demoted_score"] = demoted_score
        trigger_item["cem_best_after_demote"] = (
            None if self.best_residual is None else self.best_residual.tolist()
        )

    def observe_rollout_height(self, ep: int, payload: dict) -> dict | None:
        """Immediately lock CEM to a released low-drop rollout.

        Audio labels are asynchronous. If the policy already sampled a very low
        released placement, waiting several episodes for the ReCAudio label lets
        the CEM distribution drift away from that residual. This observation is
        not used as a final success/reward label; it only anchors the proposal
        distribution around an already observed low-height candidate until the
        audio result arrives and performs the normal update.
        """
        if not self.enabled or not self.active:
            return None
        residual = self.pending.get(int(ep))
        if residual is None:
            raw_residual = payload.get("gentle_cem_residual")
            if raw_residual is None:
                return None
            try:
                residual = np.asarray(raw_residual, dtype=np.float32).reshape(2)
            except (TypeError, ValueError):
                return None
        if not bool(payload.get("released", False)):
            return None
        drop_height = self._get_drop_height_mm(payload)
        if drop_height is None or not np.isfinite(float(drop_height)):
            return None

        min_valid = float(getattr(self.cfg, "gentle_cem_min_valid_drop_height_mm", 1e-6))
        lock_mm = float(getattr(self.cfg, "gentle_cem_low_drop_lock_mm", 10.0))
        near_lock_mm = float(getattr(self.cfg, "gentle_cem_near_low_drop_lock_mm", lock_mm))
        drop_height = float(drop_height)
        if drop_height < min_valid or drop_height > near_lock_mm:
            return None

        prev_best_drop = self.best_drop_height_mm
        min_improve = 0.25
        should_anchor = (
            self.best_residual is None
            or prev_best_drop is None
            or float(drop_height) < float(prev_best_drop) - min_improve
            or not self._best_is_locked_low_drop()
        )
        if not should_anchor:
            return None

        previous_best = None if self.best_residual is None else self.best_residual.copy()
        max_res = float(getattr(self.cfg, "gentle_cem_max_residual", 0.70))
        residual = np.clip(np.asarray(residual, dtype=np.float32).reshape(2), -max_res, max_res)
        residual[0] = min(float(residual[0]), 0.0)
        self.best_residual = residual.copy()
        self.best_drop_height_mm = float(drop_height)
        self.hard_locked_best = True
        self.hard_lock_ep = int(ep)
        # Keep this competitive with audio-scored gentle samples, so a high-drop
        # sample that is merely quiet does not immediately overwrite the anchor.
        low_drop_bonus = float(getattr(self.cfg, "gentle_cem_low_drop_bonus", 18.0))
        height_score = float(drop_height) - low_drop_bonus
        self.best_score = min(float(self.best_score), height_score)
        self.mean = residual.copy()
        base_min_std = float(getattr(self.cfg, "gentle_cem_min_std", 0.05))
        hard_std = float(getattr(self.cfg, "gentle_cem_hard_lock_std", 0.008))
        min_std = min(base_min_std, hard_std)
        lock_std = float(getattr(self.cfg, "gentle_cem_hard_lock_std", 0.008))
        self.std = np.full(2, max(lock_std, min_std), dtype=np.float32)
        self.best_failure_streak = 0
        self.jump_lock_remaining = int(getattr(self.cfg, "gentle_cem_hard_lock_episodes", 40))
        self._anchor_to_best()
        self.update_count += 1
        return {
            "event": "gentle_cem_height_anchor",
            "ep": int(ep) + 1,
            "drop_height_mm": float(drop_height),
            "min_valid_drop_height_mm": float(min_valid),
            "lock_threshold_mm": lock_mm,
            "near_lock_threshold_mm": near_lock_mm,
            "previous_best_drop_height_mm": prev_best_drop,
            "previous_best_residual": None if previous_best is None else previous_best.astype(float).tolist(),
            "residual": residual.astype(float).tolist(),
            "cem_mean": self.mean.astype(float).tolist(),
            "cem_std": self.std.astype(float).tolist(),
            "cem_best_score": float(self.best_score),
            "cem_hard_locked": True,
            "pending_audio_label": True,
        }

    def best_impact_db_value(self) -> float:
        if self.best_residual is not None:
            return float(self.best_impact_db)
        if self.archive:
            best = min(self.archive, key=lambda x: float(x["score"]))
            db = best.get("impact_db")
            if db is not None:
                return float(db)
        return 0.0

    def state_dict(self) -> dict:
        return {
            "enabled": bool(self.enabled),
            "active": bool(self.active),
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "best_residual": None if self.best_residual is None else self.best_residual.tolist(),
            "best_impact_db": float(self.best_impact_db),
            "best_drop_height_mm": self.best_drop_height_mm,
            "best_score": float(self.best_score),
            "hard_locked_best": bool(self.hard_locked_best),
            "hard_lock_ep": self.hard_lock_ep,
            "best_failure_streak": int(self.best_failure_streak),
            "update_count": int(self.update_count),
            "pending": {str(k): v.tolist() for k, v in self.pending.items()},
            "history": [
                {**{k: v for k, v in it.items() if k != "residual"}, "residual": it["residual"].tolist()}
                for it in self.history[-100:]
            ],
            "archive": [
                {**{k: v for k, v in it.items() if k != "residual"}, "residual": it["residual"].tolist()}
                for it in self.archive
            ],
            "score_version": int(getattr(self.cfg, "stable_cem_score_version", 2)),
        }

    def load_state_dict(self, state: dict | None):
        if not state:
            return
        self.enabled = bool(state.get("enabled", self.enabled))
        self.active = bool(state.get("active", self.active))
        self.mean = np.asarray(state.get("mean", [0.0, 0.0]), dtype=np.float32).reshape(2)
        self.std = np.asarray(state.get("std", [0.30, 0.30]), dtype=np.float32).reshape(2)
        best_res = state.get("best_residual")
        self.best_residual = None if best_res is None else np.asarray(best_res, dtype=np.float32).reshape(2)
        self.best_impact_db = float(state.get("best_impact_db", 0.0))
        raw_drop = state.get("best_drop_height_mm")
        self.best_drop_height_mm = None if raw_drop is None else float(raw_drop)
        self.best_score = float(state.get("best_score", float("inf")))
        self.hard_locked_best = bool(state.get("hard_locked_best", False))
        self.hard_lock_ep = state.get("hard_lock_ep")
        self.best_failure_streak = int(state.get("best_failure_streak", 0))
        self.update_count = int(state.get("update_count", 0))
        self.pending = {int(k): np.asarray(v, dtype=np.float32).reshape(2) for k, v in (state.get("pending") or {}).items()}
        self.history = []
        for it in state.get("history") or []:
            if "residual" not in it:
                continue
            loaded = dict(it)
            loaded["residual"] = np.asarray(loaded["residual"], dtype=np.float32).reshape(2)
            self.history.append(loaded)
        self.archive = []
        for it in state.get("archive") or []:
            if "residual" not in it:
                continue
            loaded = dict(it)
            loaded["residual"] = np.asarray(loaded["residual"], dtype=np.float32).reshape(2)
            self.archive.append(loaded)
        self._drop_abnormally_quiet_loaded_state()

    def _drop_abnormally_quiet_loaded_state(self) -> None:
        min_valid = float(getattr(self.cfg, "audio_min_valid_impact_db", -21.0))

        def valid_item(item: dict) -> bool:
            impact_db = item.get("impact_db")
            try:
                return impact_db is not None and np.isfinite(float(impact_db)) and float(impact_db) >= min_valid
            except (TypeError, ValueError):
                return False

        self.history = [item for item in self.history if valid_item(item)]
        self.archive = [item for item in self.archive if valid_item(item)]
        if self.best_residual is None:
            return
        if np.isfinite(float(self.best_impact_db)) and float(self.best_impact_db) >= min_valid:
            return
        if self.archive:
            promoted = min(self.archive, key=lambda x: float(x.get("score", float("inf"))))
            self.best_residual = promoted["residual"].copy()
            self.best_impact_db = float(promoted.get("impact_db", 0.0) or 0.0)
            self.best_drop_height_mm = promoted.get("drop_height_mm")
            self.best_score = float(promoted.get("score", float("inf")))
            self.mean = self.best_residual.copy()
            self.hard_locked_best = bool(self._is_hard_lock_item(promoted))
            self.hard_lock_ep = int(promoted.get("ep")) if self.hard_locked_best else None
        else:
            self.best_residual = None
            self.best_impact_db = 0.0
            self.best_drop_height_mm = None
            self.best_score = float("inf")
            self.best_failure_streak = 0
            self.hard_locked_best = False
            self.hard_lock_ep = None
            self.mean = np.array([-0.30, -0.30], dtype=np.float32)



