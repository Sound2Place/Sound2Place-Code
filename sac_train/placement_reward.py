from __future__ import annotations

from dataclasses import asdict, dataclass

import mujoco
import numpy as np

try:
    from .config import TASK_CFG, PlaceTaskConfig
except ImportError:
    from config import TASK_CFG, PlaceTaskConfig


@dataclass(frozen=True)
class ObjectState:
    root_gap: float
    xy_dist: float
    tilt_deg: float
    linvel: float
    angvel: float
    root_z: float
    up_x: float
    up_y: float
    up_z: float


@dataclass(frozen=True)
class FinalMetrics:
    released: bool
    success: bool
    stable: bool
    hard_collision: bool
    fallen: bool
    dropped: bool
    bounced: bool
    out_of_bounds: bool
    too_much_slip: bool
    no_table_contact: bool
    timeout: bool
    grasp_failed: bool
    pre_release_contact: bool
    gentle_touchdown_release: bool
    early_release: bool
    release_too_fast: bool
    touch_count: int
    release_t: float
    release_root_gap: float
    release_tilt_deg: float
    release_linvel: float
    release_angvel: float
    final_root_gap: float
    final_xy_dist: float
    final_tilt_deg: float
    final_linvel: float
    final_angvel: float
    peak_contact_force: float
    release_contact_force: float
    release_contact_count: int
    release_contact_penetration: float
    mean_contact_force: float
    slip_distance: float
    max_post_release_root_gap: float
    post_release_bounce_mm: float
    reward: float


def state_to_dict(state: ObjectState) -> dict:
    return asdict(state)


def metrics_to_dict(metrics: FinalMetrics) -> dict:
    return asdict(metrics)


def zero_reward_components() -> dict[str, float]:
    return {
        "r_release_gate": 0.0,
        "r_failure": 0.0,
        "r_release_bonus": 0.0,
        "r_release_timing": 0.0,
        "r_release_speed": 0.0,
        "r_pre_release_time": 0.0,
        "r_pre_release_height": 0.0,
        "r_pre_release_descent": 0.0,
        "r_pre_release_high_gate": 0.0,
        "r_pre_release_tilt": 0.0,
        "r_pre_release_action": 0.0,
        "r_contact_touchdown": 0.0,
        "r_contact_release": 0.0,
        "r_contact_force": 0.0,
        "r_gate_base": 0.0,
        "r_gate_margin": 0.0,
        "r_gate_penalty": 0.0,
        "r_gate_height_margin": 0.0,
        "r_gate_height_penalty": 0.0,
        "r_gate_release_quality_penalty": 0.0,
        "r_gate_clip": 0.0,
        "r_audio_contact": 0.0,
        "r_audio_stability": 0.0,
        "r_audio_gentleness": 0.0,
        "r_audio_extra_events": 0.0,
        "r_audio_silence": 0.0,
        "r_audio_reward_clip": 0.0,
        "r_audio_credit": 0.0,
        "r_mujoco_base": 0.0,
        "r_mujoco_drop": 0.0,
        "r_mujoco_release_tilt": 0.0,
        "r_mujoco_final_tilt": 0.0,
        "r_mujoco_slip": 0.0,
        "r_mujoco_motion": 0.0,
    }


class PlacementReward:
    def __init__(self, model: mujoco.MjModel, cfg: PlaceTaskConfig = TASK_CFG):
        self.model = model
        self.cfg = cfg
        self.object_root_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "body_target_object"
        )
        self.target_object_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "target_object"
        )
        self.table_root_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "table")
        self.table_body_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "front_object_table"
        )
        self.table_geom_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, "front_object_table"
        )
        self.tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tcp_link")
        self.object_body_ids = self._collect_subtree_bodies(self.object_root_id)
        self.table_body_ids = self._collect_subtree_bodies(self.table_root_id)
        self.target_xy = np.array([cfg.target_x, cfg.target_y], dtype=np.float64)

    def _collect_subtree_bodies(self, root_id: int) -> set[int]:
        subtree = {int(root_id)}
        for body_id in range(self.model.nbody):
            cur = int(body_id)
            while cur > 0:
                if cur == root_id:
                    subtree.add(body_id)
                    break
                cur = int(self.model.body_parentid[cur])
        return subtree

    def table_top_z(self, data: mujoco.MjData) -> float:
        return float(data.geom_xpos[self.table_geom_id][2] + self.model.geom_size[self.table_geom_id][2])

    def object_state(self, data: mujoco.MjData) -> ObjectState:
        root_pos = data.xpos[self.object_root_id]
        mat = data.xmat[self.object_root_id].reshape(3, 3)
        up = mat[:, 2].copy()
        up_z = float(np.clip(up[2], -1.0, 1.0))
        tilt = float(np.rad2deg(np.arccos(up_z)))
        linvel = float(np.linalg.norm(data.cvel[self.object_root_id][3:]))
        angvel = float(np.linalg.norm(data.cvel[self.object_root_id][:3]))
        return ObjectState(
            root_gap=float(root_pos[2] - self.table_top_z(data)),
            xy_dist=float(np.linalg.norm(root_pos[:2] - self.target_xy)),
            tilt_deg=tilt,
            linvel=linvel,
            angvel=angvel,
            root_z=float(root_pos[2]),
            up_x=float(up[0]),
            up_y=float(up[1]),
            up_z=float(up[2]),
        )

    def tcp_world_pos(self, data: mujoco.MjData) -> np.ndarray:
        return data.xpos[self.tcp_id].copy()

    def object_table_contact_force(self, data: mujoco.MjData) -> tuple[float, int, float]:
        total_force = 0.0
        contact_count = 0
        max_penetration = 0.0
        for ci in range(data.ncon):
            con = data.contact[ci]
            b1 = int(self.model.geom_bodyid[con.geom1])
            b2 = int(self.model.geom_bodyid[con.geom2])
            is_pair = (
                (b1 in self.object_body_ids and b2 in self.table_body_ids)
                or (b2 in self.object_body_ids and b1 in self.table_body_ids)
            )
            if not is_pair:
                continue
            cf = np.zeros(6, dtype=np.float64)
            mujoco.mj_contactForce(self.model, data, ci, cf)
            total_force += float(np.linalg.norm(cf[:3]))
            contact_count += 1
            max_penetration = max(max_penetration, float(max(0.0, -con.dist)))
        return total_force, contact_count, max_penetration

    def step_reward(
        self,
        data: mujoco.MjData,
        action: np.ndarray,
        current_force: float,
        new_touch: bool,
        touch_count: int,
        desired_tcp_world_z: float,
        hard_collision: bool,
        no_contact_release: bool = False,
        unlevel_release: bool = False,
    ) -> tuple[float, dict[str, float]]:
        comp = zero_reward_components()
        if not bool(getattr(self.cfg, "pre_release_shaping", False)):
            return 0.0, comp

        if bool(getattr(self.cfg, "contact_guided_placement", False)):
            action = np.asarray(action, dtype=np.float64)
            force = max(0.0, float(current_force))
            contact_min = float(getattr(self.cfg, "contact_force_min", 0.5))
            gentle_max = max(contact_min, float(getattr(self.cfg, "gentle_force_max", 15.0)))
            safe_max = max(gentle_max, float(getattr(self.cfg, "safe_force_max", 30.0)))
            has_contact = bool(force >= contact_min)
            release_gate = float(action[3]) if action.size >= 4 else 0.0
            release_threshold = float(getattr(self.cfg, "release_threshold", 0.40))
            open_strength = float(
                np.clip((release_gate - release_threshold) / max(1.0 - release_threshold, 1e-6), 0.0, 1.0)
            )
            close_strength = float(
                np.clip((release_threshold - release_gate) / max(release_threshold + 1.0, 1e-6), 0.0, 1.0)
            )
            descent_strength = float(max(0.0, -float(action[0]))) if action.size > 0 else 0.0

            comp["r_pre_release_time"] = -float(getattr(self.cfg, "pre_release_time_penalty", 0.0))
            comp["r_pre_release_action"] = -float(getattr(self.cfg, "pre_release_action_penalty", 0.0)) * float(
                np.mean(np.square(action[:3]))
            )
            if no_contact_release:
                comp["r_release_gate"] = -float(getattr(self.cfg, "pre_contact_release_penalty", 0.12)) * max(
                    open_strength,
                    0.25,
                )

            if not has_contact:
                comp["r_pre_release_descent"] = (
                    float(getattr(self.cfg, "pre_contact_descent_reward", 0.03))
                    * descent_strength
                    * close_strength
                )
            else:
                if force <= gentle_max:
                    force_score = 1.0
                else:
                    force_score = float(np.clip((safe_max - force) / max(safe_max - gentle_max, 1e-6), 0.0, 1.0))
                comp["r_contact_touchdown"] = (
                    float(getattr(self.cfg, "gentle_contact_hold_reward", 0.02))
                    * force_score
                    * close_strength
                )
                comp["r_contact_release"] = (
                    float(getattr(self.cfg, "gentle_contact_release_reward", 0.12))
                    * force_score
                    * open_strength
                )
                excess_force = max(0.0, (force - gentle_max) / max(safe_max - gentle_max, 1e-6))
                comp["r_contact_force"] = -float(getattr(self.cfg, "contact_force_penalty", 0.08)) * float(
                    np.clip(excess_force, 0.0, 2.0)
                )
            if hard_collision:
                comp["r_failure"] -= 1.0
            return float(sum(comp.values())), comp

        state = self.object_state(data)
        target_gap = float(getattr(self.cfg, "pre_release_height_target", 0.025))
        tolerance = float(getattr(self.cfg, "pre_release_height_tolerance", 0.015))
        invalid_gap = 0.060
        high_gate_scale = float(
            np.clip(
                (state.root_gap - target_gap) / max(invalid_gap - target_gap, 1e-6),
                0.0,
                1.0,
            )
        )
        height_scale = float(
            np.clip(
                (state.root_gap - target_gap) / max(tolerance, 1e-6),
                0.0,
                1.0,
            )
        )

        comp["r_pre_release_time"] = -float(getattr(self.cfg, "pre_release_time_penalty", 0.0))
        comp["r_pre_release_height"] = -float(getattr(self.cfg, "pre_release_height_penalty", 0.0)) * height_scale
        if state.root_gap > target_gap:
            comp["r_pre_release_descent"] = float(getattr(self.cfg, "pre_release_descent_bonus", 0.0)) * max(
                0.0,
                -float(action[0]),
            )
        comp["r_pre_release_high_gate"] = (
            -float(getattr(self.cfg, "pre_release_high_gate_penalty", 0.0))
            * high_gate_scale
            * max(0.0, float(action[3]))
        )
        tilt_tolerance = float(getattr(self.cfg, "pre_release_tilt_tolerance_deg", 8.0))
        tilt_scale = float(np.clip(state.tilt_deg / max(tilt_tolerance, 1e-6), 0.0, 1.0))
        comp["r_pre_release_tilt"] = -float(getattr(self.cfg, "pre_release_tilt_penalty", 0.0)) * tilt_scale
        comp["r_pre_release_action"] = -float(getattr(self.cfg, "pre_release_action_penalty", 0.0)) * float(
            np.mean(np.square(np.asarray(action[:3], dtype=np.float64)))
        )
        return float(sum(comp.values())), comp

    def terminal_reward(
        self,
        metrics: FinalMetrics,
    ) -> tuple[float, dict[str, float]]:
        comp = zero_reward_components()
        gentle_touchdown_release = bool(getattr(metrics, "gentle_touchdown_release", False))
        release_in_contact = (
            metrics.release_contact_count > 0
            and not gentle_touchdown_release
            and (
                metrics.release_contact_force > float(getattr(self.cfg, "release_contact_force_max", 0.0))
                or metrics.release_contact_penetration
                > float(getattr(self.cfg, "release_contact_penetration_max", 0.0))
            )
        )
        invalid = (
            not metrics.released
            or metrics.timeout
            or metrics.grasp_failed
            or release_in_contact
        )
        if bool(getattr(self.cfg, "mujoco_gentle_stable_reward", False)):
            return self._mujoco_gentle_stable_reward(metrics, comp, invalid)
        if invalid:
            ranges = getattr(self.cfg, "gate_reward_ranges", ((-12.0, -8.0),))
            bases = getattr(self.cfg, "gate_reward_bases", (-10.0,))
            lo, hi = ranges[0]
            base = float(bases[0])
            penalty = 0.0
            penalty += float(getattr(self.cfg, "gate_timeout_penalty", 3.0)) if metrics.timeout else 0.0
            penalty += 1.0 if metrics.grasp_failed else 0.0
            penalty += 1.5 if metrics.pre_release_contact else 0.0
            penalty += 1.5 if release_in_contact else 0.0
            penalty += float(getattr(self.cfg, "gate_no_release_penalty", 3.0)) if not metrics.released else 0.0
            reward = float(np.clip(base - penalty, float(lo), float(hi)))
            comp["r_gate_base"] = base
            comp["r_gate_penalty"] = -penalty
            comp["r_gate_clip"] = reward - (base - penalty)
            return reward, comp
        reward = float(sum(comp.values()))
        return reward, comp

    def _mujoco_gentle_stable_reward(
        self,
        metrics: FinalMetrics,
        comp: dict[str, float],
        invalid: bool,
    ) -> tuple[float, dict[str, float]]:
        cfg = self.cfg
        drop_limit = max(1e-6, float(getattr(cfg, "mujoco_gentle_drop_mm", 10.0)))
        release_tilt_limit = max(1e-6, float(getattr(cfg, "mujoco_stable_release_tilt_deg", 5.0)))
        final_tilt_limit = max(1e-6, float(getattr(cfg, "mujoco_stable_final_tilt_deg", 5.0)))
        slip_limit_mm = max(1e-6, float(getattr(cfg, "mujoco_stable_slip_mm", 2.0)))
        drop_mm = max(0.0, float(metrics.release_root_gap) * 1000.0)
        slip_mm = max(0.0, float(metrics.slip_distance) * 1000.0)
        release_tilt = abs(float(metrics.release_tilt_deg))
        final_tilt = abs(float(metrics.final_tilt_deg))
        motion_scale = max(
            float(metrics.final_linvel) / max(float(getattr(cfg, "stable_linvel_max", 0.06)), 1e-6),
            float(metrics.final_angvel) / max(float(getattr(cfg, "stable_angvel_max", 0.45)), 1e-6),
        )

        if invalid or metrics.pre_release_contact or metrics.no_table_contact:
            penalty = 0.0
            penalty += 3.0 if not metrics.released else 0.0
            penalty += 2.0 if metrics.timeout else 0.0
            penalty += 2.0 if metrics.grasp_failed else 0.0
            penalty += 2.0 if metrics.pre_release_contact else 0.0
            penalty += 1.0 if metrics.no_table_contact else 0.0
            comp["r_mujoco_base"] = float(getattr(cfg, "mujoco_reward_invalid", -12.0)) - penalty
            if not metrics.released and not metrics.grasp_failed:
                drop_score = float(
                    np.clip(
                        (drop_limit * 8.0 - drop_mm) / max(drop_limit * 8.0, 1e-6),
                        0.0,
                        1.0,
                    )
                )
                comp["r_mujoco_drop"] = 2.0 * drop_score
            return float(sum(comp.values())), comp

        drop_score = float(np.clip((drop_limit * 3.0 - drop_mm) / max(drop_limit * 3.0, 1e-6), 0.0, 1.0))
        gentle = bool(drop_mm <= drop_limit)
        release_tilt_score = float(np.clip((release_tilt_limit * 3.0 - release_tilt) / max(release_tilt_limit * 3.0, 1e-6), 0.0, 1.0))
        final_tilt_score = float(np.clip((final_tilt_limit * 3.0 - final_tilt) / max(final_tilt_limit * 3.0, 1e-6), 0.0, 1.0))
        slip_score = float(np.clip((slip_limit_mm * 4.0 - slip_mm) / max(slip_limit_mm * 4.0, 1e-6), 0.0, 1.0))
        motion_score = float(np.clip(2.0 - motion_scale, 0.0, 1.0))
        pose_ok = bool(release_tilt <= release_tilt_limit and final_tilt <= final_tilt_limit)
        slip_ok = bool(slip_mm <= slip_limit_mm)
        motion_ok = bool(motion_scale <= 1.0)
        stable = bool(gentle and pose_ok and slip_ok and motion_ok)

        if stable:
            base = float(getattr(cfg, "mujoco_reward_success_base", 20.0))
        elif gentle and slip_ok:
            base = float(getattr(cfg, "mujoco_reward_gentle_base", 6.0))
        elif gentle:
            # Privileged-physics baseline optimizes stable set-downs; a low release height that
            # immediately slides is not a useful elite sample. Keep only a small
            # shaping base so slip cannot be outweighed by drop/tilt terms.
            base = min(float(getattr(cfg, "mujoco_reward_gentle_base", 6.0)), 2.0)
        else:
            base = float(getattr(cfg, "mujoco_reward_released_base", -4.0))
        comp["r_mujoco_base"] = base
        comp["r_mujoco_drop"] = float(getattr(cfg, "mujoco_reward_drop_weight", 5.0)) * (drop_score - 1.0)
        comp["r_mujoco_release_tilt"] = float(getattr(cfg, "mujoco_reward_tilt_weight", 4.0)) * (release_tilt_score - 1.0)
        comp["r_mujoco_final_tilt"] = float(getattr(cfg, "mujoco_reward_tilt_weight", 4.0)) * (final_tilt_score - 1.0)
        slip_weight = float(getattr(cfg, "mujoco_reward_slip_weight", 3.0))
        if slip_ok:
            comp["r_mujoco_slip"] = slip_weight * (slip_score - 1.0)
        else:
            slip_excess_ratio = max(0.0, (slip_mm - slip_limit_mm) / max(slip_limit_mm, 1e-6))
            comp["r_mujoco_slip"] = -min(30.0, slip_weight * (1.0 + slip_excess_ratio))
        comp["r_mujoco_motion"] = float(getattr(cfg, "mujoco_reward_motion_weight", 1.0)) * (motion_score - 1.0)
        return float(sum(comp.values())), comp

    def build_final_metrics(
        self,
        data: mujoco.MjData,
        *,
        released: bool,
        release_state: ObjectState | None,
        timeout: bool,
        grasp_failed: bool,
        pre_release_contact: bool = False,
        **_unused,
    ) -> FinalMetrics:
        cfg = self.cfg
        final_state = self.object_state(data)
        release_gap = release_state.root_gap if release_state is not None else final_state.root_gap
        release_tilt = release_state.tilt_deg if release_state is not None else final_state.tilt_deg
        release_linvel = release_state.linvel if release_state is not None else final_state.linvel
        release_angvel = release_state.angvel if release_state is not None else final_state.angvel
        release_t = float(_unused.get("release_t", 0.0))
        early_release = bool(released) and release_t < float(getattr(cfg, "min_release_time_s", 0.0))
        release_too_fast = bool(released) and (
            release_linvel > float(getattr(cfg, "release_linvel_max", 1e9))
            or release_angvel > float(getattr(cfg, "release_angvel_max", 1e9))
        )
        peak_contact_force = float(_unused.get("peak_contact_force", 0.0))
        release_contact_force = float(_unused.get("release_contact_force", 0.0))
        release_contact_count = int(_unused.get("release_contact_count", 0))
        release_contact_penetration = float(_unused.get("release_contact_penetration", 0.0))
        gentle_touchdown_release = bool(_unused.get("gentle_touchdown_release", False))
        force_sum = float(_unused.get("force_sum", 0.0))
        force_samples = int(_unused.get("force_samples", 0))
        touch_count = int(_unused.get("touch_count", 0))
        slip_distance = float(_unused.get("slip_distance", 0.0))
        max_post_release_root_gap = float(_unused.get("max_post_release_root_gap", final_state.root_gap))
        hard_collision = bool(_unused.get("hard_collision", False))
        mean_force = float(force_sum / max(force_samples, 1))
        if bool(getattr(cfg, "contact_guided_placement", False)):
            no_contact = peak_contact_force < cfg.contact_force_min
        else:
            no_contact = touch_count < cfg.min_touch_attempts or peak_contact_force < cfg.contact_force_min
        fallen = final_state.tilt_deg > cfg.fallen_tilt_deg
        dropped = final_state.root_gap < cfg.drop_root_gap_min
        bounced = max_post_release_root_gap > cfg.bounce_root_gap_max
        out_of_bounds = final_state.xy_dist > cfg.out_of_bounds_radius
        too_much_slip = slip_distance > cfg.slip_fail_radius
        release_in_contact = (
            release_contact_count > 0
            and not gentle_touchdown_release
            and (
                release_contact_force > float(getattr(cfg, "release_contact_force_max", 0.0))
                or release_contact_penetration > float(getattr(cfg, "release_contact_penetration_max", 0.0))
            )
        )
        height_failure = (dropped or bounced) and not bool(getattr(cfg, "contact_guided_placement", False))
        stable = (
            bool(released)
            and not bool(timeout)
            and not bool(grasp_failed)
            and not bool(pre_release_contact)
            and not release_in_contact
            and not hard_collision
            and not height_failure
            and not out_of_bounds
            and not too_much_slip
            and not no_contact
            and final_state.linvel <= cfg.stable_linvel_max
            and final_state.angvel <= cfg.stable_angvel_max
        )
        if bool(getattr(cfg, "mujoco_gentle_stable_reward", False)):
            strict_drop = max(0.0, float(release_gap) * 1000.0) <= float(
                getattr(cfg, "mujoco_gentle_drop_mm", 10.0)
            )
            strict_pose = (
                abs(float(release_tilt)) <= float(getattr(cfg, "mujoco_stable_release_tilt_deg", 5.0))
                and abs(float(final_state.tilt_deg)) <= float(getattr(cfg, "mujoco_stable_final_tilt_deg", 5.0))
            )
            strict_slip = float(slip_distance) * 1000.0 <= float(getattr(cfg, "mujoco_stable_slip_mm", 2.0))
            strict_motion = (
                final_state.linvel <= cfg.stable_linvel_max
                and final_state.angvel <= cfg.stable_angvel_max
            )
            stable = bool(
                bool(released)
                and not bool(timeout)
                and not bool(grasp_failed)
                and not bool(pre_release_contact)
                and not release_in_contact
                and not out_of_bounds
                and not no_contact
                and strict_drop
                and strict_pose
                and strict_slip
                and strict_motion
            )
        success = (
            stable
            and final_state.linvel <= cfg.success_linvel_max
            and final_state.angvel <= cfg.success_angvel_max
            and final_state.xy_dist <= cfg.success_xy_radius
            and slip_distance <= cfg.success_slip_max
        )
        if bool(getattr(cfg, "mujoco_gentle_stable_reward", False)):
            success = bool(stable)
        post_release_bounce_mm = max(0.0, max_post_release_root_gap - final_state.root_gap) * 1000.0

        metrics = FinalMetrics(
            released=released,
            success=success,
            stable=stable,
            hard_collision=hard_collision,
            fallen=fallen,
            dropped=dropped,
            bounced=bounced,
            out_of_bounds=out_of_bounds,
            too_much_slip=too_much_slip,
            no_table_contact=no_contact,
            timeout=timeout,
            grasp_failed=grasp_failed,
            pre_release_contact=bool(pre_release_contact),
            gentle_touchdown_release=bool(gentle_touchdown_release),
            early_release=bool(early_release),
            release_too_fast=bool(release_too_fast),
            touch_count=touch_count,
            release_t=float(release_t),
            release_root_gap=float(release_gap),
            release_tilt_deg=float(release_tilt),
            release_linvel=float(release_linvel),
            release_angvel=float(release_angvel),
            final_root_gap=float(final_state.root_gap),
            final_xy_dist=float(final_state.xy_dist),
            final_tilt_deg=float(final_state.tilt_deg),
            final_linvel=float(final_state.linvel),
            final_angvel=float(final_state.angvel),
            peak_contact_force=peak_contact_force,
            release_contact_force=release_contact_force,
            release_contact_count=release_contact_count,
            release_contact_penetration=release_contact_penetration,
            mean_contact_force=mean_force,
            slip_distance=slip_distance,
            max_post_release_root_gap=max_post_release_root_gap,
            post_release_bounce_mm=float(post_release_bounce_mm),
            reward=0.0,
        )
        reward, _ = self.terminal_reward(metrics)
        return FinalMetrics(**{**asdict(metrics), "reward": reward})
