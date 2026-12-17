from __future__ import annotations

import os
import uuid
from collections import deque
from pathlib import Path

import cv2
import numpy as np

try:
    from .config import TASK_CFG, PlaceTaskConfig
except ImportError:
    from config import TASK_CFG, PlaceTaskConfig

os.environ.setdefault("MUJOCO_GL", TASK_CFG.mujoco_gl)

import mujoco

try:
    from .placement_reward import (
        PlacementReward,
        ObjectState,
        metrics_to_dict,
        state_to_dict,
        zero_reward_components,
    )
    from .ik_utils import axis_from_roll_pitch, solve_ik, world_to_ik
except ImportError:
    from placement_reward import (
        PlacementReward,
        ObjectState,
        metrics_to_dict,
        state_to_dict,
        zero_reward_components,
    )
    from ik_utils import axis_from_roll_pitch, solve_ik, world_to_ik


_CAM3_POS = np.array([0.4, -0.60, 1.03], dtype=np.float64)
_CAM3_TARGET = np.array([0.4, -0.25, 0.86], dtype=np.float64)


def _third_person_scene_path(scene_xml: str) -> str:
    """Return a scene path with the third_person camera injected when absent."""
    scene_path = Path(scene_xml)
    text = scene_path.read_text(encoding="utf-8")
    if 'name="third_person"' in text or "name='third_person'" in text:
        return str(scene_path)

    fwd = _CAM3_TARGET - _CAM3_POS
    fwd /= np.linalg.norm(fwd)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, world_up)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    up /= np.linalg.norm(up)
    xyaxes = (
        f"{right[0]:.4f} {right[1]:.4f} {right[2]:.4f}  "
        f"{up[0]:.4f} {up[1]:.4f} {up[2]:.4f}"
    )
    pos_str = f"{_CAM3_POS[0]} {_CAM3_POS[1]} {_CAM3_POS[2]}"
    cam_xml = (
        f'\n    <camera name="third_person" pos="{pos_str}" '
        f'xyaxes="{xyaxes}" fovy="60"/>\n'
    )
    injected = text.replace("</worldbody>", cam_xml + "  </worldbody>")
    tmp_path = scene_path.with_name(f"_tmp_{scene_path.stem}_third_person.xml")
    if not tmp_path.exists() or tmp_path.read_text(encoding="utf-8") != injected:
        tmp_path.write_text(injected, encoding="utf-8")
    return str(tmp_path)


class AdaptivePlaceEnv:
    """MuJoCo object placement task with visual + privileged physics history.

    Reset performs the scripted grasp with the real
    gripper contacts. RL starts after the object is held above the target area.
    """

    INITIAL_Q = np.array([0.754, 0.06, 1.32, 0.06, 1.51, 0.0], dtype=np.float64)
    APPROACH_Q = np.array([0.710342, -0.029113, 1.103288, 0.503454, 1.570533, -0.710855], dtype=np.float64)
    PREGRASP_Q = np.array([0.659850, 0.073626, 1.041954, 0.463397, 1.570566, -0.660314], dtype=np.float64)
    GRASP_Q_HOLD = np.array([0.672164, -0.021345, 1.853353, -0.254045, 1.570532, -0.672589], dtype=np.float64)
    GRASP_Q = np.array([0.67099965, 0.17584803, 2.11589379, -0.72094549, 1.57079633, -0.69902374], dtype=np.float64)
    POST_LIFT_Q = np.array([0.710355, -0.122883, 1.831989, -0.148594, 1.566199, -0.711336], dtype=np.float64)

    def __init__(
        self,
        cfg: PlaceTaskConfig = TASK_CFG,
        *,
        record_video: bool = False,
        video_path: str | None = None,
        video_camera: str = "agentview",
        record_full_episode: bool = False,
        seed: int | None = None,
    ):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)

        scene_xml = (
            _third_person_scene_path(cfg.scene_xml)
            if record_video and video_camera == "third_person"
            else cfg.scene_xml
        )
        self.m = mujoco.MjModel.from_xml_path(scene_xml)
        self.d = mujoco.MjData(self.m)
        self.m.vis.global_.offwidth = cfg.vid_w
        self.m.vis.global_.offheight = cfg.vid_h
        self.pol_renderer = mujoco.Renderer(self.m, height=cfg.vis_h, width=cfg.vis_w)
        self.video_renderer = mujoco.Renderer(self.m, height=cfg.vid_h, width=cfg.vid_w)
        self.reward_helper = PlacementReward(self.m, cfg)

        self.object_id = self.reward_helper.object_root_id
        self.table_geom_id = self.reward_helper.table_geom_id
        self.tcp_id = self.reward_helper.tcp_id
        self.object_joint_id = int(self.m.body_jntadr[self.object_id])
        self.object_qadr = int(self.m.jnt_qposadr[self.object_joint_id])
        self.robot_base_body_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "robot_base")
        self.site_rim_py = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "object_rim_py")

        self.nominal_geom_friction = self.m.geom_friction.copy()
        self.nominal_geom_pos = self.m.geom_pos.copy()
        self.nominal_body_pos = self.m.body_pos.copy()
        self.object_collision_geoms = [
            gid
            for gid in range(self.m.ngeom)
            if int(self.m.geom_bodyid[gid]) in self.reward_helper.object_body_ids
            and gid != mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, "target_object_visual")
        ]

        self.frame_buf: deque[np.ndarray] = deque(maxlen=cfg.frame_stack)
        self.state_buf: deque[np.ndarray] = deque(maxlen=cfg.frame_stack)
        self.zero_audio_obs = np.zeros((cfg.frame_stack, cfg.audio_obs_dim), dtype=np.float32)

        self.record_video = record_video
        self.video_path = video_path
        self.video_camera = video_camera
        self.record_full_episode = record_full_episode
        self.video_writer: cv2.VideoWriter | None = None
        self.video_frame_counter = 0
        self.sim_video_counter = 0
        self.sim_steps_per_video_frame = max(1, int(round(1.0 / (cfg.vid_fps * cfg.sim_dt))))
        self.release_video_frame_idx = -1
        self.collision_events: list[dict[str, float]] = []
        self._active_collision_event: dict[str, float] | None = None

        self.reset_info: dict = {}
        self.last_info: dict = {}
        self.done = False
        self.grasp_failed = False
        self.released = False
        self.release_state: ObjectState | None = None
        self.current_q = self.POST_LIFT_Q.copy()
        self.desired_tcp_world = np.zeros(3, dtype=np.float64)
        self.episode_start_tcp_z = 0.0
        self.desired_roll = 0.0
        self.desired_pitch = 0.0
        self.locked_wrist_yaw = float(self.POST_LIFT_Q[5])
        self.last_action = np.zeros(cfg.action_dim, dtype=np.float32)

        self.touch_count = 0
        self.in_contact = False
        self.current_force = 0.0
        self.current_contact_count = 0
        self.peak_contact_force = 0.0
        self.force_sum = 0.0
        self.force_samples = 0
        self.first_touch_xy: np.ndarray | None = None
        self.release_xy: np.ndarray | None = None
        self.slip_distance = 0.0
        self.max_slip_distance = 0.0
        self.max_post_release_root_gap = -1e9
        self.paper_contact_window_started = False
        self.paper_contact_window_steps_remaining = 0
        self.paper_contact_window_start_xy: np.ndarray | None = None
        self.paper_contact_window_max_tilt_deg = 0.0
        self.paper_contact_window_max_slip_m = 0.0
        self.paper_contact_window_max_linvel = 0.0
        self.paper_contact_window_max_angvel = 0.0
        self.hard_collision = False
        self.step_count = 0
        self.table_height_offset = 0.0
        self.table_friction_scale = 1.0
        self.object_friction_scale = 1.0
        self.robot_base_offset_z = float(cfg.robot_base_offset_z)
        self.robot_base_z = float(cfg.robot_base_z + cfg.robot_base_offset_z)
        self.no_contact_release_attempted = False
        self.unlevel_release_attempted = False
        self.pre_release_contact_attempted = False
        self.in_gentle_touchdown = False
        self.gentle_touchdown_z = 0.0
        self.gentle_touchdown_step = -1
        self.release_guard_suppressed = False
        self.release_guard_suppressed_count = 0
        self.episode_start_tcp_z = 0.0
        self.first_contact_force = 0.0
        self.first_contact_z = 0.0

    @property
    def target_xy(self) -> np.ndarray:
        return np.array([self.cfg.target_x, self.cfg.target_y], dtype=np.float64)

    def close(self):
        self._stop_video()
        self.pol_renderer.close()
        self.video_renderer.close()

    # ------------------------------------------------------------------
    # Reset and scripted grasp
    # ------------------------------------------------------------------
    def reset(self, seed: int | None = None) -> dict:
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))
        self._stop_video()
        self.done = False
        self.released = False
        self.grasp_failed = False
        self.release_state = None
        self.frame_buf.clear()
        self.state_buf.clear()
        self.last_action = np.zeros(self.cfg.action_dim, dtype=np.float32)
        self.last_info = {}

        for attempt in range(self.cfg.reset_grasp_retries + 1):
            self._reset_episode_state()
            self._randomize_model()
            self._reset_data_with_object()
            if self.record_full_episode:
                self._start_video_if_needed()
                self._record_video_frame()
            self._run_scripted_grasp()
            if self._move_grasped_object_to_place_start():
                self.grasp_failed = False
                break
            self.grasp_failed = True
            self.reset_info["failed_attempt"] = attempt

        if not self.grasp_failed and self.cfg.reset_auto_descent:
            self._auto_descent_to_contact()
            self._clear_episode_tracking_after_reset_setup()

        self._start_video_if_needed()
        self._record_video_frame()
        obs = self._make_obs()
        return obs

    def _reset_episode_state(self):
        self.touch_count = 0
        self.in_contact = False
        self.current_force = 0.0
        self.current_contact_count = 0
        self.peak_contact_force = 0.0
        self.force_sum = 0.0
        self.force_samples = 0
        self.first_touch_xy = None
        self.release_xy = None
        self.slip_distance = 0.0
        self.max_slip_distance = 0.0
        self.max_post_release_root_gap = -1e9
        self.paper_contact_window_started = False
        self.paper_contact_window_steps_remaining = 0
        self.paper_contact_window_start_xy = None
        self.paper_contact_window_max_tilt_deg = 0.0
        self.paper_contact_window_max_slip_m = 0.0
        self.paper_contact_window_max_linvel = 0.0
        self.paper_contact_window_max_angvel = 0.0
        self.hard_collision = False
        self.step_count = 0
        self.reset_info = {}
        self.no_contact_release_attempted = False
        self.unlevel_release_attempted = False
        self.pre_release_contact_attempted = False
        self.in_gentle_touchdown = False
        self.gentle_touchdown_z = 0.0
        self.gentle_touchdown_step = -1
        self.release_guard_suppressed = False
        self.release_guard_suppressed_count = 0
        self.first_contact_force = 0.0
        self.first_contact_z = 0.0
        self.release_video_frame_idx = -1
        self.collision_events = []
        self._active_collision_event = None

    def _randomize_model(self):
        self.m.geom_friction[:] = self.nominal_geom_friction
        self.m.geom_pos[:] = self.nominal_geom_pos
        self.m.body_pos[:] = self.nominal_body_pos

        self.table_height_offset = 0.0
        self.table_friction_scale = 1.0
        self.object_friction_scale = 1.0

        self.m.body_pos[self.robot_base_body_id, 2] = self.robot_base_z

    def _reset_data_with_object(self):
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[:6] = self.INITIAL_Q
        self.d.ctrl[:6] = self.INITIAL_Q
        self.d.ctrl[6:10] = np.asarray(self.cfg.gripper_open, dtype=np.float64)

        yaw = np.deg2rad(self.rng.uniform(-self.cfg.object_yaw_noise_deg, self.cfg.object_yaw_noise_deg))
        q = np.array([np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)], dtype=np.float64)
        table_top = self.cfg.nominal_table_top_z + self.table_height_offset
        xy_noise = self.rng.uniform(-self.cfg.object_xy_noise, self.cfg.object_xy_noise, size=2)
        self.d.qpos[self.object_qadr : self.object_qadr + 3] = np.array(
            [0.3304 + xy_noise[0], 0.0904 + xy_noise[1], table_top + 0.020],
            dtype=np.float64,
        )
        self.d.qpos[self.object_qadr + 3 : self.object_qadr + 7] = q
        mujoco.mj_forward(self.m, self.d)
        for _ in range(500):
            mujoco.mj_step(self.m, self.d)

    def _run_scripted_grasp(self):
        self._interp_move(self.INITIAL_Q, self.APPROACH_Q, 400)
        self._interp_move(self.APPROACH_Q, self.PREGRASP_Q, 400)
        self.d.ctrl[6:10] = np.asarray(self.cfg.gripper_open, dtype=np.float64)
        self._interp_move(self.PREGRASP_Q, self.GRASP_Q_HOLD, 1200)
        self._step_raw(250)
        self._interp_move(self.GRASP_Q_HOLD, self.GRASP_Q, 300)
        self._step_raw(100)
        self.d.ctrl[6:10] = np.asarray(self.cfg.gripper_half, dtype=np.float64)
        self._step_raw(150)
        self.d.ctrl[6:10] = np.asarray(self.cfg.gripper_closed, dtype=np.float64)
        self._step_raw(400)
        self._interp_move(self.GRASP_Q, self.POST_LIFT_Q, 800)
        self.current_q = self.POST_LIFT_Q.copy()

    def _move_grasped_object_to_place_start(self) -> bool:
        table_top = self.reward_helper.table_top_z(self.d)
        object_z_after_lift = float(self.d.xpos[self.object_id][2])
        grabbed = object_z_after_lift > table_top + 0.035
        if not grabbed:
            self.reset_info["grasp_failed_reason"] = "object_not_lifted"
            return False

        initial_tilt = np.deg2rad(self.cfg.initial_tool_tilt_deg)
        self.desired_roll = float(
            np.deg2rad(self.cfg.nominal_tool_roll_deg)
            + self.rng.uniform(-initial_tilt, initial_tilt)
        )
        self.desired_pitch = float(
            np.deg2rad(self.cfg.nominal_tool_pitch_deg)
            + self.rng.uniform(-initial_tilt, initial_tilt)
        )
        start_height = self.cfg.start_tcp_height_above_table
        if self.cfg.start_tcp_height_noise > 0.0:
            start_height += float(
                self.rng.uniform(-self.cfg.start_tcp_height_noise, self.cfg.start_tcp_height_noise)
            )
        requested_start_height = float(start_height)
        start_height = max(float(start_height), float(self.cfg.min_start_tcp_height_above_table))
        self.desired_tcp_world = np.array(
            [
                self.cfg.target_x,
                self.cfg.target_y,
                table_top + start_height,
            ],
            dtype=np.float64,
        )
        self.episode_start_tcp_z = float(self.desired_tcp_world[2])
        axis = axis_from_roll_pitch(self.desired_roll, self.desired_pitch)
        target_ik = world_to_ik(self.desired_tcp_world, self.robot_base_z)
        locked_j6 = float(self.current_q[5])
        target_q, ik_err = solve_ik(
            target_ik,
            initial_active=self.current_q,
            yaw_deg=15.0,
            axis_down=axis,
            max_attempts=4,
        )
        if self.cfg.lock_wrist_yaw:
            target_q[5] = locked_j6
        self._interp_move(self.current_q, target_q, 1200)
        self.current_q = target_q.copy()
        self.locked_wrist_yaw = float(self.current_q[5])
        self._step_raw(80)

        if self.cfg.reset_level_object:
            # Optional reset behavior. Default training leaves a small
            # residual tilt so the policy must learn the final angle correction.
            for _ in range(30):
                state = self.reward_helper.object_state(self.d)
                if state.tilt_deg < self.cfg.reset_level_stop_tilt_deg:
                    break
                self.desired_roll += float(np.clip(-0.6 * state.up_y, -0.04, 0.04))
                self.desired_pitch += float(np.clip(0.6 * state.up_x, -0.04, 0.04))
                max_tilt = np.deg2rad(self.cfg.max_abs_tool_tilt_deg)
                self.desired_roll = float(np.clip(self.desired_roll, -max_tilt, max_tilt))
                self.desired_pitch = float(np.clip(self.desired_pitch, -max_tilt, max_tilt))
                axis = axis_from_roll_pitch(self.desired_roll, self.desired_pitch)
                target_ik = world_to_ik(self.desired_tcp_world, self.robot_base_z)
                q, _ = solve_ik(
                    target_ik,
                    initial_active=self.current_q,
                    yaw_deg=15.0,
                    axis_down=axis,
                    max_attempts=2,
                )
                if self.cfg.lock_wrist_yaw:
                    q[5] = self.locked_wrist_yaw
                self._interp_move(self.current_q, q, 80)
                self.current_q = q.copy()
                self._step_raw(40)

        table_top = self.reward_helper.table_top_z(self.d)
        _, transfer_contact_count, _ = self.reward_helper.object_table_contact_force(self.d)
        held_gap_min = float(getattr(self.cfg, "transfer_held_root_gap_min", 0.012))
        held = (
            float(self.d.xpos[self.object_id][2]) > table_top + held_gap_min
            and int(transfer_contact_count) <= 0
        )
        if not held:
            self.reset_info["grasp_failed_reason"] = "lost_during_transfer"
            return False
        self.reset_info.update(
            {
                "robot_base_z": self.robot_base_z,
                "requested_start_tcp_height": float(requested_start_height),
                "start_tcp_height": float(start_height),
                "initial_tool_roll_deg": float(np.rad2deg(self.desired_roll)),
                "initial_tool_pitch_deg": float(np.rad2deg(self.desired_pitch)),
                "initial_tool_tilt_deg": float(np.rad2deg(np.hypot(self.desired_roll, self.desired_pitch))),
                "start_object_tilt_deg": float(self.reward_helper.object_state(self.d).tilt_deg),
                "start_ik_err": float(ik_err),
            }
        )
        return True

    def _auto_descent_to_contact(self) -> bool:
        """Scripted one-shot descent to ~2-3cm object root gap, no contact, no retraction.

        The object descends to the target height in one smooth motion, then
        the policy decides when to release. No probing contact, no back-off.
        """
        table_top = self.reward_helper.table_top_z(self.d)
        locked_j6 = float(self.current_q[5])
        target_gap_m = float(self.cfg.auto_descent_target_root_gap)
        max_steps = 300

        for _ in range(max_steps):
            state = self.reward_helper.object_state(self.d)
            if state.root_gap <= target_gap_m + 0.003:
                break
            self.desired_tcp_world[2] -= self.cfg.auto_descent_speed
            self.desired_tcp_world[2] = max(self.desired_tcp_world[2], table_top + self.cfg.min_tcp_height_above_table)

            axis = axis_from_roll_pitch(self.desired_roll, self.desired_pitch)
            target_ik = world_to_ik(self.desired_tcp_world, self.robot_base_z)
            q, _ = solve_ik(
                target_ik,
                initial_active=self.current_q,
                yaw_deg=None,
                axis_down=axis,
                max_attempts=1,
            )
            q[5] = locked_j6
            self.current_q = q.copy()
            self.d.ctrl[:6] = q
            self._tracked_sim(self.cfg.action_repeat, record_last=True)

        return True

    def _clear_episode_tracking_after_reset_setup(self):
        """Drop setup-contact bookkeeping before the RL episode starts."""
        self.touch_count = 0
        self.in_contact = False
        self.current_force = 0.0
        self.current_contact_count = 0
        self.peak_contact_force = 0.0
        self.force_sum = 0.0
        self.force_samples = 0
        self.first_touch_xy = None
        self.release_xy = None
        self.slip_distance = 0.0
        self.max_slip_distance = 0.0
        self.max_post_release_root_gap = -1e9
        self.paper_contact_window_started = False
        self.paper_contact_window_steps_remaining = 0
        self.paper_contact_window_start_xy = None
        self.paper_contact_window_max_tilt_deg = 0.0
        self.paper_contact_window_max_slip_m = 0.0
        self.paper_contact_window_max_linvel = 0.0
        self.paper_contact_window_max_angvel = 0.0
        self.hard_collision = False
        self.no_contact_release_attempted = False
        self.unlevel_release_attempted = False
        self.pre_release_contact_attempted = False
        self.in_gentle_touchdown = False
        self.gentle_touchdown_z = 0.0
        self.gentle_touchdown_step = -1
        self.release_guard_suppressed = False
        self.release_guard_suppressed_count = 0
        self.release_video_frame_idx = -1
        self.release_xy = None
        self.collision_events = []
        self._active_collision_event = None

    def _interp_move(self, q_from: np.ndarray, q_to: np.ndarray, steps: int):
        for i in range(steps):
            a = (i + 1) / steps
            q = (1.0 - a) * q_from + a * q_to
            self.d.ctrl[:6] = q
            mujoco.mj_step(self.m, self.d)
            self._maybe_record_full_episode_frame()

    def _step_raw(self, steps: int):
        for _ in range(steps):
            mujoco.mj_step(self.m, self.d)
            self._maybe_record_full_episode_frame()

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------
    def _render_policy_frame(self) -> np.ndarray:
        self.pol_renderer.update_scene(self.d, camera="egocentric")
        return self.pol_renderer.render().copy()

    def _get_visual_obs(self) -> np.ndarray:
        frame = self._render_policy_frame()
        if not self.frame_buf:
            for _ in range(self.cfg.frame_stack):
                self.frame_buf.append(frame)
        else:
            self.frame_buf.append(frame)
        stacked = np.concatenate(list(self.frame_buf), axis=-1)
        return stacked.transpose(2, 0, 1).astype(np.uint8)

    def _get_state_frame(self) -> np.ndarray:
        if self.cfg.state_dim == 0:
            return np.empty((0,), dtype=np.float32)

        state = self.reward_helper.object_state(self.d)
        tcp = self.reward_helper.tcp_world_pos(self.d)
        table_top = self.reward_helper.table_top_z(self.d)
        target_xy = self.target_xy
        grip_closed = float(np.mean(self.d.ctrl[6:10]) / max(self.cfg.gripper_closed))
        max_tilt_rad = np.deg2rad(self.cfg.max_abs_tool_tilt_deg)
        # Binary contact signal (simulates audio: heard contact or not)
        contact_now = float(self.current_force >= self.cfg.contact_force_min)
        has_contacted = float(self.touch_count > 0)
        values = np.array(
            [
                (self.d.xpos[self.object_id][0] - target_xy[0]) / 0.20,  # object-target x (visual)
                (self.d.xpos[self.object_id][1] - target_xy[1]) / 0.20,  # object-target y (visual)
                state.root_gap / 0.20,                                  # object height (visual)
                state.up_x,                                             # tilt (visual)
                state.up_y,                                             # tilt (visual)
                state.up_z,                                             # tilt (visual)
                state.tilt_deg / 45.0,                                  # tilt scalar (visual)
                (tcp[0] - target_xy[0]) / 0.20,                        # tcp-target x (proprioception)
                (tcp[1] - target_xy[1]) / 0.20,                        # tcp-target y (proprioception)
                (tcp[2] - table_top) / 0.25,                           # tcp height (proprioception)
                self.desired_roll / max(max_tilt_rad, 1e-6),           # commanded roll
                self.desired_pitch / max(max_tilt_rad, 1e-6),          # commanded pitch
                grip_closed,                                            # gripper state
                contact_now,                                            # audio: touching now
                has_contacted,                                          # audio: ever touched
                self.touch_count / self.cfg.max_touch_attempts,        # probe count
                self.step_count / self.cfg.max_episode_steps,          # time budget
                float(self.released),
                self.last_action[0],
                self.last_action[1],
                self.last_action[2],
                self.last_action[3],
            ],
            dtype=np.float32,
        )
        return np.clip(values, -5.0, 5.0)

    def _get_state_obs(self) -> np.ndarray:
        frame = self._get_state_frame()
        if not self.state_buf:
            for _ in range(self.cfg.frame_stack):
                self.state_buf.append(frame)
        else:
            self.state_buf.append(frame)
        return np.stack(list(self.state_buf), axis=0).astype(np.float32)

    def _make_obs(self) -> dict:
        return {
            "visual": self._get_visual_obs(),
            "audio": self.zero_audio_obs.copy(),
            "state": self._get_state_obs(),
            "gripper": np.empty((self.cfg.gripper_obs_dim,), dtype=np.float32),
        }

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------
    def step(self, action: np.ndarray) -> tuple[dict, float, bool, dict]:
        if self.done:
            return self._make_obs(), 0.0, True, self.last_info

        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.size != self.cfg.action_dim:
            raise ValueError(f"Expected action_dim={self.cfg.action_dim}, got {action.size}")
        action = np.clip(action, -1.0, 1.0)
        self.last_action = action.copy()
        obs_video_time_sec = self._video_time_sec()

        if self.grasp_failed:
            return self._terminate_without_release(
                timeout=False,
                grasp_failed=True,
                obs_video_time_sec=obs_video_time_sec,
            )

        self.step_count += 1
        release_requested = bool(action[3] > self.cfg.release_threshold)
        self.no_contact_release_attempted = False
        self.unlevel_release_attempted = False
        self.release_guard_suppressed = False

        table_top = self.reward_helper.table_top_z(self.d)
        self.desired_tcp_world[2] += float(action[0]) * self.cfg.max_delta_z
        min_z = table_top + self.cfg.min_tcp_height_above_table
        max_z = table_top + self.cfg.max_tcp_height_above_table
        max_lift = float(getattr(self.cfg, "max_lift_above_start_m", 0.0))
        if max_lift >= 0.0 and self.episode_start_tcp_z > 0.0:
            max_z = min(max_z, float(self.episode_start_tcp_z) + max_lift)
        # After a gentle touchdown, the object already rests on the table. Forbid
        # any further descent (clamp to the height at touchdown) so the policy
        # cannot turn a soft set-down into a hard ram while it decides to release.
        if self.in_gentle_touchdown:
            min_z = max(min_z, float(self.gentle_touchdown_z))
            self.desired_tcp_world[2] = max(self.desired_tcp_world[2], float(self.gentle_touchdown_z))
        self.desired_tcp_world[2] = float(np.clip(self.desired_tcp_world[2], min_z, max_z))

        max_abs_tilt = np.deg2rad(self.cfg.max_abs_tool_tilt_deg)
        if bool(getattr(self.cfg, "absolute_tool_tilt_action", False)):
            absolute_max = np.deg2rad(
                min(
                    float(getattr(self.cfg, "absolute_tool_tilt_max_deg", self.cfg.max_abs_tool_tilt_deg)),
                    float(self.cfg.max_abs_tool_tilt_deg),
                )
            )
            self.desired_roll = float(np.clip(float(action[1]) * absolute_max, -max_abs_tilt, max_abs_tilt))
            self.desired_pitch = float(np.clip(float(action[2]) * absolute_max, -max_abs_tilt, max_abs_tilt))
        else:
            self.desired_roll = float(
                np.clip(
                    self.desired_roll + float(action[1]) * np.deg2rad(self.cfg.max_delta_angle_deg),
                    -max_abs_tilt,
                    max_abs_tilt,
                )
            )
            self.desired_pitch = float(
                np.clip(
                    self.desired_pitch + float(action[2]) * np.deg2rad(self.cfg.max_delta_angle_deg),
                    -max_abs_tilt,
                    max_abs_tilt,
                )
            )

        axis = axis_from_roll_pitch(self.desired_roll, self.desired_pitch)
        target_ik = world_to_ik(self.desired_tcp_world, self.robot_base_z)
        q, ik_err = solve_ik(
            target_ik,
            initial_active=self.current_q,
            yaw_deg=15.0,
            axis_down=axis,
            max_attempts=1,
        )
        if self.cfg.lock_wrist_yaw:
            q[5] = self.locked_wrist_yaw
        self.current_q = q.copy()
        self.d.ctrl[:6] = q
        new_touch = self._tracked_sim(self.cfg.action_repeat, record_last=True)

        if (
            self.cfg.single_placement_attempt
            and new_touch
            and not self.in_gentle_touchdown
            and not bool(getattr(self.cfg, "contact_guided_placement", False))
        ):
            force, _, penetration = self.reward_helper.object_table_contact_force(self.d)
            step_peak_force = max(float(force), float(getattr(self, "last_step_peak_force", 0.0)))
            force_max = float(getattr(self.cfg, "gentle_touchdown_force_max", 8.0))
            hard_max = float(getattr(self.cfg, "hard_force_max", 60.0))
            pen_max = float(getattr(self.cfg, "gentle_touchdown_penetration_max", 0.002))
            if force <= force_max and step_peak_force <= hard_max and penetration <= pen_max:
                self.in_gentle_touchdown = True
                self.gentle_touchdown_z = float(self.desired_tcp_world[2])
                self.gentle_touchdown_step = int(self.step_count)

        if (
            release_requested
            and bool(getattr(self.cfg, "suppress_release_above_root_gap", True))
            and not self.in_gentle_touchdown
        ):
            root_gap = float(self.reward_helper.object_state(self.d).root_gap)
            guard_gap = float(getattr(self.cfg, "release_guard_root_gap_max", 0.020))
            if root_gap > guard_gap:
                release_requested = False
                self.release_guard_suppressed = True
                self.release_guard_suppressed_count += 1

        release_now = release_requested
        if self.cfg.enforce_contact_before_release and release_now and self.touch_count < 1:
            release_now = False
            self.no_contact_release_attempted = True
        if release_now:
            return self._release_and_settle(obs_video_time_sec=obs_video_time_sec)

        if (
            self.cfg.single_placement_attempt
            and new_touch
            and not bool(getattr(self.cfg, "contact_guided_placement", False))
        ):
            # Distinguish a gentle set-down from a hard ram using MuJoCo contact
            # force/penetration. A soft touch is allowed (the arm lowered the object
            # gently and may still release it); only a hard ram is invalid G0.
            force, _, penetration = self.reward_helper.object_table_contact_force(self.d)
            step_peak_force = max(float(force), float(getattr(self, "last_step_peak_force", 0.0)))
            force_max = float(getattr(self.cfg, "gentle_touchdown_force_max", 8.0))
            hard_max = float(getattr(self.cfg, "hard_force_max", 60.0))
            pen_max = float(getattr(self.cfg, "gentle_touchdown_penetration_max", 0.002))
            if (
                not self.in_gentle_touchdown
                and force <= force_max
                and step_peak_force <= hard_max
                and penetration <= pen_max
            ):
                # Soft set-down: latch the current height and keep going so the
                # policy can release on its own from this near-table pose.
                self.in_gentle_touchdown = True
                self.gentle_touchdown_z = float(self.desired_tcp_world[2])
                self.gentle_touchdown_step = int(self.step_count)
            elif not self.in_gentle_touchdown:
                self.pre_release_contact_attempted = True
                return self._terminate_without_release(
                    timeout=False,
                    grasp_failed=False,
                    pre_release_contact=True,
                    obs_video_time_sec=obs_video_time_sec,
                )

        timeout = self.step_count >= self.cfg.max_episode_steps
        if timeout:
            return self._terminate_without_release(
                timeout=timeout,
                grasp_failed=False,
                pre_release_contact=False,
                obs_video_time_sec=obs_video_time_sec,
            )

        reward, comp = self.reward_helper.step_reward(
            self.d,
            action,
            current_force=self.current_force,
            new_touch=new_touch,
            touch_count=self.touch_count,
            desired_tcp_world_z=float(self.desired_tcp_world[2]),
            hard_collision=self.hard_collision,
            no_contact_release=self.no_contact_release_attempted,
            unlevel_release=self.unlevel_release_attempted,
        )
        obs = self._make_obs()
        info = self._build_step_info(
            comp,
            ik_err=ik_err,
            new_touch=new_touch,
            obs_video_time_sec=obs_video_time_sec,
        )
        self.last_info = info
        return obs, reward, False, info

    def _tracked_sim(
        self,
        steps: int,
        *,
        record_last: bool = False,
        record_every: int | None = None,
        count_touches: bool = True,
        track_post_release_height: bool = False,
    ) -> bool:
        saw_new_touch = False
        self.last_step_peak_force = 0.0
        for i in range(steps):
            mujoco.mj_step(self.m, self.d)
            force, count, _ = self.reward_helper.object_table_contact_force(self.d)
            self.current_force = float(force)
            self.last_step_peak_force = max(self.last_step_peak_force, self.current_force)
            self.current_contact_count = int(count)
            self._track_collision_event(self.current_force)
            self.peak_contact_force = max(self.peak_contact_force, self.current_force)
            state = self.reward_helper.object_state(self.d)
            if track_post_release_height:
                self.max_post_release_root_gap = max(self.max_post_release_root_gap, state.root_gap)

            if self.current_force > 0.0:
                self.force_sum += self.current_force
                self.force_samples += 1

            touching = self.current_force >= self.cfg.contact_force_min
            if count_touches and touching and not self.in_contact and not saw_new_touch:
                self.touch_count += 1
                saw_new_touch = True
                if self.first_touch_xy is None:
                    self.first_touch_xy = self.d.xpos[self.object_id][:2].copy()
                if self.first_contact_force == 0.0:
                    self.first_contact_force = self.current_force
                    self.first_contact_z = float(self.d.xpos[self.object_id][2])
            if touching:
                self.in_contact = True
            elif self.current_force < self.cfg.contact_force_min * 0.25:
                self.in_contact = False

            # Independent paper evaluation: maxima in the fixed 0.5-s window
            # beginning at the first post-release object--table contact.
            if self.released and touching and not self.paper_contact_window_started:
                self.paper_contact_window_started = True
                self.paper_contact_window_steps_remaining = max(
                    1, int(round(0.5 / max(float(self.cfg.sim_dt), 1e-9)))
                )
                self.paper_contact_window_start_xy = self.d.xpos[self.object_id][:2].copy()
            if self.paper_contact_window_started and self.paper_contact_window_steps_remaining > 0:
                start_xy = self.paper_contact_window_start_xy
                window_slip = (
                    float(np.linalg.norm(self.d.xpos[self.object_id][:2] - start_xy))
                    if start_xy is not None
                    else 0.0
                )
                self.paper_contact_window_max_tilt_deg = max(
                    self.paper_contact_window_max_tilt_deg, abs(float(state.tilt_deg))
                )
                self.paper_contact_window_max_slip_m = max(
                    self.paper_contact_window_max_slip_m, window_slip
                )
                self.paper_contact_window_max_linvel = max(
                    self.paper_contact_window_max_linvel, float(state.linvel)
                )
                self.paper_contact_window_max_angvel = max(
                    self.paper_contact_window_max_angvel, float(state.angvel)
                )
                self.paper_contact_window_steps_remaining -= 1

            if self.released and self.release_xy is not None:
                self.slip_distance = float(
                    np.linalg.norm(self.d.xpos[self.object_id][:2] - self.release_xy)
                )
                self.max_slip_distance = max(self.max_slip_distance, self.slip_distance)
            elif self.first_touch_xy is not None:
                self.slip_distance = float(
                    np.linalg.norm(self.d.xpos[self.object_id][:2] - self.first_touch_xy)
                )
                self.max_slip_distance = max(self.max_slip_distance, self.slip_distance)

            if self.current_force >= self.cfg.hard_force_max:
                self.hard_collision = True

            self._maybe_record_full_episode_frame()

            should_record = False
            if record_every is not None and record_every > 0 and i % record_every == 0:
                should_record = True
            if record_last and i == steps - 1:
                should_record = True
            if should_record:
                self._record_video_frame()
        return saw_new_touch

    def _release_and_settle(
        self,
        *,
        obs_video_time_sec: float,
    ) -> tuple[dict, float, bool, dict]:
        self.released = True
        self.release_state = self.reward_helper.object_state(self.d)
        self.release_xy = self.d.xpos[self.object_id][:2].copy()
        self.slip_distance = 0.0
        self.max_slip_distance = 0.0
        self.paper_contact_window_started = False
        self.paper_contact_window_steps_remaining = 0
        self.paper_contact_window_start_xy = None
        self.paper_contact_window_max_tilt_deg = 0.0
        self.paper_contact_window_max_slip_m = 0.0
        self.paper_contact_window_max_linvel = 0.0
        self.paper_contact_window_max_angvel = 0.0
        release_contact_force, release_contact_count, release_contact_penetration = (
            self.reward_helper.object_table_contact_force(self.d)
        )
        self.release_video_frame_idx = int(self.video_frame_counter)
        release_t = self._release_time_sec()
        self.max_post_release_root_gap = self.release_state.root_gap
        self.d.ctrl[6:10] = np.asarray(self.cfg.gripper_open, dtype=np.float64)
        self._tracked_sim(
            self.cfg.settle_steps_after_release,
            record_last=True,
            record_every=self.cfg.settle_record_every,
            count_touches=True,
            track_post_release_height=True,
        )
        metrics = self.reward_helper.build_final_metrics(
            self.d,
            released=True,
            release_state=self.release_state,
            peak_contact_force=self.peak_contact_force,
            force_sum=self.force_sum,
            force_samples=self.force_samples,
            touch_count=self.touch_count,
            release_contact_force=release_contact_force,
            release_contact_count=release_contact_count,
            release_contact_penetration=release_contact_penetration,
            gentle_touchdown_release=bool(self.in_gentle_touchdown),
            release_t=release_t,
            slip_distance=self.max_slip_distance,
            max_post_release_root_gap=self.max_post_release_root_gap,
            hard_collision=self.hard_collision,
            timeout=False,
            grasp_failed=False,
            pre_release_contact=False,
        )
        reward, comp = self.reward_helper.terminal_reward(metrics)
        self.done = True
        obs = self._make_obs()
        info = self._build_terminal_info(comp, metrics, obs_video_time_sec=obs_video_time_sec)
        self.last_info = info
        self._stop_video()
        return obs, reward, True, info

    def _terminate_without_release(
        self,
        *,
        timeout: bool,
        grasp_failed: bool,
        obs_video_time_sec: float,
        pre_release_contact: bool = False,
    ) -> tuple[dict, float, bool, dict]:
        metrics = self.reward_helper.build_final_metrics(
            self.d,
            released=False,
            release_state=self.release_state,
            peak_contact_force=self.peak_contact_force,
            force_sum=self.force_sum,
            force_samples=self.force_samples,
            touch_count=self.touch_count,
            slip_distance=self.max_slip_distance,
            max_post_release_root_gap=max(0.0, self.max_post_release_root_gap),
            hard_collision=self.hard_collision,
            timeout=timeout,
            grasp_failed=grasp_failed,
            pre_release_contact=pre_release_contact,
            release_t=0.0,
        )
        reward, comp = self.reward_helper.terminal_reward(metrics)
        self.done = True
        obs = self._make_obs()
        info = self._build_terminal_info(comp, metrics, obs_video_time_sec=obs_video_time_sec)
        self.last_info = info
        self._stop_video()
        return obs, reward, True, info

    def _build_step_info(
        self,
        comp: dict[str, float],
        *,
        ik_err: float,
        new_touch: bool,
        obs_video_time_sec: float,
    ) -> dict:
        return {
            "reward_components": comp,
            "reward_total": float(sum(comp.values())),
            "released": self.released,
            "step_count": self.step_count,
            "obs_video_time_sec": float(obs_video_time_sec),
            "next_video_time_sec": self._video_time_sec(),
            "object_tilt_deg": float(self.reward_helper.object_state(self.d).tilt_deg),
            "desired_roll_deg": float(np.rad2deg(self.desired_roll)),
            "desired_pitch_deg": float(np.rad2deg(self.desired_pitch)),
            "desired_tilt_deg": float(np.rad2deg(np.hypot(self.desired_roll, self.desired_pitch))),
            "absolute_tool_tilt_action": bool(getattr(self.cfg, "absolute_tool_tilt_action", False)),
            "absolute_tool_tilt_max_deg": float(
                getattr(self.cfg, "absolute_tool_tilt_max_deg", self.cfg.max_abs_tool_tilt_deg)
            ),
            "effective_action": self.last_action.astype(float).tolist(),
            "in_gentle_touchdown": bool(self.in_gentle_touchdown),
            "release_guard_suppressed": bool(self.release_guard_suppressed),
            "release_guard_suppressed_count": int(self.release_guard_suppressed_count),
            "reset_info": dict(self.reset_info),
        }

    def _build_terminal_info(self, comp: dict[str, float], metrics, *, obs_video_time_sec: float) -> dict:
        self._finalize_active_collision_event()
        placement_metrics = metrics_to_dict(metrics)
        placement_metrics["mujoco_stable"] = bool(placement_metrics.get("stable", False))
        placement_metrics["xy_slip"] = float(placement_metrics.get("slip_distance", 0.0))
        drop_height_mm = max(0.0, float(placement_metrics.get("release_root_gap", 0.0) or 0.0) * 1000.0)
        slip_distance_mm = max(0.0, float(placement_metrics.get("slip_distance", 0.0) or 0.0) * 1000.0)
        release_tilt = abs(float(placement_metrics.get("release_tilt_deg", 0.0) or 0.0))
        final_tilt = abs(float(placement_metrics.get("final_tilt_deg", 0.0) or 0.0))
        gentle_limit = float(getattr(self.cfg, "mujoco_gentle_drop_mm", 10.0))
        release_tilt_limit = float(getattr(self.cfg, "mujoco_stable_release_tilt_deg", 5.0))
        final_tilt_limit = float(getattr(self.cfg, "mujoco_stable_final_tilt_deg", 5.0))
        slip_limit = float(getattr(self.cfg, "mujoco_stable_slip_mm", 2.0))
        release_in_contact = bool(
            int(placement_metrics.get("release_contact_count", 0) or 0) > 0
            and not bool(placement_metrics.get("gentle_touchdown_release", False))
            and (
                float(placement_metrics.get("release_contact_force", 0.0) or 0.0)
                > float(getattr(self.cfg, "release_contact_force_max", 0.0))
                or float(placement_metrics.get("release_contact_penetration", 0.0) or 0.0)
                > float(getattr(self.cfg, "release_contact_penetration_max", 0.0))
            )
        )
        mujoco_valid_release = bool(
            placement_metrics.get("released", False)
            and not placement_metrics.get("timeout", False)
            and not placement_metrics.get("grasp_failed", False)
            and not placement_metrics.get("pre_release_contact", False)
            and not release_in_contact
            and not placement_metrics.get("no_table_contact", False)
        )
        placement_metrics["mujoco_drop_height_mm"] = float(drop_height_mm)
        placement_metrics["mujoco_slip_distance_mm"] = float(slip_distance_mm)
        placement_metrics["mujoco_valid_release"] = bool(mujoco_valid_release)
        placement_metrics["mujoco_release_in_contact"] = bool(release_in_contact)
        placement_metrics["mujoco_gentle"] = bool(
            mujoco_valid_release and drop_height_mm <= gentle_limit
        )
        placement_metrics["mujoco_pose_ok"] = bool(
            release_tilt <= release_tilt_limit and final_tilt <= final_tilt_limit
        )
        placement_metrics["mujoco_no_slip"] = bool(slip_distance_mm <= slip_limit)
        placement_metrics["mujoco_motion_ok"] = bool(
            float(placement_metrics.get("final_linvel", 1e9) or 1e9) <= float(self.cfg.stable_linvel_max)
            and float(placement_metrics.get("final_angvel", 1e9) or 1e9) <= float(self.cfg.stable_angvel_max)
        )
        placement_metrics["mujoco_stable"] = bool(
            mujoco_valid_release
            and placement_metrics["mujoco_pose_ok"]
            and placement_metrics["mujoco_no_slip"]
            and placement_metrics["mujoco_motion_ok"]
        )
        placement_metrics["mujoco_success"] = bool(
            placement_metrics["mujoco_gentle"]
            and placement_metrics["mujoco_stable"]
        )
        paper_gentle = bool(mujoco_valid_release and drop_height_mm < 5.0)
        paper_stable = bool(
            mujoco_valid_release
            and self.paper_contact_window_started
            and self.paper_contact_window_max_tilt_deg < 5.0
            and self.paper_contact_window_max_slip_m * 1000.0 < 2.0
            and self.paper_contact_window_max_linvel < 0.06
            and self.paper_contact_window_max_angvel < 0.45
        )
        placement_metrics.update(
            {
                "paper_physics_window_sec": 0.5,
                "paper_physics_window_observed": bool(self.paper_contact_window_started),
                "paper_physics_max_tilt_deg": float(self.paper_contact_window_max_tilt_deg),
                "paper_physics_max_slip_mm": float(self.paper_contact_window_max_slip_m * 1000.0),
                "paper_physics_max_linvel": float(self.paper_contact_window_max_linvel),
                "paper_physics_max_angvel": float(self.paper_contact_window_max_angvel),
                "paper_physics_gentle": paper_gentle,
                "paper_physics_stable": paper_stable,
                "paper_physics_success": bool(paper_gentle and paper_stable),
            }
        )
        if bool(getattr(self.cfg, "mujoco_gentle_stable_reward", False)):
            gate_level = (
                4
                if placement_metrics["mujoco_success"]
                else 2
                if placement_metrics["mujoco_gentle"]
                else 1
                if placement_metrics.get("released", False)
                else 0
            )
            placement_metrics["gate_level"] = int(gate_level)
            placement_metrics["gate_name"] = (
                "mujoco_gentle_stable"
                if gate_level >= 4
                else "mujoco_gentle"
                if gate_level >= 2
                else "mujoco_released"
                if gate_level >= 1
                else "invalid_attempt"
            )
        info = {
            "reward_components": comp,
            "reward_total": float(sum(comp.values())),
            "placement_metrics": placement_metrics,
            "released": self.released,
            "step_count": self.step_count,
            "obs_video_time_sec": float(obs_video_time_sec),
            "next_video_time_sec": self._video_time_sec(),
            "object_tilt_deg": float(self.reward_helper.object_state(self.d).tilt_deg),
            "desired_roll_deg": float(np.rad2deg(self.desired_roll)),
            "desired_pitch_deg": float(np.rad2deg(self.desired_pitch)),
            "desired_tilt_deg": float(np.rad2deg(np.hypot(self.desired_roll, self.desired_pitch))),
            "absolute_tool_tilt_action": bool(getattr(self.cfg, "absolute_tool_tilt_action", False)),
            "absolute_tool_tilt_max_deg": float(
                getattr(self.cfg, "absolute_tool_tilt_max_deg", self.cfg.max_abs_tool_tilt_deg)
            ),
            "effective_action": self.last_action.astype(float).tolist(),
            "in_gentle_touchdown": bool(self.in_gentle_touchdown),
            "release_guard_suppressed": bool(self.release_guard_suppressed),
            "release_guard_suppressed_count": int(self.release_guard_suppressed_count),
            "reset_info": dict(self.reset_info),
            "audio_collision": self.build_audio_collision_info(metrics),
        }
        return info

    def _video_time_sec(self) -> float:
        if self.video_writer is None and self.video_frame_counter <= 0:
            return self._sim_episode_time_sec()
        return float(self.video_frame_counter) / max(float(self.cfg.vid_fps), 1e-6)

    def _sim_episode_time_sec(self) -> float:
        return float(self.step_count) * float(self.cfg.action_repeat) * float(self.cfg.sim_dt)

    def _release_time_sec(self) -> float:
        if self.video_writer is not None or self.video_frame_counter > 0:
            return float(self.release_video_frame_idx) / max(float(self.cfg.vid_fps), 1e-6)
        return self._sim_episode_time_sec()

    def _track_collision_event(self, force: float):
        force = float(force)
        threshold = float(self.cfg.contact_force_min)
        release_t = (
            self._release_time_sec()
            if self.release_video_frame_idx >= 0
            else -1.0
        )
        t = max(self._video_time_sec(), release_t)
        if force >= threshold:
            if self._active_collision_event is None:
                state = self.reward_helper.object_state(self.d)
                self._active_collision_event = {
                    "start_t": t,
                    "end_t": t,
                    "peak_force": force,
                    "impulse": 0.0,
                    "contact_vel": float(state.linvel),
                    "root_gap": float(state.root_gap),
                }
            event = self._active_collision_event
            event["end_t"] = t
            event["impulse"] = float(event.get("impulse", 0.0)) + force * float(self.cfg.sim_dt)
            if force > float(event.get("peak_force", 0.0)):
                state = self.reward_helper.object_state(self.d)
                event["peak_force"] = force
                event["contact_vel"] = float(state.linvel)
                event["root_gap"] = float(state.root_gap)
        elif self._active_collision_event is not None and force < threshold * 0.25:
            self._finalize_active_collision_event(end_t=t)

    def _finalize_active_collision_event(self, end_t: float | None = None):
        if self._active_collision_event is None:
            return
        event = dict(self._active_collision_event)
        if end_t is not None:
            event["end_t"] = max(float(event["end_t"]), float(end_t))
        min_len = max(1.0 / max(float(self.cfg.vid_fps), 1e-6), 0.052)
        if float(event["end_t"]) <= float(event["start_t"]):
            event["end_t"] = float(event["start_t"]) + min_len
        event["event_id"] = len(self.collision_events) + 1
        self.collision_events.append(event)
        self._active_collision_event = None

    def build_audio_collision_info(self, metrics) -> dict:
        self._finalize_active_collision_event()
        release_t = (
            self._release_time_sec()
            if self.release_video_frame_idx >= 0
            else self._video_time_sec()
        )
        events = [
            {
                "event_id": int(e.get("event_id", idx + 1)),
                "start_t": float(e.get("start_t", release_t)),
                "end_t": float(e.get("end_t", float(e.get("start_t", release_t)) + 0.052)),
                "peak_force": float(e.get("peak_force", 0.0)),
                "impulse": float(e.get("impulse", 0.0)),
                "contact_vel": float(e.get("contact_vel", 0.0)),
                "root_gap": float(e.get("root_gap", 0.0)),
            }
            for idx, e in enumerate(self.collision_events)
        ]
        post_release_events = [
            event for event in events if float(event.get("end_t", event.get("start_t", release_t))) >= release_t - 1e-6
        ]
        first_contact_t = float(events[0]["start_t"]) if events else release_t
        contact_t = float(post_release_events[0]["start_t"]) if post_release_events else release_t
        table_top = self.reward_helper.table_top_z(self.d)
        release_gap = (
            float(self.release_state.root_gap)
            if self.release_state is not None
            else float(self.reward_helper.object_state(self.d).root_gap)
        )
        drop_height_mm = max(0.0, release_gap * 1000.0)
        tcp_height_mm = max(0.0, float(self.desired_tcp_world[2] - table_top) * 1000.0)
        return {
            "release_frame_idx": int(self.release_video_frame_idx),
            "total_frames": int(self.video_frame_counter),
            "release_t": release_t,
            "contact_t": contact_t,
            "first_contact_t": first_contact_t,
            "post_release_contact_events": len(post_release_events),
            "clip_duration": float(self.video_frame_counter) / max(float(self.cfg.vid_fps), 1e-6),
            "drop_height_mm": drop_height_mm,
            "drop_height_source": "release_root_gap",
            "tcp_height_mm": tcp_height_mm,
            "release_tilt_deg": float(getattr(metrics, "release_tilt_deg", 0.0)),
            "final_tilt_deg": float(getattr(metrics, "final_tilt_deg", 0.0)),
            "release_linvel": float(getattr(metrics, "release_linvel", 0.0)),
            "release_angvel": float(getattr(metrics, "release_angvel", 0.0)),
            "final_linvel": float(getattr(metrics, "final_linvel", 0.0)),
            "final_angvel": float(getattr(metrics, "final_angvel", 0.0)),
            "early_release": bool(getattr(metrics, "early_release", False)),
            "release_too_fast": bool(getattr(metrics, "release_too_fast", False)),
            "collision_events": events,
        }

    # ------------------------------------------------------------------
    # Scripted exploration / baselines
    # ------------------------------------------------------------------
    def scripted_action(self, target_touches: int = 1) -> np.ndarray:
        if self.grasp_failed:
            return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

        if self.in_gentle_touchdown:
            return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

        if bool(getattr(self.cfg, "suppress_release_above_root_gap", True)):
            root_gap = float(self.reward_helper.object_state(self.d).root_gap)
            guard_gap = float(getattr(self.cfg, "release_guard_root_gap_max", 0.020))
            if root_gap > guard_gap:
                return np.array([-0.3, 0.0, 0.0, -1.0], dtype=np.float32)

        # Once near the table (or after optional reset auto-descent), make a
        # tiny final descent, then open before any closed-gripper table contact.
        if self.step_count >= 3:
            return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        return np.array([-0.25, 0.0, 0.0, -1.0], dtype=np.float32)

    # ------------------------------------------------------------------
    # Video
    # ------------------------------------------------------------------
    def _start_video_if_needed(self):
        if not self.record_video:
            return
        if self.video_writer is not None:
            return
        Path(self.cfg.video_dir).mkdir(parents=True, exist_ok=True)
        if self.video_path is None:
            self.video_path = str(Path(self.cfg.video_dir) / f"episode_{uuid.uuid4().hex[:8]}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.video_writer = cv2.VideoWriter(
            self.video_path,
            fourcc,
            float(self.cfg.vid_fps),
            (self.cfg.vid_w, self.cfg.vid_h),
        )
        self.video_frame_counter = 0
        self.sim_video_counter = 0

    def _maybe_record_full_episode_frame(self):
        if not self.record_full_episode or self.video_writer is None:
            return
        self.sim_video_counter += 1
        if self.sim_video_counter % self.sim_steps_per_video_frame == 0:
            self._record_video_frame()

    def _record_video_frame(self):
        if self.video_writer is None:
            return
        self.video_renderer.update_scene(self.d, camera=self.video_camera)
        img = self.video_renderer.render()
        self.video_writer.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        self.video_frame_counter += 1

    def _stop_video(self):
        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None
