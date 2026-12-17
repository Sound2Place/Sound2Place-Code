"""Real Dobot closed-loop placement environment.

Mirrors the contract of sac_train/env.AdaptivePlaceEnv (reset()/step()/close()
returning the same obs dict and a terminal info carrying `placement_metrics` and
`audio_collision`) but drives the physical robot instead of MuJoCo:

  reset()  : (operator has refilled the stand) auto-grasp from object_pick, lift to
             the start pose ~12 cm above the surface, prime the camera frame stack,
             start the mic + camera clip, and stamp clip-start wall time.
  step(a)  : map action -> incremental cartesian target, stream it via ServoP for
             one RL step, grab a camera frame for next_obs, return a small dense
             shaping reward (terminal gate reward is computed post-episode by the
             trainer from the recorded WAV). On release_gate, open the gripper,
             settle, stop+save the mic clip, and emit the terminal info dicts.

Per-step reward is intentionally shaping-only/zero; the dominant signal is the
terminal gate reward, applied by audio_reward.apply_audio_terminal_reward and
spread over the trajectory prefix, exactly as in sim.

SAFETY: ServoP is fire-and-forget with no arrival check, so every target is hard
-clamped here (Z floor at the surface, tilt bound, XY/rz locked, per-tick slew
limit) BEFORE it is sent. Retreats use blocking mov_l. close()/abort() always
open the gripper and lift away.
"""

from __future__ import annotations

import time

import numpy as np

from real_metrics import build_terminal_metrics, dense_step_reward, estimate_release_tilt_deg

# action indices (sim convention): [delta_z, delta_roll, delta_pitch, release_gate]
A_DZ, A_ROLL, A_PITCH, A_GATE = 0, 1, 2, 3


class RealPlaceEnv:
    def __init__(self, robot, camera, mic, real_cfg, task_cfg, obs_builder):
        self.robot = robot
        self.camera = camera
        self.mic = mic
        self.rcfg = real_cfg
        self.cfg = task_cfg
        self.obs_builder = obs_builder

        self.start_pose = np.asarray(real_cfg.start_pose, dtype=np.float64)
        self.pick_pose = np.asarray(real_cfg.pick_pose, dtype=np.float64)
        self.rx0 = float(self.start_pose[3])
        self.ry0 = float(self.start_pose[4])

        # mutable episode state
        self.target = self.start_pose.copy()   # commanded cartesian target (mm/deg)
        self.step_count = 0
        self.released = False
        self.done = False
        self.clip_start_wall = 0.0
        self.clip_start_perf = 0.0
        self.release_wall = -1.0
        self.audio_path: str | None = None
        self.last_action = np.zeros(self.cfg.action_dim, dtype=np.float32)
        self.release_guard_block_count = 0
        self.raw_release_attempt_count = 0
        self.auto_release_count = 0
        self.cem_low_height_release_count = 0
        self.cem_gate_delay_count = 0
        self.cem_release_failsafe_count = 0
        self.low_height_hold_steps = 0
        self.min_height_above_floor_mm = float("inf")
        self.max_height_above_floor_mm = 0.0
        self.handoff_pose_source = "init"
        self.handoff_pose_z_mm = float(self.target[2])
        self.handoff_pose_z_error_mm = 0.0

    # ---- geometry helpers ----------------------------------------------------
    def _height_above_floor(self, z_mm: float) -> float:
        """Height above the min-safe-placement floor (= object-rests-on-surface datum).
        0 means the object is resting on the surface; positive means a drop gap.
        """
        return float(z_mm) - float(self.rcfg.z_floor_mm)

    def _clamp_target(self, target: np.ndarray, prev: np.ndarray) -> np.ndarray:
        """Hard safety clamp applied to every ServoP target.

        - Z within [z_floor, z_ceiling] (never below the surface / controller MIN_Z)
        - tool tilt rx/ry within +/- max tilt of the nominal orientation
        - X, Y, rz locked to the calibrated column (policy has no XY/yaw DOF)
        - per-tick slew limit on Z and tilt
        """
        t = target.copy()
        # lock XY + wrist yaw to the start column
        t[0] = self.start_pose[0]
        t[1] = self.start_pose[1]
        t[5] = self.start_pose[5]
        # Z clamp
        t[2] = float(np.clip(t[2], self.rcfg.z_floor_mm, self.rcfg.z_ceiling_mm))
        # tilt clamp (relative to nominal)
        max_tilt = float(self.rcfg.max_abs_tool_tilt_deg)
        t[3] = float(np.clip(t[3], self.rx0 - max_tilt, self.rx0 + max_tilt))
        t[4] = float(np.clip(t[4], self.ry0 - max_tilt, self.ry0 + max_tilt))
        # slew limit per tick
        dz_max = float(self.rcfg.max_servo_step_mm)
        da_max = float(self.rcfg.max_servo_step_deg)
        t[2] = float(np.clip(t[2], prev[2] - dz_max, prev[2] + dz_max))
        t[3] = float(np.clip(t[3], prev[3] - da_max, prev[3] + da_max))
        t[4] = float(np.clip(t[4], prev[4] - da_max, prev[4] + da_max))
        return t

    def _grab_frame_bgr(self) -> np.ndarray:
        frame = self.camera.grab_frame()
        if frame is None:
            time.sleep(0.01)
            frame = self.camera.grab_frame()
        return frame

    def _video_time_sec(self) -> float:
        """Seconds since the mic/camera clip started (clip_start_sec datum)."""
        return max(0.0, time.time() - self.clip_start_wall)

    def _lift_z_mm(self) -> float:
        override = getattr(self.rcfg, "eval_lift_z_mm", None)
        if override is not None:
            return min(
                max(float(self.rcfg.z_handoff_mm), float(override)),
                float(self.rcfg.max_wait_z_mm),
            )
        return float(self.rcfg.z_lift_mm)

    def _operator_wait_pose(self) -> np.ndarray:
        grasp_wait_pose = getattr(self.rcfg, "grasp_wait_pose", None)
        if grasp_wait_pose is not None:
            return np.asarray(grasp_wait_pose, dtype=np.float64)
        sp = self.start_pose
        z_lift = self._lift_z_mm()
        return np.array([sp[0], sp[1], z_lift, sp[3], sp[4], sp[5]], dtype=np.float64)

    def _placement_wait_pose(self) -> np.ndarray:
        sp = self.start_pose
        z_lift = self._lift_z_mm()
        return np.array([sp[0], sp[1], z_lift, sp[3], sp[4], sp[5]], dtype=np.float64)

    # ---- reset: grasp + two-stage lift + policy handoff ----------------------
    def reset(self) -> dict:
        """Mirror src/experiment.py timing, with a two-stage lift before handoff:

          (robot already waiting above the grasp point; operator has
           pressed Enter and placed an object on the stand)
          1. descend to object_pick, close gripper
          2. lift back above the grasp point when it differs from placement
          3. move to the placement-column wait pose
          4. descend to 0.12m above floor = policy handoff height
          5. policy takes over from here
        """
        self.step_count = 0
        self.released = False
        self.done = False
        self.release_wall = -1.0
        self.clip_start_wall = 0.0
        self.clip_start_perf = 0.0
        self.audio_path = None
        self.last_action[:] = 0.0
        self.release_guard_block_count = 0
        self.raw_release_attempt_count = 0
        self.auto_release_count = 0
        self.cem_low_height_release_count = 0
        self.cem_gate_delay_count = 0
        self.cem_release_failsafe_count = 0
        self.low_height_hold_steps = 0
        self.min_height_above_floor_mm = float("inf")
        self.max_height_above_floor_mm = 0.0
        self.obs_builder.reset()

        sp = self.start_pose      # placement column XY + nominal tool orientation
        pk = self.pick_pose
        speed = int(getattr(self.rcfg, "approach_speed_pct", 30))
        lift_speed_cfg = getattr(self.rcfg, "post_grasp_lift_speed_pct", None)
        lift_speed = (
            max(1, int(lift_speed_cfg))
            if lift_speed_cfg is not None
            else max(1, int(speed))
        )
        handoff_speed_cfg = getattr(self.rcfg, "handoff_descent_speed_pct", None)
        handoff_speed = (
            max(1, int(handoff_speed_cfg))
            if handoff_speed_cfg is not None
            else max(1, int(speed))
        )
        z_handoff = float(self.rcfg.z_handoff_mm)  # 0.12 m above floor
        operator_wait = self._operator_wait_pose()
        placement_wait = self._placement_wait_pose()
        z_lift = float(placement_wait[2])          # continuous descent starts here

        # 1) move above the grasp point, then descend to grasp and close.
        self.robot.mov_l(
            operator_wait[0],
            operator_wait[1],
            operator_wait[2],
            operator_wait[3],
            operator_wait[4],
            operator_wait[5],
            speed=speed,
        )
        self.robot.wait_arrive()
        self.robot.gripper_open()
        self.robot.mov_l(pk[0], pk[1], pk[2], pk[3], pk[4], pk[5], speed=speed)
        self.robot.wait_arrive()
        self.robot.gripper_close()

        # 2) lift safely above the grasp point, then move to the original
        # placement-column wait pose before descending.
        if np.linalg.norm(operator_wait - placement_wait) > 1e-6:
            self.robot.mov_l(
                operator_wait[0],
                operator_wait[1],
                operator_wait[2],
                operator_wait[3],
                operator_wait[4],
                operator_wait[5],
                speed=lift_speed,
            )
            self.robot.wait_arrive()
        self.robot.mov_l(
            placement_wait[0],
            placement_wait[1],
            placement_wait[2],
            placement_wait[3],
            placement_wait[4],
            placement_wait[5],
            speed=lift_speed,
        )
        self.robot.wait_arrive()

        # Start synchronized mic + camera clip at the highest point, before
        # handoff descent, so saved videos cover high->handoff->release.
        self.camera.start_clip()
        self.mic.start_clip(pre_roll_sec=0.0)
        self.clip_start_wall = time.time()
        self.clip_start_perf = time.perf_counter()

        # 3) descend to the 0.12 m policy-handoff height at the same maximum
        # Z speed as the policy: max_delta_z_mm per RL step_dt_sec. ServoP is
        # fed more frequently for smoothness, but the effective descent speed
        # remains aligned with SAC instead of jumping 3mm every servo tick.
        z_step = max(1e-6, float(getattr(self.rcfg, "max_delta_z_mm", 3.0)))
        step_dt = max(1e-3, float(getattr(self.rcfg, "step_dt_sec", 0.08)))
        z_cur = float(placement_wait[2])
        if z_cur <= z_handoff:
            self.robot.mov_l(sp[0], sp[1], z_handoff, sp[3], sp[4], sp[5], speed=handoff_speed)
            self.robot.wait_arrive()
        else:
            period = max(1e-3, float(self.rcfg.servo_period_sec))
            dz_per_tick = max(1e-6, z_step * period / step_dt)
            handoff_pose = np.array([sp[0], sp[1], z_cur, sp[3], sp[4], sp[5]], dtype=np.float64)
            while z_cur > z_handoff:
                z_next = max(float(z_handoff), z_cur - dz_per_tick)
                handoff_pose[2] = z_next
                self.robot.servo_p(handoff_pose)
                time.sleep(period)
                z_cur = z_next
            end = time.time() + max(0.08, float(self.rcfg.step_dt_sec))
            handoff_pose[2] = z_handoff
            while time.time() < end:
                self.robot.servo_p(handoff_pose)
                time.sleep(period)

        # Seed the ServoP target at handoff. get_pose can occasionally read a
        # stale ServoP response from the socket; if the reported Z is not close
        # to the commanded handoff, force a blocking correction before policy.
        handoff_target = np.array([sp[0], sp[1], z_handoff, sp[3], sp[4], sp[5]], dtype=np.float64)
        pose = {}
        pose_tol = max(6.0, 2.0 * float(getattr(self.rcfg, "max_servo_step_mm", 4.0)))
        for _ in range(3):
            pose = self.robot.get_pose()
            if pose and abs(float(pose["z"]) - z_handoff) <= pose_tol:
                break
            time.sleep(0.03)
        if pose and abs(float(pose["z"]) - z_handoff) <= pose_tol:
            self.target = np.array([pose["x"], pose["y"], pose["z"], pose["rx"], pose["ry"], pose["rz"]],
                                   dtype=np.float64)
            self.handoff_pose_source = "get_pose"
        else:
            if pose:
                err = float(pose["z"]) - z_handoff
                print(f"[WARN] handoff pose z mismatch ({err:+.1f}mm); correcting to handoff")
            else:
                print("[WARN] handoff pose unavailable; correcting to commanded handoff")
            self.robot.mov_l(sp[0], sp[1], z_handoff, sp[3], sp[4], sp[5], speed=handoff_speed)
            self.robot.wait_arrive()
            self.target = handoff_target.copy()
            self.handoff_pose_source = "forced_handoff"
        self.handoff_pose_z_mm = float(self.target[2])
        self.handoff_pose_z_error_mm = float(self.target[2] - z_handoff)

        # 4) policy takes over
        if float(self.rcfg.pre_descent_pause_sec) > 0:
            time.sleep(float(self.rcfg.pre_descent_pause_sec))

        return self.obs_builder.make_obs(self._grab_frame_bgr())

    # ---- stream one RL step to the robot via ServoP --------------------------
    def _servo_to(self, target: np.ndarray) -> None:
        """Re-send the (clamped) target via ServoP at servo_period cadence for the
        duration of one RL step, so the realtime servo stays fed and moves smoothly.
        """
        clamped = self._clamp_target(target, self.target)
        self.target = clamped
        t_end = time.time() + float(self.rcfg.step_dt_sec)
        period = max(1e-3, float(self.rcfg.servo_period_sec))
        while True:
            self.robot.servo_p(clamped)
            if time.time() >= t_end:
                break
            time.sleep(period)

    # ---- one closed-loop policy step -----------------------------------------
    def step(
        self,
        action: np.ndarray,
        scripted_height: bool = False,
        gentle_cem_residual: np.ndarray | None = None,
    ):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        effective_action = action.copy()
        if effective_action[A_DZ] > 0.0:
            effective_action[A_DZ] = -float(effective_action[A_DZ])
        obs_video_t = self._video_time_sec()

        # --- map action -> incremental cartesian target ---
        new_target = self.target.copy()

        # Z / height: either the policy's frozen delta_z, or a scripted descent.
        if scripted_height or self.rcfg.height_source == "scripted":
            # descend toward the floor (object-rests-on-surface), stopping a small
            # margin above it so the gate decides the final release height.
            tgt_z = self.rcfg.z_floor_mm + float(self.rcfg.scripted_target_height_mm)
            dz = -float(self.rcfg.scripted_descent_mm_per_step)
            new_target[2] = max(self.target[2] + dz, tgt_z)
        else:
            new_target[2] = self.target[2] + float(effective_action[A_DZ]) * float(self.rcfg.max_delta_z_mm)

        # tilt: real hardware uses ry-only tilt by default. Keep rx/rz locked
        # unless explicitly disabled.
        droll = float(action[A_ROLL]) * float(self.rcfg.max_delta_angle_deg) * float(self.rcfg.roll_sign)
        lock_tilt = bool(getattr(self.rcfg, "lock_tilt_during_gentle", True)) and getattr(self.rcfg, "phase", "gentle") == "gentle"
        if lock_tilt:
            new_target[3] = self.rx0
            new_target[4] = self.ry0
            effective_action[A_ROLL] = 0.0
            effective_action[A_PITCH] = 0.0
        elif bool(getattr(self.rcfg, "ry_only_tilt", True)):
            new_target[3] = self.rx0
            new_target[4] += droll
            effective_action[A_PITCH] = 0.0
        else:
            dpitch = float(action[A_PITCH]) * float(self.rcfg.max_delta_angle_deg) * float(self.rcfg.pitch_sign)
            axis_idx = {"rx": 3, "ry": 4}
            new_target[axis_idx[self.rcfg.roll_axis]] += droll
            new_target[axis_idx[self.rcfg.pitch_axis]] += dpitch

        raw_release_now = bool(action[A_GATE] > float(self.rcfg.release_threshold))
        if raw_release_now:
            self.raw_release_attempt_count += 1

        # --- drive the robot for this step ---
        # Sim applies the pose delta for the current action before evaluating
        # the release. Do the same here so the final descent/tilt command is
        # not skipped on the release step.
        self._servo_to(new_target)
        self.step_count += 1

        timeout = self.step_count >= int(self.rcfg.max_episode_steps)

        # next observation
        next_visual_obs = self.obs_builder.make_obs(self._grab_frame_bgr())
        next_video_t = self._video_time_sec()

        # dense shaping (tiny; terminal gate reward dominates)
        height_mm = self._height_above_floor(self.target[2])
        self.min_height_above_floor_mm = min(float(self.min_height_above_floor_mm), float(height_mm))
        self.max_height_above_floor_mm = max(float(self.max_height_above_floor_mm), float(height_mm))
        tilt_deg = estimate_release_tilt_deg(self.target[3], self.target[4], self.rx0, self.ry0)
        cem_low_height_release_now = False
        cem_gate_delay_active = False
        cem_release_failsafe_now = False
        cem_gate_value = None
        phase = getattr(self.rcfg, "phase", "gentle")
        cem_gate_assist_height = float(getattr(self.rcfg, "real_gentle_cem_gate_assist_height_mm", 70.0))
        flat_gate_assist_until_step = getattr(self.rcfg, "real_flat_gate_assist_until_step", None)
        cem_release_failsafe_height = float(getattr(self.rcfg, "real_gentle_cem_release_failsafe_height_mm", 8.0))
        cem_gate_assist_active = bool(
            bool(getattr(self.rcfg, "real_gentle_cem_low_height_gate_assist", False))
            and phase == "gentle"
            and str(getattr(self.rcfg, "real_gentle_cem_gate_apply_mode", "")) == "low_height_assist"
            and gentle_cem_residual is not None
        )
        flat_gate_assist_active = bool(
            phase == "flat"
            and bool(getattr(self.rcfg, "real_flat_use_gentle_gate_assist", False))
            and flat_gate_assist_until_step is not None
        )
        if flat_gate_assist_active:
            if gentle_cem_residual is not None:
                try:
                    cem_gate_value = float(np.asarray(gentle_cem_residual, dtype=np.float32).reshape(2)[1])
                except (TypeError, ValueError):
                    cem_gate_value = None
            until_step = max(0, int(flat_gate_assist_until_step))
            grace = max(0, int(getattr(self.rcfg, "real_flat_gate_assist_release_grace_steps", 8)))
            if self.step_count < until_step and raw_release_now:
                raw_release_now = False
                cem_gate_delay_active = True
                self.cem_gate_delay_count += 1
                effective_action[A_GATE] = min(
                    float(effective_action[A_GATE]),
                    float(self.rcfg.release_threshold) - 1e-3,
                )
            if self.step_count >= until_step + grace and not raw_release_now:
                cem_release_failsafe_now = True
                self.cem_release_failsafe_count += 1
                raw_release_now = True
                effective_action[A_GATE] = max(
                    float(effective_action[A_GATE]),
                    float(self.rcfg.release_threshold) + 1e-3,
                )
        gentle_step_failsafe_active = bool(
            phase == "gentle"
            and bool(getattr(self.rcfg, "real_gentle_cem_delay_gate_until_gentle", False))
            and gentle_cem_residual is not None
        )
        if gentle_step_failsafe_active:
            try:
                cem_gate_value = float(np.asarray(gentle_cem_residual, dtype=np.float32).reshape(2)[1])
            except (TypeError, ValueError):
                cem_gate_value = None
            if cem_gate_value is not None and cem_gate_value < 0.0:
                base_gate_est = float(action[A_GATE]) - float(cem_gate_value)
                cem_blocked_release = bool(
                    not raw_release_now
                    and base_gate_est > float(self.rcfg.release_threshold)
                )
                if cem_blocked_release:
                    cem_gate_delay_active = True
                    self.cem_gate_delay_count += 1
                best_release_after_step = getattr(self.rcfg, "real_gentle_cem_best_release_after_step", None)
                release_after_blocks = int(getattr(self.rcfg, "real_gentle_cem_release_after_blocked_steps", 0))
                release_after_step = int(getattr(self.rcfg, "real_gentle_cem_release_after_step", 0))
                if best_release_after_step is not None:
                    release_after_step = max(1, int(best_release_after_step))
                    release_after_blocks = 0
                if (
                    not raw_release_now
                    and (
                        (release_after_blocks > 0 and self.cem_gate_delay_count >= release_after_blocks)
                        or (release_after_step > 0 and self.step_count >= release_after_step)
                    )
                ):
                    cem_release_failsafe_now = True
                    self.cem_release_failsafe_count += 1
                    raw_release_now = True
                    effective_action[A_GATE] = max(
                        float(effective_action[A_GATE]),
                        float(self.rcfg.release_threshold) + 1e-3,
                    )
        if cem_gate_assist_active:
            try:
                cem_gate_value = float(np.asarray(gentle_cem_residual, dtype=np.float32).reshape(2)[1])
            except (TypeError, ValueError):
                cem_gate_value = None
            if (
                cem_gate_value is not None
                and height_mm > cem_gate_assist_height
                and raw_release_now
                and cem_gate_value < 0.0
            ):
                delayed_gate = float(np.clip(action[A_GATE] + cem_gate_value, -1.0, 1.0))
                if delayed_gate <= float(self.rcfg.release_threshold):
                    raw_release_now = False
                    cem_gate_delay_active = True
                    self.cem_gate_delay_count += 1
                    effective_action[A_GATE] = delayed_gate
            if (
                cem_gate_value is not None
                and height_mm <= cem_gate_assist_height
                and cem_gate_value > float(self.rcfg.release_threshold)
            ):
                cem_low_height_release_now = True
                self.cem_low_height_release_count += 1
                raw_release_now = True
                effective_action[A_GATE] = max(float(effective_action[A_GATE]), cem_gate_value)
            if (
                cem_release_failsafe_height > 0.0
                and height_mm <= cem_release_failsafe_height
                and not raw_release_now
            ):
                cem_release_failsafe_now = True
                self.cem_release_failsafe_count += 1
                raw_release_now = True
                effective_action[A_GATE] = max(
                    float(effective_action[A_GATE]),
                    float(self.rcfg.release_threshold) + 1e-3,
                )
        guard_height = float(getattr(self.rcfg, "release_guard_height_above_floor_mm", 0.0))
        guard_steps = int(getattr(self.rcfg, "release_guard_min_steps", 0))
        auto_height = float(getattr(self.rcfg, "auto_release_height_above_floor_mm", 0.0))
        auto_hold = max(1, int(getattr(self.rcfg, "auto_release_low_hold_steps", 1)))
        if auto_height > 0.0 and height_mm <= auto_height:
            self.low_height_hold_steps += 1
        else:
            self.low_height_hold_steps = 0
        auto_release_now = bool(auto_height > 0.0 and self.low_height_hold_steps >= auto_hold)
        if auto_release_now:
            self.auto_release_count += 1
            effective_action[A_GATE] = max(
                float(effective_action[A_GATE]),
                float(self.rcfg.release_threshold) + 1e-3,
            )
        release_guard_active = bool(
            raw_release_now
            and guard_height > 0.0
            and (height_mm > guard_height or self.step_count < guard_steps)
            and not auto_release_now
        )
        if release_guard_active:
            self.release_guard_block_count += 1
            effective_action[A_GATE] = min(
                float(effective_action[A_GATE]),
                float(self.rcfg.release_threshold) - 1e-3,
            )
        self.last_action = effective_action.copy()
        release_now = bool(auto_release_now or (raw_release_now and not release_guard_active))
        reward = dense_step_reward(
            height_above_table_mm=height_mm,
            target_release_height_mm=float(self.rcfg.scripted_target_height_mm),
            tilt_deg=tilt_deg,
            action=effective_action,
            cfg=self.rcfg,
            released=self.released,
        )

        info = {
            "obs_video_time_sec": float(obs_video_t),
            "next_video_time_sec": float(next_video_t),
            "raw_action": action,
            "effective_action": effective_action,
            "dz_upward_clamped": bool(action[A_DZ] > 0.0),
            "step_count": self.step_count,
            "height_above_table_mm": height_mm,
            "tilt_deg": tilt_deg,
            "release_guard_active": release_guard_active,
            "release_guard_block_count": int(self.release_guard_block_count),
            "raw_release_attempt_count": int(self.raw_release_attempt_count),
            "auto_release_now": bool(auto_release_now),
            "auto_release_count": int(self.auto_release_count),
            "cem_low_height_release_now": bool(cem_low_height_release_now),
            "cem_low_height_release_count": int(self.cem_low_height_release_count),
            "cem_gate_delay_active": bool(cem_gate_delay_active),
            "cem_gate_delay_count": int(self.cem_gate_delay_count),
            "cem_release_failsafe_now": bool(cem_release_failsafe_now),
            "cem_release_failsafe_count": int(self.cem_release_failsafe_count),
            "gentle_best_release_after_step": getattr(
                self.rcfg, "real_gentle_cem_best_release_after_step", None
            ),
            "cem_gate_value": cem_gate_value,
            "cem_gate_assist_height_mm": cem_gate_assist_height,
            "flat_gate_assist_until_step": flat_gate_assist_until_step,
            "cem_release_failsafe_height_mm": cem_release_failsafe_height,
            "low_height_hold_steps": int(self.low_height_hold_steps),
            "handoff_pose_source": str(self.handoff_pose_source),
            "handoff_pose_z_mm": float(self.handoff_pose_z_mm),
            "handoff_pose_z_error_mm": float(self.handoff_pose_z_error_mm),
            "lock_tilt": bool(lock_tilt),
            "min_height_above_floor_mm": float(self.min_height_above_floor_mm),
            "max_height_above_floor_mm": float(self.max_height_above_floor_mm),
            "release_guard_height_above_floor_mm": guard_height,
            "auto_release_height_above_floor_mm": auto_height,
        }

        if release_now or timeout:
            return self._release_and_settle(next_visual_obs, action, timeout=timeout and not release_now, info=info)

        self.done = False
        return next_visual_obs, float(reward), False, info

    # ---- release, settle, stop recording, build terminal info ----------------
    def _release_and_settle(self, next_obs, action, *, timeout: bool, info: dict):
        released = not timeout
        if released:
            self.release_wall = time.time()
            self.robot.gripper_release_now()
        self.released = released
        self.done = True

        # keep recording through the settle window so the landing transient is
        # captured in the WAV (sim parity: settle_steps_after_release).
        settle = float(self.rcfg.settle_time_sec)
        end = time.time() + settle
        while time.time() < end:
            self.obs_builder  # no-op; keep camera clip running
            time.sleep(0.05)

        # stop + save clips
        frames, times = self.camera.stop_clip()
        release_t_sec = max(0.0, self.release_wall - self.clip_start_wall) if released else self._video_time_sec()

        release_tilt = estimate_release_tilt_deg(self.target[3], self.target[4], self.rx0, self.ry0)
        release_rx_deg = float(self.target[3])
        release_ry_deg = float(self.target[4])
        release_rx_delta_deg = release_rx_deg - float(self.rx0)
        release_ry_delta_deg = release_ry_deg - float(self.ry0)
        metrics, collision = build_terminal_metrics(
            released=released,
            timeout=timeout,
            release_t_sec=release_t_sec,
            release_tilt_deg=release_tilt,
            release_z_mm=float(self.target[2]),
            table_top_z_mm=float(self.rcfg.z_floor_mm),  # min-safe-place = drop datum
        )
        info = dict(info)
        info["placement_metrics"] = metrics
        info["audio_collision"] = collision
        info["release_t_sec"] = release_t_sec
        info["released"] = released
        info["timeout"] = timeout
        info["release_rx_deg"] = release_rx_deg
        info["release_ry_deg"] = release_ry_deg
        info["release_rx_delta_deg"] = release_rx_delta_deg
        info["release_ry_delta_deg"] = release_ry_delta_deg
        info["release_tool_tilt_deg"] = release_tilt
        info["release_guard_block_count"] = int(self.release_guard_block_count)
        info["raw_release_attempt_count"] = int(self.raw_release_attempt_count)
        info["auto_release_count"] = int(self.auto_release_count)
        info["cem_low_height_release_count"] = int(self.cem_low_height_release_count)
        info["cem_gate_delay_count"] = int(self.cem_gate_delay_count)
        info["cem_release_failsafe_count"] = int(self.cem_release_failsafe_count)
        info["low_height_hold_steps"] = int(self.low_height_hold_steps)
        info["min_height_above_floor_mm"] = float(self.min_height_above_floor_mm)
        info["max_height_above_floor_mm"] = float(self.max_height_above_floor_mm)
        info["_camera_frames"] = frames
        info["_camera_times"] = times
        # terminal step reward is a placeholder; the trainer overwrites it via
        # compose_gate_reward once the WAV is analysed.
        return next_obs, 0.0, True, info

    # ---- retreat / cleanup ---------------------------------------------------
    def retreat_to_wait(self) -> None:
        """Return to the operator wait pose above the grasp point."""
        placement_wp = self._placement_wait_pose()
        operator_wp = self._operator_wait_pose()
        speed = int(getattr(self.rcfg, "approach_speed_pct", 30))
        transit_z = max(float(placement_wp[2]), float(operator_wp[2]))
        try:
            # first lift straight up from wherever the arm released, then settle
            # above the next grasp point (avoids dragging across the surface)
            cur = self.robot.get_pose()
            if cur:
                self.robot.mov_l(cur["x"], cur["y"], transit_z, cur["rx"], cur["ry"], cur["rz"], speed=speed)
                self.robot.wait_arrive()
            self.robot.mov_l(
                operator_wp[0],
                operator_wp[1],
                transit_z,
                operator_wp[3],
                operator_wp[4],
                operator_wp[5],
                speed=speed,
            )
            self.robot.wait_arrive()
            if abs(transit_z - float(operator_wp[2])) > 1e-6:
                self.robot.mov_l(
                    operator_wp[0],
                    operator_wp[1],
                    operator_wp[2],
                    operator_wp[3],
                    operator_wp[4],
                    operator_wp[5],
                    speed=speed,
                )
                self.robot.wait_arrive()
        except Exception:
            pass

    # backwards-compat alias
    def retreat_to_start(self) -> None:
        self.retreat_to_wait()

    def go_to_wait(self) -> None:
        """Move to the wait pose at session start (before the first grasp)."""
        wp = self._operator_wait_pose()
        speed = int(getattr(self.rcfg, "approach_speed_pct", 30))
        self.robot.mov_l(wp[0], wp[1], wp[2], wp[3], wp[4], wp[5], speed=speed)
        self.robot.wait_arrive()

    def abort(self) -> None:
        """Emergency-safe stop: halt motion, open gripper, lift away."""
        try:
            self.robot.stop()
        except Exception:
            pass
        try:
            self.robot.gripper_open()
        except Exception:
            pass
        self.retreat_to_wait()

    def save_clips(self, info: dict, audio_path: str, video_path: str | None) -> None:
        """Persist the recorded WAV (and optionally MP4) for this episode and
        record the audio path on the env so the trainer can analyse it.
        """
        audio = self.mic.stop_and_save(audio_path)  # 16-bit PCM WAV, 44.1kHz mono
        self.audio_path = audio_path
        if video_path is not None and self.rcfg.save_video:
            frames = info.get("_camera_frames") or []
            times = info.get("_camera_times")
            if frames:
                try:
                    release_t = info.get("release_t_sec")
                    post = float(getattr(self.rcfg, "video_post_release_sec", 2.0))
                    if (
                        release_t is not None
                        and post > 0.0
                        and times is not None
                        and len(times) == len(frames)
                        and self.clip_start_perf > 0.0
                    ):
                        cutoff = float(self.clip_start_perf) + float(release_t) + post
                        keep = [idx for idx, t in enumerate(times) if float(t) <= cutoff]
                        if keep:
                            last = keep[-1] + 1
                            frames = frames[:last]
                            times = times[:last]
                    self.camera.save_clip(frames, video_path, times=times)
                except Exception:
                    pass
        return audio

