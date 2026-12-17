"""Real-robot fine-tuning configuration.

Bridges the simulation policy's action/observation conventions to the physical
Dobot workspace and configures paper-facing bounded residual adaptation.

Coordinate conventions (loaded from user-calibrated real_robot/positions.json, base frame, mm + degrees):
    place_max   -> highest safe wait/lift pose
    place_above -> lowest safe placement == Z floor
    object_pick -> grasp pose on the stand
    x,y,rz are fixed for the whole task; only Z and tool tilt (rx,ry) vary.

Action mapping (sim action in [-1,1], tanh-squashed; matches env.step):
    a[0] delta_z   -> z_mm   += a0 * max_delta_z_mm            (frozen-height dim)
    a[1] delta_roll-> ry_deg += roll_sign  * a1 * max_delta_angle_deg
    a[2] delta_pitch->rx_deg += pitch_sign * a2 * max_delta_angle_deg
    a[3] release_gate-> release when a3 > release_threshold
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

import real_paths  # noqa: F401  (side effect: puts sac_train + src on sys.path)
from config import SAC_CFG, TASK_CFG, PlaceTaskConfig, SACConfig

HeightSource = Literal["frozen_actor", "scripted"]
Phase = Literal["gentle", "flat"]


@dataclass
class RealRobotConfig:
    # --- connection / drivers -------------------------------------------------
    robot_ip: str = "YOUR_ROBOT_IP"
    audio_device: int | None = None
    audio_samplerate: int = 44100
    audio_channels: int = 1
    camera_device: int = 0
    use_gripper: bool = True
    reconnect_retry_interval_sec: float = 5.0

    # --- calibrated workspace (mm / degrees, base frame) ----------------------
    # Placeholder defaults; copy positions.example.json -> positions.json and
    # calibrate for your own robot cell before enabling motion.
    start_pose: tuple = (0.0, -400.0, 600.0, 180.0, 0.0, 0.0)
    pick_pose: tuple = (0.0, -400.0, 500.0, 180.0, 0.0, 0.0)
    table_top_z_mm: float = 450.0  # placement lowest point (reference / dense shaping)

    # --- action -> pose mapping ----------------------------------------------
    # Per-step deltas. Defaults mirror the sim (max_delta_z=0.003 m = 3 mm,
    # max_delta_angle_deg=1.5). Signs map the policy's tool roll/pitch onto the
    # robot's rx/ry; VERIFY on hardware (see README) and flip if a positive
    # tilt command tilts the wrong way. The paper-facing default enables both
    # local roll and pitch; ry_only_tilt remains an optional hardware setting.
    max_delta_z_mm: float = 3.0
    max_delta_angle_deg: float = 1.5
    roll_axis: Literal["rx", "ry"] = "ry"
    pitch_axis: Literal["rx", "ry"] = "rx"
    roll_sign: float = 1.0
    pitch_sign: float = 1.0
    ry_only_tilt: bool = False
    release_threshold: float = 0.40  # a[3] > this -> open gripper

    # --- MINIMUM SAFE PLACEMENT HEIGHT (you provide this on the day) ----------
    # The absolute TCP Z (mm) at which the held object just rests on the surface.
    # Because the object has height, the TCP never needs to go below this — at this
    # Z the object bottom is already on the surface. This single value is BOTH:
    #   (1) the ServoP floor: the gripper is hard-clamped to never go below it
    #   (2) the drop-height datum: drop_height = release_z - min_safe_place_z
    # Leave None to fall back to table_top_z_mm + 10mm; set it before running.
    min_safe_place_z_mm: float | None = None
    start_height_above_floor_mm: float = 120.0  # policy inherits control at floor + this
    # After grasping, lift to this height above the floor BEFORE descending to
    # the policy-handoff height. Mirrors data-collection: wait high, grasp,
    # lift up, descend to handoff (0.12m), then policy takes over.
    # NOTE: capped by max_wait_z_mm (your arm's safe reach = 600mm).
    lift_height_above_floor_mm: float = 160.0   # post-grasp lift (floor+160)
    max_wait_z_mm: float = 600.0                # ABSOLUTE ceiling for wait/lift Z (arm reach)
    max_abs_tool_tilt_deg: float = 15.0       # stricter than sim's 30 for safety
    max_servo_step_mm: float = 4.0            # slew limit per ServoP tick (mm)
    max_servo_step_deg: float = 2.0           # slew limit per ServoP tick (deg)
    absolute_min_z_mm: float = 33.0           # never below controller MIN_Z (30)

    @property
    def z_floor_mm(self) -> float:
        """Absolute Z floor = the minimum safe placement height you provide.
        The gripper is hard-clamped to never descend below this. Falls back to
        table_top + 10mm if min_safe_place_z_mm is not set.
        """
        floor = (float(self.min_safe_place_z_mm)
                 if self.min_safe_place_z_mm is not None
                 else float(self.table_top_z_mm + 10.0))
        return max(floor, float(self.absolute_min_z_mm))

    @property
    def z_ceiling_mm(self) -> float:
        """Absolute Z ceiling: where the policy starts.

        Nominally this is floor + start_height_above_floor_mm, but it must stay
        within the calibrated wait/lift ceiling.
        """
        desired = float(self.z_floor_mm + self.start_height_above_floor_mm)
        return min(desired, float(self.max_wait_z_mm))

    @property
    def z_lift_mm(self) -> float:
        """Post-grasp lift / wait height, hard-capped at max_wait_z_mm."""
        desired = float(self.z_floor_mm + self.lift_height_above_floor_mm)
        capped = min(desired, float(self.max_wait_z_mm))
        # Keep lift at least at handoff when there is no room above it.
        return min(max(capped, float(self.z_handoff_mm)), float(self.max_wait_z_mm))

    @property
    def z_handoff_mm(self) -> float:
        """Where the policy takes over: same as z_ceiling."""
        return self.z_ceiling_mm

    # --- closed-loop timing ---------------------------------------------------
    step_dt_sec: float = 0.08          # one RL step wall-time (sim: 40*0.002)
    servo_period_sec: float = 0.02     # ServoP re-send cadence within a step
    settle_time_sec: float = 3.5       # mic/video window after release (sim parity)
    video_post_release_sec: float = 2.0 # save video until release + this many seconds
    pre_descent_pause_sec: float = 0.3 # hold at start before first RL step
    max_episode_steps: int = 220       # sim parity; hardware safety ceiling
    approach_speed_pct: int = 30       # MovL speed ratio for pick/lift/retreat [1,70]
    post_grasp_lift_speed_pct: int | None = None  # None -> approach_speed_pct
    handoff_descent_speed_pct: int | None = None  # None -> approach_speed_pct

    # --- height control -------------------------------------------------------
    # "frozen_actor": delta_z from the frozen height policy (mirrors sim, but the
    #   height network never adapts to the real camera -> visual-gap risk).
    # "scripted": descend at a fixed rate to scripted_target_height_mm; the gate
    #   still decides release. Robust fallback decoupled from vision.
    height_source: HeightSource = "frozen_actor"
    scripted_descent_mm_per_step: float = 1.2
    scripted_target_height_mm: float = 12.0  # above table_top before gate decides
    # Optional hardware debug guard. Keep disabled by default so real fine-tune
    # remains policy-driven; enable only when diagnosing unsafe early release.
    release_guard_height_above_floor_mm: float = 0.0
    release_guard_min_steps: int = 0
    # Optional scripted fallback, disabled by default. RL should learn release;
    # this is only for controlled hardware tests.
    auto_release_height_above_floor_mm: float = 0.0
    auto_release_low_hold_steps: int = 1
    flat_auto_release_height_above_floor_mm: float = 12.0
    flat_auto_release_low_hold_steps: int = 1
    lock_tilt_during_gentle: bool = True

    # --- curriculum -----------------------------------------------------------
    # Mirror the sim flow: train "gentle" first, then "flat". The checkpoint is
    # already flat-refine; set phase="gentle" to re-open gentle CEM on real data.
    phase: Phase = "gentle"
    gentle_episodes: int = 20          # switching cannot occur before 20 valid rollouts
    auto_advance_to_flat: bool = True
    reset_gentle_cem_on_start: bool = False

    # Quality gates for gentle→flat auto-advance (mirror sim's gentle_cem_deactivate):
    # Auto-advance when gentle_rate >= gentle_advance_gate_rate over the last window.
    #   - gentle_rate >= gentle_advance_gate_rate  (gate says "gentle" often enough)
    #   - quiet_impact_rate is diagnostic only
    #   - diagnostics only: quiet impact rate is printed but does not gate the switch
    #   - no fixed minimum episode count by default
    gentle_advance_window: int = 20           # latest valid rollout window
    gentle_advance_gate_rate: float = 0.90    # 18 of 20 pass gentle
    # Also allow phase advance when CEM's top audio candidates have converged.
    # This is audio-only and prevents deliberate exploration samples from
    # blocking the handoff to flat refinement.
    gentle_advance_elite_window: int = 20
    gentle_advance_elite_rate: float = 0.90
    gentle_advance_ignore_no_contact: bool = True
    gentle_advance_quiet_rate: float = 0.45   # fraction with impact_db <= real_gentle_pass_dbfs
    gentle_advance_quiet_db: float = -45.0    # threshold for "quiet enough" impact on the real mic
    gentle_advance_min_episodes: int = 0      # no fixed episode minimum

    # After at least 20 executed candidate rollouts,
    # stop on 19 successes or 19 failures in the latest-20 window.
    adaptation_stop_window: int = 20
    adaptation_stop_count: int = 19
    adaptation_min_episodes: int = 20

    # --- real microphone loudness calibration --------------------------------
    # Real USB mic loudness is much lower than ReCAudio. Keep the sim/checkpoint
    # config intact, but override the real task/SAC configs so a real gentle
    # object placement must satisfy impact_db <= this measured dBFS line.
    real_gentle_pass_dbfs: float = -45.0
    real_loudness_band_db: float = 4.0
    # Replace these three values with the output of calibrate_gentle_audio.py
    # for each object-surface condition before adaptation/evaluation.
    real_min_valid_impact_dbfs: float = -60.0
    real_tail_quiet_dbfs: float = -55.0
    real_tail_loud_dbfs: float = -45.0

    # --- audio reward windowing ----------------------------------------------
    # Window (relative to the release instant) analysed for the impact transient.
    audio_window_start_sec: float = 0.0
    audio_window_len_sec: float = 3.0

    # --- fixed shared audio event detector (real mic) ------------------------
    # The paper-facing path keeps these values identical in both curriculum
    # stages and does not deduplicate detected secondary contacts.
    gentle_event_rel_db: float = 7.0
    gentle_event_min_separation_sec: float = 0.12
    # The ABSOLUTE detection floor (audio_event_floor_db) is what actually blocks
    # soft landings: a quiet tap whose RMS never reaches it is read as 0 events
    # (gate 1, gentle unreachable). Drop it well below any real mic's ambient so
    # the RELATIVE term (noise_floor + rel_db) governs -> detection adapts to your
    # ambient and small-but-above-ambient taps still register. Set from the
    # ambient level you measure with calibrate_gentle_audio.py.
    gentle_event_floor_db: float = -44.0
    flat_event_rel_db: float = 7.0
    # Peak-level separation: lower = more sensitive to secondary contacts.
    # 0.12s (sim default) catches wobbles at 0.15s+. Only tight click+land (<0.05s) merge.
    flat_event_min_separation_sec: float = 0.12  # same as gentle, catches wobbles
    flat_event_floor_db: float = -44.0
    # Optional; the paper validity gate requires N_event > 0.
    quiet_zero_event_success: bool = False
    # Legacy diagnostic knobs; apply_phase_detection leaves dedup disabled.
    # CRITICAL: DO NOT merge real secondary contacts (object rocks/rolls/wobbles).
    # If a second impact happens 0.2s+ after the first, that's a real instability
    # event — the object touched, tipped, touched again. gate_reward's dedup will
    # only merge when BOTH of these hold:
    #   - time gap <= max_gap_sec (tight: only merge click→land within ~80ms)
    #   - OR: in settle_window AND secondary is weaker by >= secondary_drop_db
    # We keep settle_window short (0.15s) so a 0.2s-later wobble is NOT merged.
    flat_dedup_max_raw_events: int = 3         # max peaks to even attempt dedup on
    flat_dedup_max_gap_sec: float = 0.08       # merge only if peaks <=80ms apart (click+land)
    flat_dedup_settle_window_sec: float = 0.15 # secondary-contact window (was 0.40 — too wide!)
    flat_dedup_secondary_drop_db: float = 8.0  # weaker tail threshold (was 5.0 — too loose!)

    # --- optional dense per-step shaping (kept tiny vs terminal gate reward) --
    dense_shaping_scale: float = 0.0   # 0 disables; try ~0.02 if descent stalls

    # --- residual SAC hyperparameters (same as simulation) --------------------
    lr_actor: float = 1e-4
    lr_critic: float = 3e-4
    lr_alpha: float = 1e-4
    # Paper SAC settings are identical to simulation.
    updates_per_episode: int = 8
    batch_size: int = 256
    replay_capacity: int = 30000
    warmup_random_episodes: int = 0     # base policy already competent; no random warmup
    min_buffer_before_update: int = 256
    audio_dropout_fraction: float = 0.0  # real obs audio is already filled post-hoc
    num_envs: int = 1                    # single physical robot

    # --- real gentle CEM ------------------------------------------------------
    # CEM is audio-driven: lower impact_db becomes the current best immediately.
    # Until that best is actually classified as gentle, keep exploration wide so
    # loud high releases do not collapse the search around the first improvement.
    real_gentle_cem_update_every: int = 4
    real_gentle_cem_init_std: float = 0.30
    real_gentle_cem_initial_mean_dz: float = -0.30
    real_gentle_cem_initial_mean_gate: float = -0.30
    # Before a quiet sample exists, force several broad action-space probes
    # toward lower dz / delayed gate. This is not a height target; it just keeps
    # CEM from spending early real episodes around high loud releases.
    real_gentle_cem_bootstrap_episodes: int = 8
    real_gentle_cem_bootstrap_dz_min: float = -0.75
    real_gentle_cem_bootstrap_dz_max: float = -0.30
    real_gentle_cem_bootstrap_gate_min: float = -0.75
    real_gentle_cem_bootstrap_gate_max: float = -0.45
    real_gentle_cem_pre_gentle_global_dz_min: float = -0.75
    real_gentle_cem_pre_gentle_global_dz_max: float = -0.18
    real_gentle_cem_loud_best_max_dz_relax: float = 0.12
    real_gentle_cem_rebase_sim_prior: bool = True
    real_gentle_cem_rebase_if_best_below_dbfs: float = -70.0
    real_gentle_cem_global_sample_prob: float = 0.20
    real_gentle_cem_archive_sample_prob: float = 0.35
    real_gentle_cem_best_local_sample_prob: float = 1.00
    real_gentle_cem_archive_local_std: float = 0.05
    real_gentle_cem_best_local_std: float = 0.015
    real_gentle_cem_best_jump_improve_score: float = 0.0
    real_gentle_cem_jump_lock_episodes: int = 8
    real_gentle_cem_lock_std: float = 0.015
    real_gentle_cem_loud_best_local_sample_prob: float = 0.05
    real_gentle_cem_loud_global_sample_prob: float = 0.70
    real_gentle_cem_loud_best_local_std: float = 0.16
    real_gentle_cem_loud_jump_std: float = 0.22
    real_gentle_cem_loud_best_anchor_pull: float = 0.10
    real_gentle_cem_delay_gate_until_gentle: bool = True
    real_gentle_cem_pre_gentle_gate_delay_min: float = 0.50
    real_gentle_cem_pre_gentle_gate_delay_max: float = 0.78
    real_gentle_cem_release_after_blocked_steps: int = 24
    real_gentle_cem_release_after_step: int = 36
    # After a real audio-best gentle sample is found, reproduce its learned
    # release timing instead of waiting for the generic step-36 no-release
    # failsafe. This uses only the discovered episode step, not height.
    real_gentle_cem_use_best_release_step: bool = True
    real_gentle_cem_best_release_step_margin: int = 0
    real_gentle_cem_best_release_after_step: int | None = None
    # Keep gentle CEM audio-only: dz/gate residuals are action biases, not
    # hand-coded release heights. Hardware height clamps below are safety only.
    real_gentle_cem_gate_apply_mode: str = "additive"
    real_gentle_cem_low_height_gate_assist: bool = False
    real_gentle_cem_gate_assist_height_mm: float = 70.0
    real_gentle_cem_release_failsafe_height_mm: float = 8.0
    real_gentle_cem_use_action_bias_for_gentle_best: bool = True
    real_actor_distill_weight: float = 0.0
    # Gentle CEM is an outer-loop optimizer around the current actor. Once it
    # finds a real audio-best gentle sample, keep that actor fixed until flat
    # handoff so the best residual is reproducible instead of chasing a moving
    # SAC policy after every scarce real episode.
    real_gentle_freeze_sac_after_best: bool = False
    # During the audio-only gentle CEM search, keep the actor deterministic and
    # fixed. Exploration comes from CEM residuals, not from SAC sampling noise
    # or gradient updates on a handful of loud failures.
    real_gentle_deterministic_during_cem: bool = True
    real_gentle_freeze_sac_until_best: bool = False
    # After gentle CEM finds a real quiet placement, use deterministic actor
    # inference and let CEM provide the remaining local exploration. Without
    # this, stochastic SAC samples can dominate the tiny best-local CEM std.
    real_gentle_deterministic_after_best: bool = True
    # A stochastic actor also makes flat CEM compare different underlying
    # placement trajectories. Keep flat's outer-loop search deterministic.
    real_flat_deterministic_cem: bool = True
    real_flat_freeze_sac_during_cem: bool = False
    real_flat_refine_train_release_gate: bool = True
    # Paper Stage 2 enables full 4D control (both roll and pitch); keep legacy
    # one-sided ry-only tilt disabled by default.
    real_flat_ry_negative_only: bool = False
    # Paper bounded residual limits b^(s) for [delta_z, roll, pitch, release_gate].
    stage1_residual_bound: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 1.0)
    stage2_residual_bound: tuple[float, float, float, float] = (0.5, 1.0, 1.0, 0.5)
    real_flat_neutral_tilt_baseline: bool = True
    real_flat_use_gentle_gate_assist: bool = False
    real_flat_gate_assist_step_margin: int = 0
    real_flat_gate_assist_release_grace_steps: int = 0
    real_flat_apply_gentle_gate_bias: bool = False
    real_flat_gate_assist_until_step: int | None = None
    # Paper mode searches all four actions. The two-dimensional height/ry
    # mapping below is retained only for alternative real-robot settings.
    real_flat_cem_enable: bool = True
    real_flat_cem_tune_height: bool = False
    # Height trim is converted from a physical local range in
    # configure_flat_gate_assist: trim_action ~= trim_mm /
    # (max_delta_z_mm * gentle_release_step). Positive trim raises the flat
    # release path relative to gentle; negative trim pushes lower.
    real_flat_cem_height_trim_step_budget: float = 3.0
    real_flat_cem_height_trim_up_mm: float = 0.5
    real_flat_cem_height_trim_down_mm: float = 10.0
    real_flat_cem_height_trim_min_action: float = -0.03
    real_flat_cem_height_trim_max_action: float = 0.06
    real_flat_cem_initial_lift: bool = True
    real_flat_cem_unlock_lift_after_gentle: bool = False
    real_flat_cem_height_trim_initial_bias: bool = True
    real_flat_cem_seed_baseline_first: bool = True
    # Before a one-event flat sample exists, keep searching visibly in ry
    # instead of locking CEM around the zero-tilt gentle baseline.
    real_flat_cem_pre_flat_probe_episodes: int = 0
    real_flat_cem_pre_flat_probe_height_max_action: float = -0.03
    real_flat_cem_pre_flat_probe_tilt_min_action: float = -0.28
    real_flat_cem_pre_flat_probe_tilt_max_action: float = -0.10
    real_flat_cem_pre_flat_probe_anneal_tilt: bool = True
    real_flat_cem_pre_flat_probe_tilt_jitter_start_action: float = 0.030
    real_flat_cem_pre_flat_probe_tilt_jitter_end_action: float = 0.015
    real_flat_cem_tilt_trim_min_action: float = -0.35
    real_flat_cem_tilt_trim_max_action: float = 0.0
    # Paper setting: initial CEM variance 0.09 (std = 0.30).
    real_flat_cem_init_std: float = 0.30
    real_flat_cem_min_std: float = 0.010
    real_flat_cem_max_std: float = 0.35
    # Carry the gentle descent bias into flat. Flat CEM only applies a local
    # trim around this baseline, so shrinking the bias makes flat release high.
    real_flat_height_bias_scale: float = 1.0
    real_flat_height_bias_lift_action: float = 0.0
    real_flat_height_bias_min_action: float = -1.0
    real_flat_height_bias_max_action: float = 0.0
    # Flat CEM mirrors gentle CEM's "jump immediately to better audio" behavior:
    # among gentle placements, fewer effective audio events is primary; for the
    # same event count, any lower flat score becomes the new best immediately.
    real_flat_cem_best_jump_improve_score: float = 0.0
    real_flat_cem_event_weight: float = 4.0
    real_flat_cem_best_local_sample_prob: float = 0.65
    real_flat_cem_best_local_std: float = 0.045
    real_flat_cem_best_jump_std: float = 0.045
    real_flat_cem_locked_max_std: float = 0.055
    real_flat_cem_best_anchor_pull: float = 0.55
    real_flat_cem_global_sample_prob: float = 0.05
    real_flat_cem_archive_sample_prob: float = 0.45
    # A staged 1-event flat+gentle candidate is not fully locked until it is
    # confirmed, but sampling should immediately move near it.
    real_flat_cem_candidate_local_sample_prob: float = 0.85
    real_flat_cem_candidate_local_std: float = 0.030
    real_flat_cem_force_lock_success: bool = True
    # After a real flat+gentle success, stop CEM exploration and replay that
    # residual exactly so one bad random sample cannot break the success window.
    real_flat_cem_replay_locked_success: bool = True
    real_flat_cem_confirm_n: int = 2
    real_flat_cem_confirm_event_improvements: bool = True

    # --- I/O ------------------------------------------------------------------
    checkpoint_path: str = field(default_factory=lambda: str(real_paths.default_checkpoint_path()))
    out_root: str = field(default_factory=lambda: str(real_paths.HERE / "data_real"))
    checkpoint_every: int = 10
    save_video: bool = True

    def load_positions(self, path: str | Path | None = None) -> "RealRobotConfig":
        """Overwrite start/pick poses and table top from real_robot/positions.json."""
        path = Path(path) if path is not None else real_paths.positions_json_path()
        if not path.exists():
            return self
        data = json.loads(path.read_text(encoding="utf-8"))
        pos = data.get("positions", data)

        def _pose(name: str):
            p = pos.get(name)
            if not p:
                return None
            return (float(p["x"]), float(p["y"]), float(p["z"]),
                    float(p["rx"]), float(p["ry"]), float(p["rz"]))

        start = _pose("place_max")
        pick = _pose("object_pick")
        above = _pose("place_above")
        return replace(
            self,
            robot_ip=str(data.get("robot_ip", self.robot_ip)),
            start_pose=start or self.start_pose,
            pick_pose=pick or self.pick_pose,
            table_top_z_mm=(above[2] if above else self.table_top_z_mm),
            min_safe_place_z_mm=(above[2] if above else self.min_safe_place_z_mm),
        )


def build_task_cfg(real_cfg: RealRobotConfig, ckpt_task_cfg: dict | None = None) -> PlaceTaskConfig:
    """Task config used for reward/obs. Start from the checkpoint's own task_cfg
    (already audio-only gating) so compose_gate_reward / audio analysis behave
    exactly as in the run that produced the weights.
    """
    base = TASK_CFG
    if ckpt_task_cfg:
        try:
            base = PlaceTaskConfig.from_dict(ckpt_task_cfg)  # type: ignore[attr-defined]
        except Exception:
            base = replace(TASK_CFG, **{
                k: v for k, v in ckpt_task_cfg.items()
                if hasattr(TASK_CFG, k)
            })
    audio_gentle_db, audio_hard_db = _real_audio_loudness_anchors(base, real_cfg)
    # Hardware has no force/torque or pose estimator: gate must read audio only.
    return replace(
        base,
        use_paper_audio_reward=True,
        paper_g2s_curriculum=True,
        gentle_loudness_weight=0.80,
        gentle_tail_weight=0.20,
        audio_tail_offset_sec=0.22,
        audio_tail_window_sec=0.24,
        audio_gentle_db=audio_gentle_db,
        audio_hard_db=audio_hard_db,
        audio_min_valid_impact_db=float(real_cfg.real_min_valid_impact_dbfs),
        audio_tail_quiet_db=float(real_cfg.real_tail_quiet_dbfs),
        audio_tail_loud_db=float(real_cfg.real_tail_loud_dbfs),
        gate_flat_source="audio",
        gate_require_mujoco_contact=False,
        gate_use_mujoco_stability=False,
        gate_use_drop_height_limits=False,
        max_episode_steps=real_cfg.max_episode_steps,
        release_threshold=real_cfg.release_threshold,
    )


def _real_audio_loudness_anchors(task_cfg: PlaceTaskConfig, real_cfg: RealRobotConfig) -> tuple[float, float]:
    """Return the calibrated quiet/loud primary-impact anchors."""
    band = max(float(real_cfg.real_loudness_band_db), 1e-6)
    gentle_db = float(real_cfg.real_gentle_pass_dbfs)
    hard_db = gentle_db + band
    return float(gentle_db), float(hard_db)


def apply_phase_detection(task_cfg: PlaceTaskConfig, real_cfg: RealRobotConfig, phase: str) -> PlaceTaskConfig:
    """Use one fixed event detector and reward formulation in both stages."""
    if phase not in {"gentle", "flat"}:
        raise ValueError(f"unknown phase {phase!r}")
    return replace(
        task_cfg,
        audio_event_floor_db=float(real_cfg.gentle_event_floor_db),
        audio_event_rel_db=float(real_cfg.gentle_event_rel_db),
        audio_event_min_separation_sec=float(real_cfg.gentle_event_min_separation_sec),
        gate_audio_event_dedup=False,
    )


def build_sac_cfg(real_cfg: RealRobotConfig, ckpt_sac_cfg: dict | None = None) -> SACConfig:
    """SAC config for bounded residual adaptation.

    Paper-facing defaults retain the simulation learning rates, update count,
    batch size, replay capacity, and entropy settings.
    """
    base = SAC_CFG
    if ckpt_sac_cfg:
        try:
            base = SACConfig.from_dict(ckpt_sac_cfg)  # type: ignore[attr-defined]
        except Exception:
            base = replace(SAC_CFG, **{
                k: v for k, v in ckpt_sac_cfg.items()
                if hasattr(SAC_CFG, k)
            })
    cfg = replace(
        base,
        lr_actor=real_cfg.lr_actor,
        lr_critic=real_cfg.lr_critic,
        lr_alpha=real_cfg.lr_alpha,
        updates_per_episode=real_cfg.updates_per_episode,
        batch_size=real_cfg.batch_size,
        replay_capacity=real_cfg.replay_capacity,
        audio_best_max_impact_db=float(real_cfg.real_gentle_pass_dbfs),
        audio_stop_max_impact_db=float(real_cfg.real_gentle_pass_dbfs),
        gentle_cem_gentle_db_threshold=float(real_cfg.real_gentle_pass_dbfs),
        gentle_cem_update_every=int(real_cfg.real_gentle_cem_update_every),
        gentle_cem_init_std=float(real_cfg.real_gentle_cem_init_std),
        gentle_cem_global_sample_prob=float(real_cfg.real_gentle_cem_global_sample_prob),
        gentle_cem_archive_sample_prob=float(real_cfg.real_gentle_cem_archive_sample_prob),
        gentle_cem_archive_local_std=float(real_cfg.real_gentle_cem_archive_local_std),
        gentle_cem_best_local_sample_prob=float(real_cfg.real_gentle_cem_best_local_sample_prob),
        gentle_cem_best_local_std=float(real_cfg.real_gentle_cem_best_local_std),
        gentle_cem_best_jump_improve_score=float(real_cfg.real_gentle_cem_best_jump_improve_score),
        gentle_cem_jump_lock_episodes=int(real_cfg.real_gentle_cem_jump_lock_episodes),
        gentle_cem_lock_std=float(real_cfg.real_gentle_cem_lock_std),
        cem_refine_init_std=float(real_cfg.real_flat_cem_init_std),
        cem_refine_min_std=float(real_cfg.real_flat_cem_min_std),
        cem_refine_max_std=float(real_cfg.real_flat_cem_max_std),
        cem_refine_enable=bool(real_cfg.real_flat_cem_enable),
        flat_refine_train_release_gate=bool(real_cfg.real_flat_refine_train_release_gate),
        actor_distill_weight=float(real_cfg.real_actor_distill_weight),
        audio_dropout_fraction=real_cfg.audio_dropout_fraction,
        num_envs=real_cfg.num_envs,
    )
    object.__setattr__(cfg, "gentle_cem_gate_apply_mode", str(real_cfg.real_gentle_cem_gate_apply_mode))
    object.__setattr__(cfg, "gentle_cem_initial_mean_dz", float(real_cfg.real_gentle_cem_initial_mean_dz))
    object.__setattr__(cfg, "gentle_cem_initial_mean_gate", float(real_cfg.real_gentle_cem_initial_mean_gate))
    object.__setattr__(cfg, "gentle_cem_bootstrap_episodes", int(real_cfg.real_gentle_cem_bootstrap_episodes))
    object.__setattr__(cfg, "gentle_cem_bootstrap_dz_min", float(real_cfg.real_gentle_cem_bootstrap_dz_min))
    object.__setattr__(cfg, "gentle_cem_bootstrap_dz_max", float(real_cfg.real_gentle_cem_bootstrap_dz_max))
    object.__setattr__(cfg, "gentle_cem_bootstrap_gate_min", float(real_cfg.real_gentle_cem_bootstrap_gate_min))
    object.__setattr__(cfg, "gentle_cem_bootstrap_gate_max", float(real_cfg.real_gentle_cem_bootstrap_gate_max))
    object.__setattr__(cfg, "gentle_cem_pre_gentle_global_dz_min", float(real_cfg.real_gentle_cem_pre_gentle_global_dz_min))
    object.__setattr__(cfg, "gentle_cem_pre_gentle_global_dz_max", float(real_cfg.real_gentle_cem_pre_gentle_global_dz_max))
    object.__setattr__(cfg, "gentle_cem_loud_best_max_dz_relax", float(real_cfg.real_gentle_cem_loud_best_max_dz_relax))
    object.__setattr__(cfg, "gentle_cem_loud_best_local_sample_prob", float(real_cfg.real_gentle_cem_loud_best_local_sample_prob))
    object.__setattr__(cfg, "gentle_cem_loud_global_sample_prob", float(real_cfg.real_gentle_cem_loud_global_sample_prob))
    object.__setattr__(cfg, "gentle_cem_loud_best_local_std", float(real_cfg.real_gentle_cem_loud_best_local_std))
    object.__setattr__(cfg, "gentle_cem_loud_jump_std", float(real_cfg.real_gentle_cem_loud_jump_std))
    object.__setattr__(cfg, "gentle_cem_loud_best_anchor_pull", float(real_cfg.real_gentle_cem_loud_best_anchor_pull))
    object.__setattr__(cfg, "gentle_cem_delay_gate_until_gentle", bool(real_cfg.real_gentle_cem_delay_gate_until_gentle))
    object.__setattr__(cfg, "gentle_cem_pre_gentle_gate_delay_min", float(real_cfg.real_gentle_cem_pre_gentle_gate_delay_min))
    object.__setattr__(cfg, "gentle_cem_pre_gentle_gate_delay_max", float(real_cfg.real_gentle_cem_pre_gentle_gate_delay_max))
    object.__setattr__(
        cfg,
        "gentle_cem_use_action_bias_for_gentle_best",
        bool(real_cfg.real_gentle_cem_use_action_bias_for_gentle_best),
    )
    object.__setattr__(
        cfg,
        "flat_refine_ry_negative_only",
        bool(real_cfg.real_flat_ry_negative_only),
    )
    object.__setattr__(cfg, "stage1_residual_bound", tuple(real_cfg.stage1_residual_bound))
    object.__setattr__(cfg, "stage2_residual_bound", tuple(real_cfg.stage2_residual_bound))
    object.__setattr__(
        cfg,
        "flat_refine_neutral_tilt_baseline",
        bool(real_cfg.real_flat_neutral_tilt_baseline),
    )
    object.__setattr__(
        cfg,
        "flat_refine_apply_gentle_gate_bias",
        bool(real_cfg.real_flat_apply_gentle_gate_bias),
    )
    object.__setattr__(cfg, "flat_cem_best_jump_improve_score", float(real_cfg.real_flat_cem_best_jump_improve_score))
    object.__setattr__(cfg, "flat_cem_event_weight", float(real_cfg.real_flat_cem_event_weight))
    object.__setattr__(cfg, "cem_refine_best_local_sample_prob", float(real_cfg.real_flat_cem_best_local_sample_prob))
    object.__setattr__(cfg, "cem_refine_best_local_std", float(real_cfg.real_flat_cem_best_local_std))
    object.__setattr__(cfg, "cem_refine_best_jump_std", float(real_cfg.real_flat_cem_best_jump_std))
    object.__setattr__(cfg, "cem_refine_locked_max_std", float(real_cfg.real_flat_cem_locked_max_std))
    object.__setattr__(cfg, "cem_refine_best_anchor_pull", float(real_cfg.real_flat_cem_best_anchor_pull))
    object.__setattr__(cfg, "cem_refine_global_sample_prob", float(real_cfg.real_flat_cem_global_sample_prob))
    object.__setattr__(cfg, "cem_refine_archive_sample_prob", float(real_cfg.real_flat_cem_archive_sample_prob))
    object.__setattr__(
        cfg,
        "cem_refine_candidate_local_sample_prob",
        float(real_cfg.real_flat_cem_candidate_local_sample_prob),
    )
    object.__setattr__(
        cfg,
        "cem_refine_candidate_local_std",
        float(real_cfg.real_flat_cem_candidate_local_std),
    )
    object.__setattr__(cfg, "flat_cem_force_lock_success", bool(real_cfg.real_flat_cem_force_lock_success))
    object.__setattr__(cfg, "flat_cem_replay_locked_success", bool(real_cfg.real_flat_cem_replay_locked_success))
    object.__setattr__(cfg, "flat_cem_best_confirm_n", int(real_cfg.real_flat_cem_confirm_n))
    object.__setattr__(
        cfg,
        "flat_cem_confirm_event_improvements",
        bool(real_cfg.real_flat_cem_confirm_event_improvements),
    )
    object.__setattr__(cfg, "flat_cem_tune_height", bool(real_cfg.real_flat_cem_tune_height))
    object.__setattr__(cfg, "flat_cem_height_trim_min_action", float(real_cfg.real_flat_cem_height_trim_min_action))
    object.__setattr__(cfg, "flat_cem_height_trim_max_action", float(real_cfg.real_flat_cem_height_trim_max_action))
    object.__setattr__(cfg, "flat_cem_tilt_trim_min_action", float(real_cfg.real_flat_cem_tilt_trim_min_action))
    object.__setattr__(cfg, "flat_cem_tilt_trim_max_action", float(real_cfg.real_flat_cem_tilt_trim_max_action))
    object.__setattr__(cfg, "flat_height_bias_scale", float(real_cfg.real_flat_height_bias_scale))
    object.__setattr__(cfg, "flat_height_bias_lift_action", float(real_cfg.real_flat_height_bias_lift_action))
    object.__setattr__(cfg, "flat_height_bias_min_action", float(real_cfg.real_flat_height_bias_min_action))
    object.__setattr__(cfg, "flat_height_bias_max_action", float(real_cfg.real_flat_height_bias_max_action))
    return cfg


__all__ = [
    "RealRobotConfig",
    "build_task_cfg",
    "apply_phase_detection",
    "build_sac_cfg",
    "HeightSource",
    "Phase",
]
