from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class PlaceTaskConfig:
    scene_xml: str = str(ROOT_DIR / "scene_place.xml")
    urdf_path: str = str(ROOT_DIR / "omy.urdf")
    checkpoint_dir: str = str(PROJECT_DIR / "checkpoints")
    video_dir: str = str(PROJECT_DIR / "videos")
    run_dir: str = str(PROJECT_DIR / "runs")
    log_dir: str = str(PROJECT_DIR / "log")
    audio_tmp_dir: str = str(PROJECT_DIR / "tmp_audio")
    mmaudio_dir: str = str(ROOT_DIR / "ReCAudio")
    mmaudio_checkpoint: str = str(
        ROOT_DIR
        / "ReCAudio"
        / "weights"
        / "recaudio.pth"
    )
    recaudio_elc_checkpoint: str = str(
        ROOT_DIR
        / "ReCAudio"
        / "weights"
        / "recaudio_elc.pt"
    )
    mmaudio_model: str = "collision_large_44k_v2_3s_h2"
    mmaudio_output_dir: str = str(PROJECT_DIR / "tmp_audio" / "mmaudio_output")
    mmaudio_prompt: str = (
        "Silence, then an object is placed onto a surface from {height_mm:.1f} mm above, "
        "producing a contact sound."
    )
    mmaudio_negative_prompt: str = (
        "speech, voice, music, footsteps, hand rubbing, cloth rustle, ambience, "
        "background noise"
    )
    mmaudio_cfg_strength: float = 4.5
    mmaudio_num_steps: int = 25
    mmaudio_duration: float = 3.0
    mmaudio_post_loudness_events: str = "primary"
    mmaudio_use_real_video_features: bool = False

    # Audio reward. Generated audio supplies two terminal concepts:
    # stable placement is judged by a single valid event; gentle placement by
    # both the calibrated impact and tail quiet anchors.
    # `use_paper_audio_reward` selects the additive
    # R_gentle + R_stable - P_tail - P_inv terminal reward.
    use_paper_audio_reward: bool = True
    paper_g2s_curriculum: bool = True
    audio_reward_scale: float = 20.0
    audio_gentle_db: float = -16.5
    audio_hard_db: float = -12.5
    audio_min_valid_impact_db: float = -21.0
    audio_tail_quiet_db: float = -20.0
    audio_tail_loud_db: float = -15.0
    # S_gentle = 0.8 S_impact + 0.2 S_tail.
    gentle_loudness_weight: float = 0.80
    gentle_tail_weight: float = 0.20
    audio_event_floor_db: float = -44.0
    audio_event_rel_db: float = 7.0
    audio_event_peak_margin_db: float = 18.0
    audio_event_min_separation_sec: float = 0.12
    audio_loudness_window_sec: float = 0.20
    # _local_rms_db takes a centre and duration: 0.22 +/- 0.12 gives the
    # paper's non-overlapping [t_i + 0.10, t_i + 0.34] s tail window.
    audio_tail_offset_sec: float = 0.22
    audio_tail_window_sec: float = 0.24
    reward_clip_min: float = -12.0
    reward_clip_max: float = 20.0
    audio_stability_reward: float = 10.0
    # Legacy CLI/checkpoint alias; new code uses audio_stability_reward.
    audio_flatness_reward: float = 6.0
    audio_gentleness_reward: float = 10.0
    audio_contact_reward: float = 0.0
    audio_hard_penalty: float = 6.0
    audio_count_decay: float = 0.85
    audio_extra_event_penalty: float = 10.0
    audio_silence_penalty: float = 6.0
    # Credit assignment for strict RL: after ReCAudio labels the terminal
    # outcome, add small audio-derived rewards to the last few real transitions.
    # This uses only audio event/loudness evidence and does not relabel actions.
    audio_credit_sample_n: int = 12
    audio_credit_success_reward: float = 0.0
    audio_credit_success_min_fraction: float = 0.75
    audio_credit_success_min_fraction_refine: float = 0.25
    audio_credit_loud_penalty: float = 1.20
    audio_credit_multi_event_penalty: float = 0.80
    audio_credit_release_gate_weighted: bool = True
    audio_credit_release_gate_floor: float = 0.10
    audio_credit_release_gate_power: float = 1.0
    # G0 bookkeeping credit. If the policy never releases, there is no
    # ReCAudio job, so assign a small penalty to the final real transitions
    # whose release gate stayed closed. This does not use height/contact/audio
    # success information and does not relabel actions.
    no_release_credit_sample_n: int = 40
    no_release_credit_penalty: float = 0.025
    no_release_replay_sample_n: int = 40
    pre_release_contact_credit_penalty: float = 0.10
    pre_release_contact_descent_penalty: float = 0.30
    valid_release_credit_sample_n: int = 8
    valid_release_credit_reward: float = 0.40
    # Soft guard against the discovered "open immediately" shortcut. This does
    # not invalidate early releases; it only removes the generic valid-release
    # bonus before the policy has spent a short amount of time descending.
    valid_release_credit_min_time_s: float = 0.0
    valid_release_credit_time_ramp_s: float = 0.20
    # Audio-conditioned credit assignment: if the impact is too loud, keep a
    # small amount of credit on preceding real descent actions so SAC learns
    # "lower before release" from the audio label without using release height.
    audio_credit_loud_descent_reward: float = 0.15
    audio_credit_descent_action_min: float = 0.0
    audio_credit_descent_max_time_s: float = 1.0
    audio_credit_descent_late_fade_s: float = 0.35
    # If ReCAudio says the impact is loud and the release happened immediately,
    # add extra negative credit to the opening transition. This is deliberately
    # softer than min_release_time_s: early releases can still succeed.
    audio_credit_early_loud_penalty: float = 0.35
    audio_credit_early_release_time_s: float = 0.20
    audio_credit_early_release_ramp_s: float = 0.20
    # During post-best flat refinement the main policy keeps the best low-height
    # delta-z, but release_gate remains trainable. Freezing release_gate made
    # deterministic eval keep the gripper closed when the frozen best policy had
    # a negative gate bias.
    flat_refine_release_gate_margin: float = 0.0
    # Disabled by default for paper-facing audio-only training. Keep these
    # knobs for optional MuJoCo-supervised runs.
    mujoco_flat_credit_sample_n: int = 0
    mujoco_flat_credit_penalty: float = 0.0
    mujoco_flat_credit_success_reward: float = 0.0
    mujoco_flat_credit_pose_weight: float = 1.00
    mujoco_flat_credit_near_deg: float = 14.0
    mujoco_flat_credit_near_reward: float = 0.0
    mujoco_flat_credit_near_penalty_scale: float = 0.25
    log_mujoco_diagnostics: bool = False
    # Optional (disabled by default): Main training must release before table contact and let the
    # post-release audio decide flat/gentle quality.
    contact_guided_placement: bool = False
    pre_contact_descent_reward: float = 0.0
    pre_contact_release_penalty: float = 0.0
    gentle_contact_hold_reward: float = 0.0
    gentle_contact_release_reward: float = 0.0
    contact_force_penalty: float = 0.0
    # Optional privileged-physics baseline: train/evaluate with explicit MuJoCo
    # placement labels instead of ReCAudio. Contact force is not used.
    mujoco_gentle_stable_reward: bool = False
    mujoco_gentle_drop_mm: float = 5.0
    mujoco_stable_release_tilt_deg: float = 5.0
    mujoco_stable_final_tilt_deg: float = 5.0
    mujoco_stable_slip_mm: float = 2.0
    mujoco_reward_invalid: float = -12.0
    mujoco_reward_released_base: float = -4.0
    mujoco_reward_gentle_base: float = 6.0
    mujoco_reward_success_base: float = 20.0
    mujoco_reward_drop_weight: float = 5.0
    mujoco_reward_tilt_weight: float = 4.0
    mujoco_reward_slip_weight: float = 3.0
    mujoco_reward_motion_weight: float = 1.0

    # Gate reward. Terminal reward is selected by the highest passed gate, then
    # clipped into that gate's range so lower-level shortcuts cannot outscore
    # higher-level behavior.
    gate_reward_ranges: tuple[tuple[float, float], ...] = (
        (-12.0, -8.0),
        (-8.0, -5.0),
        (-5.0, 0.0),
        (-2.0, 4.0),
        (16.0, 20.0),
    )
    gate_reward_bases: tuple[float, ...] = (-10.0, -6.5, -2.5, -0.5, 18.0)
    gate_require_mujoco_contact: bool = False
    gate_use_mujoco_stability: bool = False
    # Calibrated gentle threshold. With audio_gentle_db=-16.5 and
    # audio_hard_db=-12.5, 0.50 means impact_db <= about -14.5 dB.
    gate_gentle_loudness_min: float = 0.50
    # Diagnostic legacy threshold; current gate success ignores tail loudness.
    gate_tail_quiet_min: float = 0.40
    gate_no_release_penalty: float = 5.0
    gate_timeout_penalty: float = 5.0
    # Disabled by default. A hard release-time gate is useful for debugging
    # dragging policies, but it weakens the audio-first claim.
    gate_max_release_time_s: float = 0.0
    gate_late_release_penalty: float = 0.0
    # Boot-strap → stabilize → collapse-recovery phases.
    # Bootstrap (default): lenient reward so SAC can first discover G5.
    # Stabilize: once recent G5 >= gate_stabilize_g5_threshold, enable stricter
    #   terminal/credit penalties for two_audio_events and loud/very_loud impact.
    # Collapse: if recent G5 drops below best_g5 - gate_collapse_drop_threshold,
    #   reload the best checkpoint and optionally reduce actor lr.
    gate_stabilize_enable: bool = True
    gate_stabilize_g5_threshold: float = 0.50
    gate_stabilize_window: int = 100
    gate_strict_two_event_penalty: float = 3.0
    gate_strict_loud_penalty: float = 3.0
    gate_strict_very_loud_penalty: float = 5.0
    gate_collapse_recovery: bool = True
    gate_collapse_drop_threshold: float = 0.20
    gate_collapse_recovery_lr_factor: float = 0.5
    gate_collapse_recovery_min_actor_lr: float = 1.25e-5

    # Default starts in bootstrap mode with a narrow G5 loudness band.
    gate_g5_refine: bool = False
    gate_g5_auto_refine: bool = False
    gate_g5_auto_refine_window: int = 300
    gate_g5_auto_refine_threshold: float = 0.90
    gate_g5_loudness_margin_max: float = 2.0
    gate_g5_refine_base: float = 16.0
    gate_g5_refine_loudness_margin_max: float = 4.0
    # Flatness is audio-first. Dedup is off by default (over-credit risk).
    gate_audio_event_dedup: bool = False
    gate_event_dedup_max_raw_events: int = 2
    gate_event_dedup_max_gap_sec: float = 0.18
    gate_event_dedup_settle_window_sec: float = 0.35
    gate_event_dedup_secondary_drop_db: float = 6.0
    gate_dedup_success_penalty: float = 0.60
    # Optional (disabled by default): keep measured flat diagnostics in logs,
    # but cap terminal reward at the gentle-contact gate.
    gate_disable_flat_reward: bool = False
    # Main mode is audio-only. After best, flatness stays on audio and tightens
    # an acoustic flatness score instead of switching to simulator release pose.
    gate_flat_source: str = "audio"
    gate_best_switch_flat_source: str = "audio"
    gate_audio_flat_score_start: float = 1.00
    gate_audio_flat_score_target: float = 0.55
    gate_audio_flat_tighten_labels: int = 200
    gate_mujoco_flat_tilt_deg: float = 1.5
    gate_mujoco_flat_tilt_start_deg: float = 3.0
    gate_mujoco_flat_release_tilt_deg: float = 5.0
    gate_mujoco_flat_release_tilt_start_deg: float = 12.0
    gate_mujoco_flat_tighten_labels: int = 200
    gate_mujoco_flat_release_tilt_bad_deg: float = 18.0
    gate_mujoco_flat_release_weight: float = 0.90
    gate_mujoco_flat_motion_weight: float = 0.08
    gate_mujoco_flat_slip_weight: float = 0.02
    gate_mujoco_flat_g5_margin: float = 1.00
    gate_mujoco_flat_g5_tilt_penalty: float = 4.00
    gate_mujoco_flat_angvel_max: float = 0.22
    gate_mujoco_flat_linvel_max: float = 0.035
    gate_mujoco_flat_slip_max: float = 0.06
    # In the paper's stable stage all four actions remain trainable.  This flag
    # now means "enter stable stage" in paper mode; legacy mode still freezes.
    freeze_height_after_best: bool = True
    gate_g2_soft_event_loudness_margin: float = 1.10
    gate_g2_soft_event_tail_margin: float = 0.30
    min_release_time_s: float = 0.30
    release_linvel_max: float = 0.50
    release_angvel_max: float = 4.00
    gate_early_release_penalty: float = 2.0
    gate_release_speed_penalty: float = 0.4
    # Keep release height as diagnostics by default. The paper-facing
    # reward should not use simulator drop height to decide gentle success.
    gate_use_drop_height_limits: bool = False
    gate_use_height_gradient: bool = False
    gate_target_drop_height_mm: float = 30.0
    gate_max_flat_drop_height_mm: float = 45.0
    gate_invalid_drop_height_mm: float = 80.0
    gate_height_gradient_upper_mm: float = 120.0
    gate_g0_height_margin_max: float = 1.8
    gate_g0_height_penalty_max: float = 2.0
    gate_g2_height_margin_max: float = 1.6
    gate_g2_height_penalty_max: float = 1.2

    # Dense pre-release shaping: guide SAC to descend low and stay level before
    # releasing. Without this, the terminal-only signal is too sparse to
    # reliably learn gentle placement from 12cm height.
    pre_release_shaping: bool = False
    pre_release_time_penalty: float = 0.001
    pre_release_action_penalty: float = 0.0005
    pre_release_height_target: float = 0.006
    pre_release_height_tolerance: float = 0.006
    pre_release_height_penalty: float = 0.025
    pre_release_descent_bonus: float = 0.04
    pre_release_high_gate_penalty: float = 0.02
    pre_release_tilt_tolerance_deg: float = 8.0
    pre_release_tilt_penalty: float = 0.01
    pre_release_contact_penalty: float = 0.0
    release_process_reward: float = 0.0
    release_height_penalty: float = 0.0
    release_tilt_penalty: float = 0.0

    # MuJoCo / rendering
    sim_dt: float = 0.002
    mujoco_gl: str = "egl"
    vid_w: int = 1920
    vid_h: int = 1080
    vid_fps: int = 30
    vis_w: int = 84
    vis_h: int = 84
    frame_stack: int = 10
    audio_obs_dim: int = 64
    bg_audio_path: str = ""
    # Replay observations use causal dubbed-audio history: each state receives
    # only the current-and-past audio frames aligned to that video time.
    state_dim: int = 0
    gripper_obs_dim: int = 0
    use_dubbed_audio_observation: bool = False

    # Task geometry. The target is intentionally fixed for the first feasibility
    # check; reset randomization covers table/contact uncertainty.
    robot_base_z: float = 0.8
    nominal_table_top_z: float = 0.8
    target_x: float = 0.45
    target_y: float = -0.10
    # Policy-only paper setting: after scripted grasp/transfer, the policy must
    # perform the final descent and release. Do not auto-descend to the table by
    # default; keep that path only as an explicit warm-start option.
    start_tcp_height_above_table: float = 0.12
    start_tcp_height_noise: float = 0.0
    min_start_tcp_height_above_table: float = 0.075
    max_lift_above_start_m: float = 0.005
    transfer_held_root_gap_min: float = 0.012
    reset_auto_descent: bool = False
    auto_descent_target_root_gap: float = 0.025
    min_tcp_height_above_table: float = 0.005
    max_tcp_height_above_table: float = 0.28
    max_abs_tool_tilt_deg: float = 30.0
    lock_wrist_yaw: bool = True

    # Action is continuous tanh in [-1, 1]:
    # [delta_z, delta_roll, delta_pitch, release_gate].
    action_dim: int = 4
    max_delta_z: float = 0.003
    max_delta_angle_deg: float = 1.5
    absolute_tool_tilt_action: bool = False
    absolute_tool_tilt_max_deg: float = 24.0
    release_threshold: float = 0.40
    release_tilt_gate_deg: float = 6.0
    action_repeat: int = 40
    max_episode_steps: int = 220
    settle_steps_after_release: int = 1000
    settle_record_every: int = 40

    # Single placement attempt: the policy chooses pose/height and opens once.
    # Pre-release table contact is invalid in the audio-first default.
    contact_force_min: float = 0.5
    gentle_force_max: float = 15.0
    safe_force_max: float = 30.0
    hard_force_max: float = 60.0
    min_touch_attempts: int = 1
    max_touch_attempts: int = 1
    single_placement_attempt: bool = True
    # Gentle touchdown before release. When the object touches the table before the
    # policy opens, use MuJoCo contact force/penetration to tell a soft set-down
    # (allowed: the arm lowered the object gently and may still release) from a hard
    # ram (invalid G0). This lets the policy place at <20mm without the blanket
    # pre_release_contact penalty blocking every low placement.
    gentle_touchdown_force_max: float = 8.0
    gentle_touchdown_penetration_max: float = 0.002
    suppress_release_above_root_gap: bool = True
    release_guard_root_gap_max: float = 0.010

    # Success / failure thresholds
    success_tilt_deg: float = 5.0
    stable_tilt_deg: float = 8.0
    fallen_tilt_deg: float = 45.0
    success_linvel_max: float = 0.035
    success_angvel_max: float = 0.30
    stable_linvel_max: float = 0.06
    stable_angvel_max: float = 0.45
    success_xy_radius: float = 0.07
    out_of_bounds_radius: float = 0.20
    success_slip_max: float = 0.06
    slip_fail_radius: float = 0.16
    release_root_gap_max: float = 0.055
    release_contact_force_max: float = 0.05
    release_contact_penetration_max: float = 0.0001
    bounce_root_gap_max: float = 0.09
    drop_root_gap_min: float = -0.04

    # Reset randomization — all disabled for pure strategy test
    table_height_noise: float = 0.0
    object_xy_noise: float = 0.0
    object_yaw_noise_deg: float = 0.0
    robot_base_offset_z: float = 0.0
    # Reset should hand control to the policy from a vertical tool pose. If the
    # scripted transfer pre-levels the object, flat refinement has little useful
    # angle signal and CEM can learn to make it worse instead of correcting it.
    nominal_tool_roll_deg: float = 0.0
    nominal_tool_pitch_deg: float = 0.0
    initial_tool_tilt_deg: float = 0.0
    reset_level_object: bool = False
    reset_level_stop_tilt_deg: float = 4.0
    table_friction_range: tuple[float, float] = (1.0, 1.0)
    object_friction_range: tuple[float, float] = (1.0, 1.0)

    # Direct placement training allows release before contact so post-release
    # audio can score the impact. Contact-first is optional.
    enforce_contact_before_release: bool = False
    auto_descent_speed: float = 0.002
    min_retraction_after_contact: float = 0.010
    max_retraction_after_contact: float = 0.050
    retraction_force_scale: float = 0.025

    # Reward tuning
    early_release_penalty: float = 5.0
    contact_first_bonus_max: float = 0.5

    # Grasp and gripper actuator targets for the OMY gripper.
    gripper_open: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    gripper_half: tuple[float, float, float, float] = (0.7, 0.6, 0.7, 0.6)
    gripper_closed: tuple[float, float, float, float] = (1.1, 1.0, 1.1, 1.0)
    reset_grasp_retries: int = 2

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class SACConfig:
    total_episodes: int = 1000
    batch_size: int = 256
    replay_capacity: int = 30_000
    # Default training is policy-only. Scripted teacher rollouts are kept as an
    # explicit bootstrapping option, but are not used unless requested
    # via CLI.
    warmup_episodes: int = 0
    updates_per_episode: int = 8
    gamma: float = 0.99
    tau: float = 0.005
    lr_actor: float = 1e-4
    lr_critic: float = 3e-4
    lr_alpha: float = 1e-4
    hidden_dim: int = 256
    visual_feat_dim: int = 256
    audio_feat_dim: int = 64
    state_feat_dim: int = 128
    grad_clip_norm: float = 1.0
    target_entropy_scale: float = 1.0
    initial_alpha: float = 0.20
    min_alpha: float = 0.05
    alpha_warmup_episodes: int = 0
    checkpoint_every: int = 100
    eval_every: int = 250
    eval_episodes: int = 3
    seed: int = 42
    num_envs: int = 4
    audio_batch_size: int = 4
    audio_workers: int = 2
    audio_fail_sample_n: int = 220
    audio_loud_failure_repeat: int = 1
    audio_multi_event_failure_repeat: int = 1
    # Modality switch. `vision_audio` is the main setting. For
    # alternative runs, `vision_only` zeros audio observations and `audio_only`
    # zeros visual observations while keeping proprioceptive state/gripper.
    input_modality: str = "vision_audio"
    # Optional. Keep 0 for strict SAC/RL.
    audio_anti_release_sample_n: int = 0
    height_curriculum: bool = False
    height_curriculum_heights: str = "0.12"
    height_curriculum_stage_episodes: int = 1500
    height_curriculum_adaptive: bool = True
    height_curriculum_success_window: int = 400
    height_curriculum_success_threshold: float = 0.60
    height_curriculum_min_stage_episodes: int = 400
    height_curriculum_rehearsal_fraction: float = 0.25
    height_curriculum_override_height: float = 0.0
    her_k: int = 0
    her_terminal_window: int = 220
    success_replay_repeat: int = 1
    flat_refine_replay_retain_recent: int = 2500
    flat_refine_success_replay_repeat: int = 1
    flat_refine_her_k: int = 0
    flat_refine_success_sample_fraction: float = 0.0
    flat_refine_near_flat_replay_repeat: int = 0
    flat_refine_near_flat_deg: float = 14.0
    cem_refine_enable: bool = True
    cem_refine_after_best: bool = True
    cem_rank_by_audio_reward: bool = True
    cem_refine_action_dim: int = 4
    # Gentle CEM: explore delta_z bias to discover gentle release height
    # Optional; disabled by default. Current training discovers gentle behavior through
    # SAC audio gate reward/credit; CEM is reserved for post-best flat refine.
    gentle_cem_enable: bool = True
    gentle_cem_update_every: int = 4
    gentle_cem_elite_frac: float = 0.35
    gentle_cem_init_std: float = 0.30
    gentle_cem_min_std: float = 0.020
    gentle_cem_max_std: float = 0.50
    gentle_cem_max_residual: float = 1.00
    gentle_cem_smoothing: float = 0.40
    gentle_cem_bad_penalty: float = 50.0
    gentle_cem_archive_size: int = 32
    gentle_cem_global_sample_prob: float = 0.20
    gentle_cem_archive_sample_prob: float = 0.50
    gentle_cem_archive_local_std: float = 0.08
    gentle_cem_best_jump_improve_db: float = 0.0
    gentle_cem_best_jump_improve_score: float = 0.05
    gentle_cem_jump_lock_episodes: int = 20
    # Best-residual demotion: when a "best" residual repeatedly fails to
    # produce a valid release (no_release / pre_release_contact / timeout),
    # we count the failures within this radius around best and after enough
    # failures we demote the best to the next archive entry. Prevents the CEM
    # from locking on a one-shot lucky residual that the live policy can no
    # longer reproduce.
    gentle_cem_best_demote_radius: float = 0.12
    gentle_cem_best_demote_required_fails: int = 12
    gentle_cem_demote_std: float = 0.18
    gentle_cem_gentle_db_threshold: float = -16.2
    gentle_cem_gentle_bonus: float = 50.0
    gentle_cem_target_drop_height_mm: float = 8.0
    gentle_cem_min_valid_drop_height_mm: float = 1e-6
    gentle_cem_low_drop_lock_mm: float = 10.0
    gentle_cem_near_low_drop_lock_mm: float = 20.0
    gentle_cem_low_drop_bonus: float = 25.0
    gentle_cem_drop_penalty_per_mm: float = 4.0
    gentle_cem_best_local_sample_prob: float = 0.97
    gentle_cem_best_local_std: float = 0.015
    # Once a credible quiet + low-drop sample appears, CEM should stop
    # wandering and reproduce it immediately.
    gentle_cem_hard_lock_sample_prob: float = 0.995
    gentle_cem_hard_lock_std: float = 0.008
    gentle_cem_hard_lock_episodes: int = 40
    gentle_cem_best_anchor_pull: float = 0.92
    gentle_cem_lock_std: float = 0.020
    gentle_cem_deactivate_gentle_rate: float = 0.60
    gentle_cem_deactivate_low_drop_rate: float = 0.60
    gentle_cem_deactivate_max_drop_height_mm: float = 10.0
    gentle_cem_deactivate_window: int = 20
    cem_refine_update_every: int = 4
    cem_refine_elite_frac: float = 0.35
    # The paper reports an initial CEM variance of 0.09, i.e. std = 0.30.
    cem_refine_init_std: float = 0.30
    cem_refine_min_std: float = 0.010
    cem_refine_max_std: float = 0.35
    cem_refine_max_residual: float = 0.75
    cem_refine_smoothing: float = 0.35
    cem_refine_tilt_weight: float = 0.0
    cem_refine_angvel_weight: float = 0.0
    cem_refine_slip_weight: float = 0.0
    cem_refine_bad_penalty: float = 35.0
    cem_refine_archive_size: int = 48
    cem_refine_archive_sample_frac: float = 0.35
    cem_refine_archive_tilt_margin_deg: float = 0.25
    cem_refine_bad_window_tilt_deg: float = 14.0
    cem_refine_archive_pull: float = 0.70
    cem_refine_archive_sample_prob: float = 0.20
    cem_refine_archive_local_std: float = 0.030
    cem_refine_archive_local_std_min: float = 0.010
    cem_refine_target_tilt_deg: float = 5.0
    cem_refine_stall_window: int = 24
    cem_refine_stall_improve_deg: float = 0.03
    cem_refine_stall_std_boost: float = 1.25
    cem_refine_global_sample_prob: float = 0.01
    cem_refine_best_jump_improve_deg: float = 0.10
    cem_refine_best_jump_std: float = 0.012
    cem_refine_lock_tilt_deg: float = 8.0
    cem_refine_locked_max_std: float = 0.020
    cem_refine_best_local_sample_prob: float = 0.98
    cem_refine_best_local_std: float = 0.010
    cem_refine_best_anchor_pull: float = 0.98
    cem_refine_prelock_best_local_sample_prob: float = 0.62
    cem_refine_prelock_best_local_std: float = 0.055
    cem_refine_prelock_jump_std: float = 0.080
    cem_refine_prelock_anchor_pull: float = 0.55
    cem_refine_prelock_global_sample_prob: float = 0.10
    # Paper G2S Stage 2: keep live Stage-2 actor output (do NOT overwrite with
    # frozen Stage-1 actor), while reducing delta_z and release_gate authority.
    cem_refine_use_frozen_baseline: bool = False
    stage2_dz_gate_scale: float = 0.50
    cem_refine_reset_on_best: bool = True
    flat_refine_absolute_tool_tilt: bool = False
    flat_refine_absolute_tool_tilt_max_deg: float = 24.0
    # Flat CEM (LocalCEMRefiner) scoring. Audio events/tail plus post-impact
    # acoustic descriptors provide a continuous flatness target without reading
    # simulator release tilt.
    flat_cem_use_mujoco_release_tilt: bool = False
    flat_cem_event_weight: float = 1.0
    flat_cem_ring_weight: float = 0.35
    flat_cem_late_energy_weight: float = 0.35
    flat_cem_secondary_peak_weight: float = 0.20
    flat_cem_decay_weight: float = 0.15
    flat_cem_settle_weight: float = 0.10
    # Indirect post-release stability terms. These do not read pose angles;
    # they penalize continued contacts/motion after the first gentle impact.
    flat_cem_post_contact_weight: float = 0.06
    flat_cem_angvel_weight: float = 0.08
    flat_cem_slip_weight: float = 1.50
    flat_cem_bounce_weight: float = 0.02
    flat_cem_score_epsilon: float = 0.001
    flat_cem_score_version: int = 4
    flat_cem_best_confirm_n: int = 1
    flat_cem_best_confirm_residual_dist: float = 0.18
    flat_cem_best_confirm_score_gap: float = 0.20
    # Flat-CEM-specific tail thresholds. The post-release tail of the generated
    # impact sits around -43 dB, far below the global gentle tail band
    # (audio_tail_quiet_db/-20). With the global band the tail-ring term clips to
    # 0 and the flat reward is dead. Calibrated so a flat set-down (~-43.4 dB)
    # maps low and a tilted, rocking placement (~-42.5 dB) maps higher, giving
    # the CEM a usable (if weak) acoustic flatness gradient.
    flat_cem_tail_quiet_db: float = -44.0
    flat_cem_tail_loud_db: float = -41.0
    flat_cem_release_tilt_bad_deg: float = 18.0
    flat_cem_release_angvel_max: float = 0.22
    flat_cem_slip_max: float = 0.06
    flat_cem_target_score: float = 0.05
    flat_cem_lock_score: float = 0.20
    flat_cem_bad_window_score: float = 0.80
    flat_cem_best_jump_improve_score: float = 0.003
    flat_refine_train_release_gate: bool = False
    # Stable CEM: refines roll/pitch after flat audio CEM converges, using
    # indirect post-release stability signals. It intentionally does not read
    # release/final tilt angles.
    stable_cem_enable: bool = False
    stable_cem_start_after_flat_lock: bool = True
    stable_cem_init_std: float = 0.035
    stable_cem_min_std: float = 0.010
    stable_cem_max_std: float = 0.10
    stable_cem_max_residual: float = 0.18
    stable_cem_global_sample_prob: float = 0.02
    stable_cem_archive_sample_prob: float = 0.15
    stable_cem_archive_local_std: float = 0.020
    stable_cem_prelock_global_sample_prob: float = 0.25
    stable_cem_prelock_best_local_sample_prob: float = 0.55
    stable_cem_prelock_best_local_std: float = 0.075
    stable_cem_prelock_jump_std: float = 0.080
    stable_cem_prelock_anchor_pull: float = 0.65
    stable_cem_best_local_sample_prob: float = 0.94
    stable_cem_best_local_std: float = 0.012
    stable_cem_best_jump_std: float = 0.012
    stable_cem_best_anchor_pull: float = 0.95
    stable_cem_hard_lock_after_best: bool = True
    stable_cem_hard_lock_std: float = 0.003
    stable_cem_hard_lock_confirm_n: int = 5
    stable_cem_hard_lock_confirm_success_n: int = 3
    stable_cem_hard_lock_confirm_dist: float = 0.025
    stable_cem_hard_unlock_window: int = 10
    stable_cem_hard_unlock_bad_n: int = 5
    stable_cem_hard_unlock_std: float = 0.050
    stable_cem_archive_size: int = 24
    stable_cem_update_every: int = 6
    stable_cem_elite_frac: float = 0.35
    stable_cem_smoothing: float = 0.40
    stable_cem_best_jump_improve_score: float = 0.05
    stable_cem_initial_accept_score: float = 220.0
    stable_cem_best_accept_score: float = 12.0
    stable_cem_bad_penalty: float = 50.0
    # Stable CEM scoring weights: mix audio flat (preserve) + indirect stable
    # motion signals (refine). No direct tilt angle is used.
    stable_cem_audio_weight: float = 0.15
    stable_cem_stable_weight: float = 0.85
    stable_cem_angvel_weight: float = 7.0
    stable_cem_slip_weight: float = 14.0
    stable_cem_bounce_weight: float = 0.22
    stable_cem_contact_weight: float = 0.35
    stable_cem_late_energy_weight: float = 0.35
    stable_cem_secondary_peak_weight: float = 0.25
    stable_cem_score_version: int = 3
    mujoco_height_lock_max_release_tilt_deg: float = 12.0
    mujoco_height_lock_max_final_tilt_deg: float = 12.0
    mujoco_height_lock_max_slip_mm: float = 3.0
    audio_best_window: int = 20
    audio_best_min_labels: int = 20
    audio_best_min_g5_rate: float = 0.90
    audio_best_min_delta: float = 0.0
    # G2S transition window. Paper mode advances when 18/20 valid rollouts are
    # gentle; the legacy low-drop fields below are retained as options.
    audio_best_min_low_drop_count: int = 18
    audio_best_max_drop_height_mm: float = 10.0
    # Sound-only best gate: a recent episode counts as a "quiet low" placement
    # when impact_db <= this. impact_db tracks release height (r~0.8), so this
    # replaces the privileged drop_height gate without reading simulator height.
    audio_best_max_impact_db: float = -16.2
    audio_best_single_good_lock_enable: bool = False
    audio_best_single_good_max_drop_height_mm: float = 10.0
    audio_best_single_good_max_impact_db: float = -16.2
    audio_collapse_warn_drop: float = 0.20
    audio_collapse_warn_cooldown: int = 100
    audio_collapse_recovery_max_count: int = 0
    audio_refine_collapse_window: int = 20
    audio_refine_collapse_min_labels: int = 20
    audio_refine_collapse_g5_rate: float = 0.20
    audio_refine_collapse_gentle_rate: float = 0.70
    audio_refine_collapse_grace_labels: int = 30
    audio_refine_collapse_cooldown: int = 20
    audio_collapse_g0_rate: float = 0.50
    audio_collapse_g0_min_labels: int = 20
    audio_best_refine_actor_lr_factor: float = 0.25
    audio_best_refine_min_actor_lr: float = 1e-6
    audio_best_save_buffer: bool = True
    audio_collapse_restore_buffer: bool = True
    # Stop only after flat refinement has had time to train: episode > 600 and
    # more than 90 G5 labels in the latest 100 valid ReCAudio labels.
    audio_stop_on_g5: bool = False
    audio_stop_min_episode: int = 600
    audio_stop_window: int = 100
    audio_stop_min_labels: int = 100
    audio_stop_min_g5_count: int = 91
    audio_stop_min_refine_labels: int = 0
    audio_stop_max_tilt_deg: float = 5.0
    audio_stop_max_flat_audio_score: float = 0.55
    audio_stop_max_impact_db: float = -15.7
    audio_stop_max_drop_height_mm: float = 10.0
    audio_stop_checkpoint_name: str = "sac_early_stop.pt"
    bc_loss_weight: float = 0.0
    bc_dim_weights: str = "4.0,1.0,1.0,50.0"
    audio_dropout_fraction: float = 0.0
    bc_zero_audio_loss_weight: float = 1.0
    # Q-filtered absorption: gently pulls the actor toward in-distribution
    # replay actions whose critic Q-value exceeds the actor's current output,
    # preventing OOD critic drift and helping the bare actor absorb CEM gains.
    actor_distill_weight: float = 0.25
    success_sample_fraction: float = 0.0
    bc_sample_fraction: float = 0.0
    scripted_mix_start: float = 0.0
    scripted_mix_final: float = 0.0
    scripted_mix_decay_episodes: int = 6000

    def to_dict(self) -> dict:
        return asdict(self)


TASK_CFG = PlaceTaskConfig()
SAC_CFG = SACConfig()
