"""Real-robot SAC fine-tuning loop (sim-to-real).

One episode mirrors the sim training step, with ReCAudio replaced by a real mic:

  1. operator refills the object stand, presses Enter
  2. env.reset(): auto-grasp + lift to start, begin mic/camera clip
  3. closed-loop rollout: policy (zero live audio) drives the arm via ServoP,
     each transition stamped with video_time_sec, until release_gate or timeout
  4. save the mic WAV (+ optional MP4)
  5. analyze_collision_audio(WAV) over the post-release window  -> audio summary
  6. apply_audio_terminal_reward(): paper audio reward plus retrospective credit
     spread over the trajectory prefix
  7. attach_audio_observations(): rewrite each transition's obs['audio'] from the
     REAL recorded mel features -- this is the replay fill-back that lets the
     policy learn to *use* audio even though it is zero at decision time
  8. replay.add_trajectory(); run the paper's eight SAC updates
  9. periodic checkpoint (sim-loadable layout)

Curriculum: phase="gentle" first with [dz, 0, 0, gate], then auto-advance to
the full four-action stable phase while retaining a frozen Stage-1 actor
reference, matching the paper and simulation flow.

Run:  python real_train.py --episodes 120 --phase gentle
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import real_paths
from real_agent import RealSACAgent
from real_config import RealRobotConfig, build_sac_cfg, build_task_cfg
from real_env import RealPlaceEnv
from real_obs import RealObservationBuilder
from real_config import apply_phase_detection

# Make torchaudio.load work even when torchcodec/FFmpeg is absent (falls back to
# soundfile). MUST run before importing audio_reward's load path is exercised.
from real_audio_compat import ensure_torchaudio_load
ensure_torchaudio_load()

# reused, hardware-agnostic halves of the sim stack
from audio_reward import analyze_collision_audio, apply_audio_terminal_reward, attach_audio_observations


class TeeWriter:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return any(getattr(stream, "isatty", lambda: False)() for stream in self.streams)
import torch

from dobot_controller import ConnectionLostError, DobotController
from camera_recorder import CameraRecorder
from audio_recorder import AudioRecorder


def configure_flat_gate_assist(real_cfg: RealRobotConfig, agent: RealSACAgent) -> None:
    """Carry the learned gentle release timing into flat without using height."""
    real_cfg.real_flat_gate_assist_until_step = None
    best_step = getattr(agent.gentle_cem, "best_release_step", None)
    if bool(getattr(real_cfg, "real_flat_use_gentle_gate_assist", True)) and best_step is not None:
        real_cfg.real_flat_gate_assist_until_step = max(
            0,
            int(best_step) - int(getattr(real_cfg, "real_flat_gate_assist_step_margin", 1)),
        )
    release_steps = max(1, int(best_step or 36))
    per_step_mm = max(1e-6, float(getattr(real_cfg, "max_delta_z_mm", 3.0)))
    up_mm = max(0.0, float(getattr(real_cfg, "real_flat_cem_height_trim_up_mm", 6.0)))
    down_mm = max(0.0, float(getattr(real_cfg, "real_flat_cem_height_trim_down_mm", 3.0)))
    trim_min = -float(np.clip(down_mm / (per_step_mm * float(release_steps)), 0.0, 0.30))
    trim_max = float(np.clip(up_mm / (per_step_mm * float(release_steps)), 0.0, 0.30))
    if not bool(getattr(real_cfg, "real_flat_cem_initial_lift", True)):
        trim_max = 0.0
    real_cfg.real_flat_cem_height_trim_release_steps = release_steps
    real_cfg.real_flat_cem_height_trim_limit_action = trim_max
    real_cfg.real_flat_cem_height_trim_min_action = trim_min
    real_cfg.real_flat_cem_height_trim_max_action = trim_max
    object.__setattr__(agent.sac_cfg, "flat_cem_height_trim_min_action", trim_min)
    object.__setattr__(agent.sac_cfg, "flat_cem_height_trim_max_action", real_cfg.real_flat_cem_height_trim_max_action)
    if bool(getattr(real_cfg, "real_flat_cem_height_trim_initial_bias", True)):
        try:
            if getattr(agent.cem_refiner, "best_residual", None) is None:
                agent.cem_refiner.mean[0] = float(np.clip(0.5 * (trim_min + trim_max), trim_min, trim_max))
        except Exception:
            pass


def configure_gentle_best_release_step(real_cfg: RealRobotConfig, agent: RealSACAgent) -> None:
    """Use the audio-discovered gentle best release step as the reproduction failsafe."""
    real_cfg.real_gentle_cem_best_release_after_step = None
    if not bool(getattr(real_cfg, "real_gentle_cem_use_best_release_step", True)):
        return
    if not bool(getattr(agent.gentle_cem, "best_gentle", False)):
        return
    best_step = getattr(agent.gentle_cem, "best_release_step", None)
    if best_step is None:
        return
    margin = int(getattr(real_cfg, "real_gentle_cem_best_release_step_margin", 0))
    real_cfg.real_gentle_cem_best_release_after_step = max(1, int(best_step) + margin)


def maybe_unlock_flat_height_lift(real_cfg: RealRobotConfig, agent: RealSACAgent, gentle_audio_ok: bool) -> bool:
    """After flat reproduces gentle once, allow CEM to fine-tune height upward too."""
    if not bool(getattr(real_cfg, "real_flat_cem_unlock_lift_after_gentle", True)):
        return False
    if not bool(gentle_audio_ok):
        return False
    trim_limit = float(getattr(real_cfg, "real_flat_cem_height_trim_limit_action", 0.0))
    if trim_limit <= 0.0:
        return False
    if float(real_cfg.real_flat_cem_height_trim_max_action) >= trim_limit:
        return False
    real_cfg.real_flat_cem_height_trim_max_action = trim_limit
    object.__setattr__(agent.sac_cfg, "flat_cem_height_trim_max_action", trim_limit)
    return True


def rebase_gentle_cem_sim_prior_for_real(real_cfg: RealRobotConfig, agent: RealSACAgent) -> bool:
    """Keep the sim residual prior but discard sim-score dominance on real mic."""
    if not bool(getattr(real_cfg, "real_gentle_cem_rebase_sim_prior", True)):
        return False
    cem = agent.gentle_cem
    best_residual = getattr(cem, "best_residual", None)
    if best_residual is None:
        return False
    try:
        best_score = float(getattr(cem, "best_score", float("inf")))
    except (TypeError, ValueError):
        return False
    threshold = float(getattr(real_cfg, "real_gentle_cem_rebase_if_best_below_dbfs", -70.0))
    if not np.isfinite(best_score) or best_score >= threshold:
        return False

    prior = np.asarray(best_residual, dtype=np.float32).reshape(2).copy()
    max_res = float(getattr(agent.sac_cfg, "gentle_cem_max_residual", 1.0))
    prior[0] = min(float(np.clip(prior[0], -max_res, max_res)), 0.0)
    prior[1] = float(np.clip(prior[1], -max_res, max_res))
    cem.mean = prior.copy()
    cem.best_residual = prior.copy()
    if hasattr(cem, "best_action_bias"):
        cem.best_action_bias = None
    if hasattr(cem, "best_action_mean"):
        cem.best_action_mean = None
    cem.best_score = float("inf")
    cem.best_impact_db = 0.0
    cem.best_release_step = None
    cem.best_gentle = False
    cem.pending.clear()
    cem.history.clear()
    cem.archive.clear()
    cem.update_count = 0
    cem.jump_lock_remaining = 0
    if hasattr(cem, "best_failure_streak"):
        cem.best_failure_streak = 0
    if hasattr(cem, "best_reproduce_fail_streak"):
        cem.best_reproduce_fail_streak = 0
    loud_std = float(getattr(agent.sac_cfg, "gentle_cem_loud_jump_std", 0.25))
    min_std = float(getattr(agent.sac_cfg, "gentle_cem_min_std", 0.02))
    max_std = float(getattr(agent.sac_cfg, "gentle_cem_max_std", 0.50))
    cem.std = np.full(2, np.clip(loud_std, min_std, max_std), dtype=np.float32)
    return True


def rollout_episode(
    env: RealPlaceEnv,
    agent: RealSACAgent,
    *,
    deterministic: bool,
    cem_residual: np.ndarray | None = None,
    gentle_cem_residual: np.ndarray | None = None,
) -> tuple[list[dict], dict]:
    """One closed-loop episode. Returns (trajectory, terminal_info).

    CEM residuals are sampled by the trainer before rollout and stamped into
    each transition's info so the audio reward payload can carry them through
    to update_from_audio_result for CEM distribution updates.
    """
    obs = env.reset()
    done = False
    trajectory: list[dict] = []
    terminal_info: dict = {}
    while not done:
        actor_action_no_cem = agent.select_action(
            obs,
            deterministic=True,
            cem_residual=None,
            gentle_cem_residual=None,
        )
        action = agent.select_action(
            obs, deterministic=deterministic,
            cem_residual=cem_residual,
            gentle_cem_residual=gentle_cem_residual,
        )
        next_obs, reward, done, info = env.step(action, gentle_cem_residual=gentle_cem_residual)
        replay_action = np.asarray(info.get("effective_action", action), dtype=np.float32)
        info = dict(info)
        if gentle_cem_residual is not None:
            info["gentle_cem_residual"] = np.asarray(gentle_cem_residual, dtype=np.float32).tolist()
        if cem_residual is not None:
            info["cem_residual"] = np.asarray(cem_residual, dtype=np.float32).tolist()
        info["actor_det_action_no_cem"] = np.asarray(actor_action_no_cem, dtype=np.float32).tolist()
        trajectory.append({
            "obs": obs,
            "action": replay_action,
            "reward": float(reward),
            "next_obs": next_obs,
            "done": bool(done),
            "info": info,
        })
        obs = next_obs
        terminal_info = info
    return trajectory, terminal_info


def rollout_action_bias_mean(trajectory: list[dict]) -> list[float] | None:
    """Mean executed action bias relative to deterministic actor-no-CEM action.

    This is action-space provenance from the successful rollout, not a height
    label. Flat uses it to preserve the gentle placement when freezing height.
    """
    diffs: list[np.ndarray] = []
    for tr in trajectory:
        info = tr.get("info", {})
        effective = info.get("effective_action", tr.get("action"))
        actor = info.get("actor_det_action_no_cem")
        if effective is None or actor is None:
            continue
        try:
            eff = np.asarray(effective, dtype=np.float32).reshape(-1)
            act = np.asarray(actor, dtype=np.float32).reshape(-1)
        except (TypeError, ValueError):
            continue
        if eff.size < 4 or act.size < 4:
            continue
        diffs.append(np.asarray([eff[0] - act[0], eff[3] - act[3]], dtype=np.float32))
    if not diffs:
        return None
    return np.mean(np.stack(diffs, axis=0), axis=0).astype(np.float32).tolist()


def rollout_action_mean(trajectory: list[dict]) -> list[float] | None:
    """Mean executed [dz, gate] action from the rollout.

    This lets flat reproduce the audio-selected gentle action itself instead of
    only preserving a residual relative to a later actor output.
    """
    vals: list[np.ndarray] = []
    for tr in trajectory:
        info = tr.get("info", {})
        effective = info.get("effective_action", tr.get("action"))
        if effective is None:
            continue
        try:
            eff = np.asarray(effective, dtype=np.float32).reshape(-1)
        except (TypeError, ValueError):
            continue
        if eff.size < 4:
            continue
        vals.append(np.asarray([eff[0], eff[3]], dtype=np.float32))
    if not vals:
        return None
    return np.mean(np.stack(vals, axis=0), axis=0).astype(np.float32).tolist()


def choose_rollout_determinism(
    *,
    phase: str,
    cli_deterministic: bool,
    real_cfg: RealRobotConfig,
    agent: RealSACAgent,
) -> tuple[bool, str]:
    if cli_deterministic:
        return True, "cli"
    if (
        phase == "gentle"
        and bool(getattr(real_cfg, "real_gentle_deterministic_during_cem", True))
        and bool(getattr(agent.gentle_cem, "active", False))
    ):
        if bool(getattr(agent.gentle_cem, "best_gentle", False)):
            return True, "gentle_cem_best"
        return True, "gentle_cem_search"
    if (
        phase == "gentle"
        and bool(getattr(real_cfg, "real_gentle_deterministic_after_best", True))
        and bool(getattr(agent.gentle_cem, "best_gentle", False))
    ):
        return True, "gentle_cem_best"
    if (
        phase == "flat"
        and bool(getattr(real_cfg, "real_flat_deterministic_cem", True))
        and bool(getattr(agent.cem_refiner, "active", False))
    ):
        return True, "flat_cem"
    return False, "exploration"


def compute_audio_reward(trajectory, terminal_info, audio_path, audio_array, real_cfg, task_cfg, detect_cfg=None):
    """Analyse the real mic WAV, compose the terminal gate reward, and fill the
    real audio features back into every transition's observation (point 5).

    `detect_cfg` carries the PHASE-SPECIFIC event-detection knobs (gentle=sensitive,
    flat=dedup/clean); it is used for the impact analysis + gate composition only.
    The mel observation timeline (attach_audio_observations) uses `task_cfg`, since
    detection thresholds do not affect the mel features the policy observes.

    Returns (rebuilt_trajectory, gate_level, terminal_reward, audio_summary).
    """
    detect_cfg = detect_cfg if detect_cfg is not None else task_cfg
    samplerate = int(real_cfg.audio_samplerate)
    clip_duration = (len(audio_array) / float(samplerate)) if audio_array is not None and len(audio_array) else 0.0
    if clip_duration <= 0.0:
        clip_duration = float(terminal_info.get("next_video_time_sec", real_cfg.settle_time_sec))

    release_t = float(terminal_info.get("release_t_sec", 0.0))
    win_start = max(0.0, release_t + float(real_cfg.audio_window_start_sec))
    win_end = win_start + float(real_cfg.audio_window_len_sec)

    # 1) impact analysis over the post-release window (phase-specific detection)
    audio_summary = analyze_collision_audio(audio_path, detect_cfg, start_sec=win_start, end_sec=win_end)
    _apply_quiet_zero_event_success(audio_summary, terminal_info, real_cfg)

    # 2) terminal gate reward + credit spread over the prefix (sim parity)
    rebuilt, _final = apply_audio_terminal_reward(trajectory, audio_summary, detect_cfg)

    # 3) fill REAL audio features back into obs/next_obs of every transition.
    #    clip_start_sec=0 because video_time_sec is measured from clip start.
    rebuilt = attach_audio_observations(
        rebuilt,
        audio_path,
        clip_start_sec=0.0,
        duration_sec=clip_duration,
        full_duration_sec=clip_duration,
        cfg=task_cfg,
    )

    last_metrics = rebuilt[-1]["info"].get("placement_metrics", {}) if rebuilt else {}
    gate_level = int(last_metrics.get("gate_level", 0))
    terminal_reward = float(rebuilt[-1]["reward"]) if rebuilt else 0.0
    return rebuilt, gate_level, terminal_reward, audio_summary


def _apply_quiet_zero_event_success(audio_summary: dict, terminal_info: dict, real_cfg: RealRobotConfig) -> None:
    """Legacy variant that promotes very quiet zero-event clips to success.

    The paper route keeps this disabled: zero detected events are invalid.
    """
    if not bool(getattr(real_cfg, "quiet_zero_event_success", False)):
        return
    if not bool(terminal_info.get("released", False)):
        return
    try:
        event_count = int(audio_summary.get("event_count", 0) or 0)
    except (TypeError, ValueError):
        event_count = 0
    if event_count > 0:
        return
    try:
        impact_db = float(audio_summary.get("impact_db", audio_summary.get("max_db", 0.0)))
    except (TypeError, ValueError):
        return
    if not np.isfinite(impact_db):
        return
    quiet_db = float(getattr(real_cfg, "real_gentle_pass_dbfs", -45.0))
    if impact_db > quiet_db:
        return

    audio_summary["quiet_zero_event_success"] = True
    audio_summary["quiet_zero_event_original_event_count"] = int(event_count)
    audio_summary["quiet_zero_event_threshold_dbfs"] = float(quiet_db)
    audio_summary["event_count"] = 1
    audio_summary["audio_event_count"] = 1
    audio_summary["effective_audio_event_count"] = 1
    audio_summary["event_deduped"] = False
    audio_summary["soft_extra_events"] = 0
    audio_summary["tail_db"] = float(audio_summary.get("tail_db", -120.0))
    audio_summary["loudness_score"] = 1.0
    audio_summary["tail_quiet_score"] = 1.0
    audio_summary["gentleness_score"] = 1.0
    audio_summary["gentle_score"] = 1.0
    audio_summary["gentle_gate"] = 1.0
    audio_summary["count_score"] = 1.0
    audio_summary["flat_score"] = 1.0
    audio_summary["stability_score"] = 1.0
    audio_summary["quality"] = 1.0
    audio_summary["stable"] = True
    audio_summary["flat"] = True
    audio_summary["gentle"] = True
    audio_summary["hard"] = False
    # Make the continuous flat score agree with the discrete success decision.
    audio_summary["flat_audio_score"] = 0.0
    audio_summary["late_energy_ratio"] = 0.0
    audio_summary["late_energy_ratio_db"] = 0.0
    audio_summary["secondary_peak_score"] = 0.0
    audio_summary["tail_decay_score"] = 0.0
    audio_summary["settle_time_score"] = 0.0
    audio_summary["post_release_contact_events"] = 1


def _is_no_contact_fail(fail_reason) -> bool:
    return str(fail_reason) == "no_post_release_contact"


def _is_contact_valid_for_gentle(fail_reason, real_cfg: RealRobotConfig) -> bool:
    if bool(getattr(real_cfg, "gentle_advance_ignore_no_contact", True)) and _is_no_contact_fail(fail_reason):
        return False
    return True


def _recent_gentle_advance_stats(recent_gate_events: list[dict], real_cfg: RealRobotConfig) -> dict:
    w = int(real_cfg.gentle_advance_window)
    valid = [r for r in recent_gate_events if bool(r.get("advance_valid", True))]
    recent = valid[-w:] if len(valid) >= w else valid
    gentle_count = sum(1 for r in recent if r.get("gentle"))
    quiet_db = float(real_cfg.gentle_advance_quiet_db)
    quiet_count = sum(
        1 for r in recent
        if r.get("impact_db") is not None and float(r["impact_db"]) <= quiet_db
    )
    need = int(np.ceil(float(real_cfg.gentle_advance_gate_rate) * w))
    return {
        "kind": "recent",
        "count": int(gentle_count),
        "total": int(len(recent)),
        "need": int(need),
        "rate": gentle_count / max(1, len(recent)),
        "quiet_rate": quiet_count / max(1, len(recent)),
        "ready": bool(len(recent) >= w and gentle_count >= need),
    }


def _gentle_cem_elite_advance_stats(agent: RealSACAgent, real_cfg: RealRobotConfig) -> dict:
    w = int(getattr(real_cfg, "gentle_advance_elite_window", real_cfg.gentle_advance_window))
    rate = float(getattr(real_cfg, "gentle_advance_elite_rate", real_cfg.gentle_advance_gate_rate))
    need = int(np.ceil(rate * w))
    archive = list(getattr(agent.gentle_cem, "archive", []) or [])
    if bool(getattr(real_cfg, "gentle_advance_ignore_no_contact", True)):
        archive = [x for x in archive if not _is_no_contact_fail(x.get("gate_fail_reason"))]
    elite = sorted(archive, key=lambda x: float(x.get("score", float("inf"))))[:w]
    gentle_db = float(real_cfg.real_gentle_pass_dbfs)
    gentle_count = 0
    for item in elite:
        impact_db = item.get("impact_db")
        item_gentle = bool(item.get("gentle", False))
        if impact_db is not None:
            try:
                item_gentle = item_gentle or float(impact_db) <= gentle_db
            except (TypeError, ValueError):
                pass
        gentle_count += int(item_gentle)
    best_gentle = bool(getattr(agent.gentle_cem, "best_gentle", False))
    return {
        "kind": "cem_elite",
        "count": int(gentle_count),
        "total": int(len(elite)),
        "need": int(need),
        "rate": gentle_count / max(1, len(elite)),
        "best_gentle": bool(best_gentle),
        "ready": bool(best_gentle and len(elite) >= w and gentle_count >= need),
    }


def _gentle_advance_stats(recent_gate_events: list[dict], agent: RealSACAgent, real_cfg: RealRobotConfig) -> dict:
    recent = _recent_gentle_advance_stats(recent_gate_events, real_cfg)
    elite = _gentle_cem_elite_advance_stats(agent, real_cfg)
    # Flat handoff must be based on recent real rollouts. The CEM elite archive
    # is diagnostic only; otherwise old quiet samples can advance while the
    # current policy is still only 7/10 gentle.
    ready = bool(recent["ready"])
    reason = "recent" if recent["ready"] else None
    return {"ready": ready, "reason": reason, "recent": recent, "elite": elite}


def discard_active_recording(camera, mic) -> None:
    """Drop a partial episode clip after a hardware interruption."""
    try:
        mic.stop_clip()
    except Exception:
        pass
    try:
        camera.stop_clip()
    except Exception:
        pass


def recover_robot_connection(robot, env: RealPlaceEnv, real_cfg: RealRobotConfig, reason: BaseException | str) -> None:
    """Reconnect forever, then reinitialize the robot and return to wait pose."""
    interval = max(0.5, float(getattr(real_cfg, "reconnect_retry_interval_sec", 5.0)))
    attempt = 0
    print(f"[connection] lost during episode: {reason!r}")
    while True:
        attempt += 1
        print(f"[connection] reconnect attempt {attempt}...")
        try:
            try:
                robot.disconnect()
            except Exception:
                pass
            time.sleep(interval)
            robot.connect()
            robot.init_robot(speed=real_cfg.approach_speed_pct, use_gripper=real_cfg.use_gripper)
            env.go_to_wait()
            env.done = True
            print("[connection] reconnected and returned to wait pose; continuing")
            return
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            print(f"[connection] reconnect failed: {exc!r}; retrying in {interval:.1f}s")


def operator_input_with_connection_recovery(
    prompt: str,
    robot,
    env: RealPlaceEnv,
    real_cfg: RealRobotConfig,
) -> str:
    """Read operator input while still allowing robot reconnect during the wait."""
    try:
        import msvcrt  # Windows console non-blocking input
    except ImportError:
        if not bool(getattr(robot, "is_connected", True)):
            recover_robot_connection(robot, env, real_cfg, "disconnected before operator prompt")
        msg = input(prompt)
        if not bool(getattr(robot, "is_connected", True)):
            recover_robot_connection(robot, env, real_cfg, "disconnected after operator prompt")
        return msg

    print(prompt, end="", flush=True)
    buf: list[str] = []
    while True:
        if not bool(getattr(robot, "is_connected", True)):
            print("\n[connection] lost while waiting for operator; reconnecting...")
            recover_robot_connection(robot, env, real_cfg, "heartbeat disconnected while waiting")
            buf.clear()
            print(prompt, end="", flush=True)

        if msvcrt.kbhit():
            ch = msvcrt.getwch()
            if ch in ("\r", "\n"):
                print()
                return "".join(buf)
            if ch == "\x03":
                raise KeyboardInterrupt
            if ch == "\b":
                if buf:
                    buf.pop()
                    print("\b \b", end="", flush=True)
                continue
            if ch in ("\x00", "\xe0"):
                if msvcrt.kbhit():
                    msvcrt.getwch()
                continue
            buf.append(ch)
            print(ch, end="", flush=True)
        time.sleep(0.1)


def main():
    args = parse_args()
    real_cfg = RealRobotConfig(
        height_source=args.height_source,
        phase=args.phase,
        gentle_episodes=args.gentle_episodes,
        gentle_advance_min_episodes=args.gentle_episodes,
        max_wait_z_mm=args.max_wait_z,
        camera_device=args.camera_device,
        audio_device=args.audio_device,
        release_guard_height_above_floor_mm=args.release_guard_height,
        release_guard_min_steps=args.release_guard_min_steps,
        auto_release_height_above_floor_mm=args.auto_release_height,
        auto_release_low_hold_steps=args.auto_release_low_hold_steps,
        handoff_descent_speed_pct=args.handoff_descent_speed,
        lock_tilt_during_gentle=args.lock_gentle_tilt,
        reset_gentle_cem_on_start=not args.keep_gentle_cem_state,
    ).load_positions()
    if args.min_place_z is not None:
        real_cfg.min_safe_place_z_mm = float(args.min_place_z)
        real_cfg.table_top_z_mm = float(args.min_place_z)
    if args.pick_z is not None:
        pick_pose = list(real_cfg.pick_pose)
        pick_pose[2] = float(args.pick_z)
        real_cfg.pick_pose = tuple(pick_pose)
    if args.ip:
        real_cfg.robot_ip = args.ip

    # Warn loudly if the safety floor was never calibrated.
    if real_cfg.min_safe_place_z_mm is None:
        print("[WARN] --min-place-z not set; using fallback floor = "
              f"{real_cfg.z_floor_mm:.1f}mm (table_top+10). "
              "Provide --min-place-z <mm> or calibrate positions.json before enabling motion.")
    print(f"[geom] floor(min_safe_place)={real_cfg.z_floor_mm:.1f}  "
          f"handoff={real_cfg.z_handoff_mm:.1f}  wait/lift={real_cfg.z_lift_mm:.1f}  "
          f"(cap={real_cfg.max_wait_z_mm:.0f})")
    print(f"[pose] pick_z={float(real_cfg.pick_pose[2]):.3f} "
          f"min_place_z={float(real_cfg.z_floor_mm):.3f} "
          f"handoff_z={float(real_cfg.z_handoff_mm):.3f} "
          f"wait_z={float(real_cfg.z_lift_mm):.3f}")

    # load checkpoint task/sac cfg so reward + obs behave exactly as in sim
    ckpt_path = args.ckpt or real_cfg.checkpoint_path
    head = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    task_cfg = build_task_cfg(real_cfg, head.get("task_cfg"))
    sac_cfg = build_sac_cfg(real_cfg, head.get("sac_cfg"))
    del head

    agent = RealSACAgent(task_cfg, sac_cfg)
    base_ep = agent.load(ckpt_path)
    gentle_cem_rebased = False
    if real_cfg.phase == "gentle" and real_cfg.reset_gentle_cem_on_start:
        agent.gentle_cem.reset()
        agent.frozen_height_bias[:] = 0.0
        print("[cem] reset checkpoint gentle CEM state for real exploration")
    elif real_cfg.phase == "gentle":
        gentle_cem_rebased = rebase_gentle_cem_sim_prior_for_real(real_cfg, agent)
        best_residual = getattr(agent.gentle_cem, "best_residual", None)
        best_step = getattr(agent.gentle_cem, "best_release_step", None)
        best_score = getattr(agent.gentle_cem, "best_score", None)
        print("[cem] keeping checkpoint gentle CEM state "
              f"rebased_sim_prior={gentle_cem_rebased} "
              f"best_residual={None if best_residual is None else best_residual.tolist()} "
              f"best_step={best_step} best_score={best_score}")
    agent.set_phase(real_cfg.phase)
    if real_cfg.phase == "flat":
        configure_flat_gate_assist(real_cfg, agent)
        if float(real_cfg.auto_release_height_above_floor_mm) <= 0.0:
            real_cfg.auto_release_height_above_floor_mm = float(real_cfg.flat_auto_release_height_above_floor_mm)
            real_cfg.auto_release_low_hold_steps = int(real_cfg.flat_auto_release_low_hold_steps)
    print(f"[load] base policy ep={base_ep} from {ckpt_path}")
    print(f"[cfg] phase={real_cfg.phase} height_source={real_cfg.height_source} "
          f"flat_refine_frozen={agent.flat_refine_frozen} device={agent.__class__.__module__}")
    if real_cfg.phase == "flat":
        print(f"[cfg] flat gate_assist_until_step={real_cfg.real_flat_gate_assist_until_step}")
    print(f"[audio] real gentle pass <= {real_cfg.real_gentle_pass_dbfs:.1f} dBFS  "
          f"anchors: gentle={task_cfg.audio_gentle_db:.2f} hard={task_cfg.audio_hard_db:.2f}  "
          f"cem_quiet={sac_cfg.audio_best_max_impact_db:.1f}")
    print(f"[guard] release allowed at height <= {real_cfg.release_guard_height_above_floor_mm:.1f}mm"
          f" above floor; min_steps={int(real_cfg.release_guard_min_steps)}")
    print(f"[safety] auto_release_height={real_cfg.auto_release_height_above_floor_mm:.1f}mm "
          f"hold_steps={int(real_cfg.auto_release_low_hold_steps)} "
          f"lock_tilt_during_gentle={bool(real_cfg.lock_tilt_during_gentle)}")
    handoff_speed = (
        int(real_cfg.handoff_descent_speed_pct)
        if real_cfg.handoff_descent_speed_pct is not None
        else max(1, int(real_cfg.approach_speed_pct))
    )
    print(f"[motion] approach_speed={int(real_cfg.approach_speed_pct)} "
          f"handoff_descent_speed={handoff_speed}")

    obs_builder = RealObservationBuilder(task_cfg)
    session = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(real_cfg.out_root) / session
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    log_path = out_dir / "train_log.jsonl"
    console_log_path = out_dir / "console.log"
    console_log_file = console_log_path.open("a", encoding="utf-8", buffering=1)
    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    sys.stdout = TeeWriter(orig_stdout, console_log_file)
    sys.stderr = TeeWriter(orig_stderr, console_log_file)
    print(f"[io] session -> {out_dir}")
    print(f"[io] console log -> {console_log_path}")
    run_cfg_path = out_dir / "run_config.json"
    run_cfg = {
        "args": vars(args),
        "real_cfg": dict(real_cfg.__dict__),
        "task_cfg": task_cfg.to_dict() if hasattr(task_cfg, "to_dict") else dict(getattr(task_cfg, "__dict__", {})),
        "sac_cfg": sac_cfg.to_dict() if hasattr(sac_cfg, "to_dict") else dict(getattr(sac_cfg, "__dict__", {})),
        "real_only_sac_cfg": {
            "gentle_cem_gate_apply_mode": getattr(sac_cfg, "gentle_cem_gate_apply_mode", None),
            "gentle_cem_initial_mean_dz": getattr(sac_cfg, "gentle_cem_initial_mean_dz", None),
            "gentle_cem_initial_mean_gate": getattr(sac_cfg, "gentle_cem_initial_mean_gate", None),
            "gentle_cem_bootstrap_episodes": getattr(sac_cfg, "gentle_cem_bootstrap_episodes", None),
            "gentle_cem_bootstrap_dz_min": getattr(sac_cfg, "gentle_cem_bootstrap_dz_min", None),
            "gentle_cem_bootstrap_dz_max": getattr(sac_cfg, "gentle_cem_bootstrap_dz_max", None),
            "gentle_cem_bootstrap_gate_min": getattr(sac_cfg, "gentle_cem_bootstrap_gate_min", None),
            "gentle_cem_bootstrap_gate_max": getattr(sac_cfg, "gentle_cem_bootstrap_gate_max", None),
            "gentle_cem_pre_gentle_global_dz_min": getattr(sac_cfg, "gentle_cem_pre_gentle_global_dz_min", None),
            "gentle_cem_pre_gentle_global_dz_max": getattr(sac_cfg, "gentle_cem_pre_gentle_global_dz_max", None),
            "gentle_cem_loud_best_max_dz_relax": getattr(sac_cfg, "gentle_cem_loud_best_max_dz_relax", None),
            "gentle_cem_rebased_sim_prior": bool(gentle_cem_rebased),
            "gentle_cem_rebase_sim_prior": getattr(real_cfg, "real_gentle_cem_rebase_sim_prior", None),
            "gentle_cem_rebase_if_best_below_dbfs": getattr(real_cfg, "real_gentle_cem_rebase_if_best_below_dbfs", None),
            "gentle_cem_use_action_bias_for_gentle_best": getattr(
                sac_cfg, "gentle_cem_use_action_bias_for_gentle_best", None
            ),
            "gentle_deterministic_during_cem": getattr(real_cfg, "real_gentle_deterministic_during_cem", None),
            "gentle_freeze_sac_until_best": getattr(real_cfg, "real_gentle_freeze_sac_until_best", None),
            "gentle_deterministic_after_best": getattr(real_cfg, "real_gentle_deterministic_after_best", None),
            "flat_deterministic_cem": getattr(real_cfg, "real_flat_deterministic_cem", None),
            "flat_cem_enable": getattr(sac_cfg, "cem_refine_enable", None),
            "flat_cem_tune_height": getattr(sac_cfg, "flat_cem_tune_height", None),
            "flat_cem_height_trim_step_budget": getattr(real_cfg, "real_flat_cem_height_trim_step_budget", None),
            "flat_cem_height_trim_up_mm": getattr(real_cfg, "real_flat_cem_height_trim_up_mm", None),
            "flat_cem_height_trim_down_mm": getattr(real_cfg, "real_flat_cem_height_trim_down_mm", None),
            "flat_cem_height_trim_min_action": getattr(sac_cfg, "flat_cem_height_trim_min_action", None),
            "flat_cem_height_trim_max_action": getattr(sac_cfg, "flat_cem_height_trim_max_action", None),
            "flat_cem_initial_lift": getattr(real_cfg, "real_flat_cem_initial_lift", None),
            "flat_cem_unlock_lift_after_gentle": getattr(real_cfg, "real_flat_cem_unlock_lift_after_gentle", None),
            "flat_cem_height_trim_initial_bias": getattr(real_cfg, "real_flat_cem_height_trim_initial_bias", None),
            "flat_cem_tilt_trim_min_action": getattr(sac_cfg, "flat_cem_tilt_trim_min_action", None),
            "flat_cem_tilt_trim_max_action": getattr(sac_cfg, "flat_cem_tilt_trim_max_action", None),
            "cem_refine_init_std": getattr(sac_cfg, "cem_refine_init_std", None),
            "cem_refine_min_std": getattr(sac_cfg, "cem_refine_min_std", None),
            "cem_refine_max_std": getattr(sac_cfg, "cem_refine_max_std", None),
            "flat_height_bias_scale": getattr(sac_cfg, "flat_height_bias_scale", None),
            "flat_height_bias_lift_action": getattr(sac_cfg, "flat_height_bias_lift_action", None),
            "flat_height_bias_min_action": getattr(sac_cfg, "flat_height_bias_min_action", None),
            "flat_height_bias_max_action": getattr(sac_cfg, "flat_height_bias_max_action", None),
        },
    }
    run_cfg_path.write_text(json.dumps(run_cfg, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"[io] run config -> {run_cfg_path}")

    phase = real_cfg.phase
    real_cfg.phase = phase
    # phase-specific audio EVENT-DETECTION cfgs (gentle=sensitive, flat=dedup/clean)
    detect_cfg = {p: apply_phase_detection(task_cfg, real_cfg, p) for p in ("gentle", "flat")}
    successes: list[int] = []

    try:
        with DobotController(real_cfg.robot_ip) as robot, \
                CameraRecorder(device=real_cfg.camera_device) as camera, \
                AudioRecorder(device=real_cfg.audio_device,
                              samplerate=real_cfg.audio_samplerate,
                              channels=real_cfg.audio_channels) as mic:
            robot.init_robot(speed=real_cfg.approach_speed_pct, use_gripper=real_cfg.use_gripper)
            env = RealPlaceEnv(robot, camera, mic, real_cfg, task_cfg, obs_builder)

            # Move to the wait pose above the placement column before first grasp.
            print(f"[init] moving to wait pose (z={real_cfg.z_lift_mm:.1f}mm)")
            env.go_to_wait()
    
            ep = 0
            consecutive_errors = 0
            recent_gate_events: list[dict] = []  # track gentle pass + impact_db for quality gate
            recent_flat_events: list[dict] = []  # track flat+gentle reproduction in flat phase
            try:
                while ep < args.episodes:
                    # Check quality-gated auto-advance
                    if phase == "gentle" and real_cfg.auto_advance_to_flat and ep >= real_cfg.gentle_advance_min_episodes:
                        advance_stats = _gentle_advance_stats(recent_gate_events, agent, real_cfg)
                        if advance_stats["ready"]:
                            recent_stats = advance_stats["recent"]
                            elite_stats = advance_stats["elite"]
                            phase = "flat"
                            real_cfg.phase = phase
                            agent.set_phase("flat")
                            configure_flat_gate_assist(real_cfg, agent)
                            print(f"[curriculum] ep {ep}: advancing gentle -> flat "
                                  f"reason={advance_stats['reason']} "
                                  f"recent={recent_stats['count']}/{recent_stats['total']} "
                                  f"(need {recent_stats['need']}) "
                                  f"cem_elite={elite_stats['count']}/{elite_stats['total']} "
                                  f"(need {elite_stats['need']}, best_gentle={elite_stats['best_gentle']}); "
                                  f"diagnostics: quiet_rate={recent_stats['quiet_rate']:.2f})")
                            print(f"[curriculum] flat frozen_dims={agent.flat_refine_frozen_dims} "
                                  f"train_dims={agent.flat_refine_train_dims} "
                                  f"frozen_height_bias={agent.frozen_height_bias.tolist()} "
                                  f"frozen_height_dz_override={agent.frozen_height_dz_override} "
                                  f"gate_assist_until_step={real_cfg.real_flat_gate_assist_until_step} "
                                  f"height_trim_action=[{real_cfg.real_flat_cem_height_trim_min_action:+.4f}, "
                                  f"{real_cfg.real_flat_cem_height_trim_max_action:+.4f}]")
    
                    # human-in-the-loop: robot is waiting above the column;
                    # operator places an object on the stand below it, then presses Enter
                    msg = operator_input_with_connection_recovery(
                        f"\n[ep {ep+1}/{args.episodes} | phase={phase}] "
                        f"robot waiting at z={real_cfg.z_lift_mm:.1f}mm. "
                        "Place the object on the stand, then Enter (q=quit): ",
                        robot,
                        env,
                        real_cfg,
                    )
                    if msg.strip().lower() == "q":
                        break
    
                    ep_dir = out_dir / f"ep{ep:04d}"
                    ep_dir.mkdir(exist_ok=True)
    
                    # --- CEM residual sampling (per-phase, before rollout) ---
                    cem_residual: np.ndarray | None = None
                    gentle_cem_residual: np.ndarray | None = None
                    flat_baseline_probe = False
                    flat_pre_flat_probe = False
                    flat_pre_flat_probe_index = None
                    flat_pre_flat_probe_tilt_center = None
                    if phase == "flat" and agent.cem_refiner.active:
                        paper_mode = bool(getattr(agent.task_cfg, "paper_g2s_curriculum", False))
                        seed_baseline = bool(getattr(real_cfg, "real_flat_cem_seed_baseline_first", True))
                        baseline_seeded = bool(getattr(agent.cem_refiner, "flat_baseline_seeded", False))
                        empty_flat_search = (
                            getattr(agent.cem_refiner, "best_residual", None) is None
                            and len(getattr(agent.cem_refiner, "history", [])) == 0
                            and len(getattr(agent.cem_refiner, "archive", [])) == 0
                        )
                        if seed_baseline and not baseline_seeded and empty_flat_search:
                            cem_residual = np.zeros(agent.cem_refiner.action_dim, dtype=np.float32)
                            agent.cem_refiner.pending[int(ep)] = cem_residual.copy()
                            agent.cem_refiner.flat_baseline_seeded = True
                            flat_baseline_probe = True
                        else:
                            best_events = getattr(agent.cem_refiner, "best_event_count", None)
                            no_flat_best = best_events is None or int(best_events) > 1
                            probe_n = max(0, int(getattr(real_cfg, "real_flat_cem_pre_flat_probe_episodes", 0)))
                            probe_count = int(getattr(agent.cem_refiner, "flat_pre_flat_probe_count", 0))
                            if not paper_mode and no_flat_best and probe_count < probe_n:
                                dz_lo = float(real_cfg.real_flat_cem_height_trim_min_action)
                                dz_hi = float(
                                    getattr(
                                        real_cfg,
                                        "real_flat_cem_pre_flat_probe_height_max_action",
                                        -0.03,
                                    )
                                )
                                dz_hi = min(0.0, dz_hi, float(real_cfg.real_flat_cem_height_trim_max_action))
                                if dz_lo > dz_hi:
                                    dz_lo, dz_hi = dz_hi, dz_lo
                                tilt_lo = float(getattr(real_cfg, "real_flat_cem_pre_flat_probe_tilt_min_action", -0.28))
                                tilt_hi = float(getattr(real_cfg, "real_flat_cem_pre_flat_probe_tilt_max_action", -0.10))
                                tilt_lo, tilt_hi = sorted((tilt_lo, tilt_hi))
                                tilt_lo = max(float(real_cfg.real_flat_cem_tilt_trim_min_action), min(0.0, tilt_lo))
                                tilt_hi = max(tilt_lo, min(float(real_cfg.real_flat_cem_tilt_trim_max_action), tilt_hi))
                                if bool(getattr(real_cfg, "real_flat_cem_pre_flat_probe_anneal_tilt", True)):
                                    denom = max(1, probe_n - 1)
                                    progress = float(np.clip(probe_count / float(denom), 0.0, 1.0))
                                    tilt_center = float(tilt_lo + progress * (tilt_hi - tilt_lo))
                                    jitter_start = max(
                                        0.0,
                                        float(getattr(real_cfg, "real_flat_cem_pre_flat_probe_tilt_jitter_start_action", 0.030)),
                                    )
                                    jitter_end = max(
                                        0.0,
                                        float(getattr(real_cfg, "real_flat_cem_pre_flat_probe_tilt_jitter_end_action", 0.015)),
                                    )
                                    tilt_jitter = float(jitter_start + progress * (jitter_end - jitter_start))
                                    tilt_sample = float(np.random.normal(tilt_center, max(1e-6, tilt_jitter)))
                                    flat_pre_flat_probe_tilt_center = tilt_center
                                else:
                                    tilt_sample = float(np.random.uniform(tilt_lo, tilt_hi))
                                cem_residual = np.asarray(
                                    [
                                        np.random.uniform(dz_lo, dz_hi),
                                        np.clip(tilt_sample, tilt_lo, tilt_hi),
                                    ],
                                    dtype=np.float32,
                                )
                                agent.cem_refiner.pending[int(ep)] = cem_residual.copy()
                                agent.cem_refiner.flat_pre_flat_probe_count = probe_count + 1
                                flat_pre_flat_probe_index = probe_count
                                flat_pre_flat_probe = True
                            else:
                                sampled = agent.cem_refiner.sample_for_episodes([ep])
                                cem_residual = sampled.get(ep) if sampled else None
                        best_residual = getattr(agent.gentle_cem, "best_residual", None)
                        best_action_bias = getattr(agent.gentle_cem, "best_action_bias", None)
                        gentle_bias_source = best_action_bias if best_action_bias is not None else best_residual
                        if bool(getattr(real_cfg, "real_flat_use_gentle_gate_assist", True)) and gentle_bias_source is not None:
                            gentle_cem_residual = np.asarray(gentle_bias_source, dtype=np.float32).reshape(2)
                        if (
                            not paper_mode
                            and cem_residual is not None
                            and bool(getattr(real_cfg, "real_flat_cem_tune_height", True))
                        ):
                            cem_residual = np.asarray(cem_residual, dtype=np.float32).copy()
                            cem_residual[0] = np.clip(
                                cem_residual[0],
                                float(real_cfg.real_flat_cem_height_trim_min_action),
                                float(real_cfg.real_flat_cem_height_trim_max_action),
                            )
                            cem_residual[1] = np.clip(
                                cem_residual[1],
                                float(real_cfg.real_flat_cem_tilt_trim_min_action),
                                float(real_cfg.real_flat_cem_tilt_trim_max_action),
                            )
                            agent.cem_refiner.pending[int(ep)] = cem_residual.copy()
                    elif phase == "gentle" and agent.gentle_cem.active:
                        sampled = agent.gentle_cem.sample_for_episodes([ep])
                        gentle_cem_residual = sampled.get(ep) if sampled else None
                        configure_gentle_best_release_step(real_cfg, agent)
                    rollout_deterministic, rollout_deterministic_reason = choose_rollout_determinism(
                        phase=phase,
                        cli_deterministic=bool(args.deterministic),
                        real_cfg=real_cfg,
                        agent=agent,
                    )
    
                    try:
                        trajectory, terminal_info = rollout_episode(
                            env, agent, deterministic=rollout_deterministic,
                            cem_residual=cem_residual,
                            gentle_cem_residual=gentle_cem_residual,
                        )
                    except KeyboardInterrupt:
                        raise
                    except ConnectionLostError as exc:
                        discard_active_recording(camera, mic)
                        recover_robot_connection(robot, env, real_cfg, exc)
                        consecutive_errors = 0
                        continue
                    except Exception as exc:  # hardware hiccup: recover, skip episode
                        print(f"[warn] episode error: {exc!r}; recovering")
                        env.abort()
                        consecutive_errors += 1
                        if consecutive_errors >= 5:
                            print("[abort] too many consecutive errors")
                            break
                        continue
                    consecutive_errors = 0
    
                    # save the real clips, then build the audio reward + fill-back
                    audio_path = str(ep_dir / "audio.wav")
                    video_path = str(ep_dir / "video.mp4") if real_cfg.save_video else None
                    audio_array = env.save_clips(terminal_info, audio_path, video_path)
                    rebuilt, gate_level, terminal_reward, audio_summary = compute_audio_reward(
                        trajectory, terminal_info, audio_path, audio_array, real_cfg, task_cfg,
                        detect_cfg=detect_cfg[phase],
                    )
                    impact_for_gentle = audio_summary.get("impact_db")
                    gate_fail_for_episode = rebuilt[-1]["info"].get("gate_fail_reason") if rebuilt else None
                    contact_valid_for_gentle = _is_contact_valid_for_gentle(gate_fail_for_episode, real_cfg)
                    released_ok = bool(terminal_info.get("released", False))
                    gentle_audio_ok = bool(
                        released_ok
                        and contact_valid_for_gentle
                        and audio_summary.get("gentle", False)
                    )
                    flat_audio_ok = bool(audio_summary.get("flat", False))
                    flat_gentle_ok = bool(phase == "flat" and released_ok and gentle_audio_ok and flat_audio_ok)
                    flat_height_lift_unlocked = False
                    if phase == "flat":
                        flat_height_lift_unlocked = maybe_unlock_flat_height_lift(real_cfg, agent, gentle_audio_ok)
                        if flat_height_lift_unlocked:
                            print("[flat CEM] unlocked upward height trim after a gentle flat-phase sample")
    
                    success = bool(
                        audio_summary.get("gentle", False)
                        and audio_summary.get("stable", False)
                    ) if bool(getattr(task_cfg, "use_paper_audio_reward", True)) else gate_level >= 4
                    successes.append(int(success))
                    agent.replay.add_trajectory(rebuilt, success=success)
                    agent.ep_rewards.append(terminal_reward)
                    agent.successes.append(float(success))
    
                    # Track per-episode gate result for quality-gated auto-advance
                    recent_gate_events.append({
                        "gentle": bool(gentle_audio_ok if phase == "gentle" else audio_summary.get("gentle", gate_level >= 3)),
                        "impact_db": audio_summary.get("impact_db"),
                        "gate_level": int(gate_level),
                        "gate_fail_reason": gate_fail_for_episode,
                        "released": bool(released_ok),
                        "advance_valid": bool(contact_valid_for_gentle),
                    })
                    if phase == "flat":
                        recent_flat_events.append({
                            "flat_gentle": bool(flat_gentle_ok),
                            "gentle": bool(gentle_audio_ok),
                            "flat": bool(flat_audio_ok),
                            "impact_db": audio_summary.get("impact_db"),
                            "gate_level": int(gate_level),
                            "released": bool(released_ok),
                        })
    
                    # --- CEM update from audio result ---
                    cem_payload = {
                        **audio_summary,
                        "released": bool(terminal_info.get("released", False)),
                        "gate_level": int(gate_level),
                        "gate_fail_reason": rebuilt[-1]["info"].get("gate_fail_reason") if rebuilt else None,
                        "gentle": bool(gentle_audio_ok if phase == "gentle" else audio_summary.get("gentle", False)),
                        "flat": bool(flat_audio_ok),
                        "stable": bool(audio_summary.get("stable", False)),
                        "terminal_reward": float(terminal_reward),
                        "release_step": int(terminal_info.get("step_count", 0)),
                        "action_bias": rollout_action_bias_mean(trajectory),
                        "action_mean": rollout_action_mean(trajectory),
                    }
                    cem_update = None
                    if phase == "gentle" and gentle_cem_residual is not None:
                        cem_update = agent.gentle_cem.update_from_audio_result(ep, cem_payload)
                    elif phase == "flat" and cem_residual is not None:
                        if flat_baseline_probe:
                            agent.cem_refiner.pending.pop(int(ep), None)
                            cem_update = {
                                "cem_ignored": True,
                                "cem_ignore_reason": "baseline_probe",
                                "cem_updated": False,
                                "cem_jumped_to_best": False,
                                "cem_archive_size": int(len(agent.cem_refiner.archive)),
                                "cem_best_flat_score": agent.cem_refiner.best_score_value(),
                                "cem_best_event_count": agent.cem_refiner.best_event_count,
                            }
                        else:
                            cem_update = agent.cem_refiner.update_from_audio_result(ep, cem_payload)
    
                    # Paper SAC updates. Optional CEM-lock variants can
                    # freeze the actor, but all are disabled in the paper route.
                    update_stats = None
                    skip_sac_update_reason = None
                    if (
                        phase == "gentle"
                        and bool(getattr(real_cfg, "real_gentle_freeze_sac_until_best", False))
                        and bool(getattr(agent.gentle_cem, "active", False))
                        and not bool(getattr(agent.gentle_cem, "best_gentle", False))
                    ):
                        skip_sac_update_reason = "gentle_cem_searching"
                    elif (
                        phase == "gentle"
                        and bool(getattr(real_cfg, "real_gentle_freeze_sac_after_best", False))
                        and bool(getattr(agent.gentle_cem, "best_gentle", False))
                    ):
                        skip_sac_update_reason = "gentle_cem_best_locked"
                    elif (
                        phase == "flat"
                        and bool(getattr(real_cfg, "real_flat_freeze_sac_during_cem", False))
                        and bool(getattr(agent.cem_refiner, "active", False))
                    ):
                        skip_sac_update_reason = "flat_cem_active"
                    if skip_sac_update_reason is None and len(agent.replay) >= real_cfg.min_buffer_before_update:
                        for _ in range(int(sac_cfg.updates_per_episode)):
                            update_stats = agent.update() or update_stats
    
                    # return to the wait pose for the next object
                    env.retreat_to_wait()
    
                    # ---- per-episode debug display (rich, for tuning) ----
                    recent = successes[-20:]
                    gate_name = rebuilt[-1]["info"].get("gate_name", "?") if rebuilt else "?"
                    gate_fail = rebuilt[-1]["info"].get("gate_fail_reason") if rebuilt else None
                    raw_ev = audio_summary.get("event_count")
                    eff_ev = audio_summary.get("effective_audio_event_count", raw_ev)
                    impact_db = audio_summary.get("impact_db", float("nan"))
                    tail_db = audio_summary.get("tail_db", float("nan"))
                    loud_score = audio_summary.get("loudness_score", float("nan"))
                    gentle_score = audio_summary.get("gentle_score", audio_summary.get("gentleness_score", float("nan")))
                    flat_score = audio_summary.get("flat_audio_score", float("nan"))
                    quiet_zero_event = bool(audio_summary.get("quiet_zero_event_success", False))
                    drop_mm = terminal_info.get("audio_collision", {}).get("drop_height_mm")
                    rel_t = terminal_info.get("release_t_sec")
                    guard_blocks = int(terminal_info.get("release_guard_block_count", 0))
                    raw_release_attempts = int(terminal_info.get("raw_release_attempt_count", 0))
                    auto_release_count = int(terminal_info.get("auto_release_count", 0))
                    cem_low_release_count = int(terminal_info.get("cem_low_height_release_count", 0))
                    cem_gate_delay_count = int(terminal_info.get("cem_gate_delay_count", 0))
                    cem_release_failsafe_count = int(terminal_info.get("cem_release_failsafe_count", 0))
                    gentle_best_release_after_step = terminal_info.get("gentle_best_release_after_step")
                    low_hold_steps = int(terminal_info.get("low_height_hold_steps", 0))
                    min_height_mm = terminal_info.get("min_height_above_floor_mm")
                    release_rx_deg = terminal_info.get("release_rx_deg")
                    release_ry_deg = terminal_info.get("release_ry_deg")
                    release_rx_delta_deg = terminal_info.get("release_rx_delta_deg")
                    release_ry_delta_deg = terminal_info.get("release_ry_delta_deg")
                    release_tool_tilt_deg = terminal_info.get("release_tool_tilt_deg")
                    step_count = int(terminal_info.get("step_count", 0))
                    terminal_raw_action = terminal_info.get("raw_action")
                    terminal_effective_action = terminal_info.get("effective_action")
                    terminal_actor_action_no_cem = terminal_info.get("actor_det_action_no_cem")
                    raw_gate = None
                    effective_gate = None
                    actor_gate_no_cem = None
                    raw_dz = None
                    effective_dz = None
                    actor_dz_no_cem = None
                    try:
                        raw_gate = float(np.asarray(terminal_raw_action, dtype=np.float32).reshape(-1)[3])
                    except (TypeError, ValueError, IndexError):
                        pass
                    try:
                        effective_gate = float(np.asarray(terminal_effective_action, dtype=np.float32).reshape(-1)[3])
                    except (TypeError, ValueError, IndexError):
                        pass
                    try:
                        actor_gate_no_cem = float(np.asarray(terminal_actor_action_no_cem, dtype=np.float32).reshape(-1)[3])
                    except (TypeError, ValueError, IndexError):
                        pass
                    try:
                        raw_dz = float(np.asarray(terminal_raw_action, dtype=np.float32).reshape(-1)[0])
                    except (TypeError, ValueError, IndexError):
                        pass
                    try:
                        effective_dz = float(np.asarray(terminal_effective_action, dtype=np.float32).reshape(-1)[0])
                    except (TypeError, ValueError, IndexError):
                        pass
                    try:
                        actor_dz_no_cem = float(np.asarray(terminal_actor_action_no_cem, dtype=np.float32).reshape(-1)[0])
                    except (TypeError, ValueError, IndexError):
                        pass
                    applied = gentle_cem_residual if phase == "gentle" else cem_residual
                    applied_s = (
                        "[" + ", ".join(f"{float(v):.3f}" for v in np.asarray(applied).reshape(-1)) + "]"
                        if applied is not None
                        else "none"
                    )
                    cem_diag = None
                    if phase == "gentle":
                        cem_diag = {
                            "mean": agent.gentle_cem.mean.tolist(),
                            "std": agent.gentle_cem.std.tolist(),
                            "best_release_step": agent.gentle_cem.best_release_step,
                            "best_score": float(agent.gentle_cem.best_score),
                            "best_residual": (
                                None if agent.gentle_cem.best_residual is None
                                else agent.gentle_cem.best_residual.tolist()
                            ),
                            "best_action_bias": (
                                None if getattr(agent.gentle_cem, "best_action_bias", None) is None
                                else agent.gentle_cem.best_action_bias.tolist()
                            ),
                            "best_action_mean": (
                                None if getattr(agent.gentle_cem, "best_action_mean", None) is None
                                else agent.gentle_cem.best_action_mean.tolist()
                            ),
                        }
                    if cem_update:
                        if cem_update.get("cem_ignored"):
                            cem_status = f"ignored:{cem_update.get('cem_ignore_reason')}"
                        elif cem_update.get("cem_updated"):
                            cem_status = "updated"
                        elif cem_update.get("cem_jumped"):
                            cem_status = "jumped"
                        elif cem_update.get("cem_locked"):
                            cem_status = "locked"
                        else:
                            cem_status = "accepted"
                    else:
                        cem_status = "inactive"
    
                    print(f"\n{'='*64}")
                    print(f"  EP {ep:04d}  phase={phase}  {'[SUCCESS]' if success else ''}")
                    print(f"{'-'*64}")
                    print(f"  gate        : {gate_level} ({gate_name})"
                          + (f"  fail={gate_fail}" if gate_fail else ""))
                    print(f"  reward      : {terminal_reward:+.3f}")
                    print(f"  audio events: raw={raw_ev}  effective={eff_ev}"
                          + ("  [quiet 0-event -> success]" if quiet_zero_event
                             else ("  [single crisp impact]" if eff_ev == 1 else "  [multi-impact / rocking]")))
                    print(f"  loudness    : impact_db={impact_db:.1f}  tail_db={tail_db:.1f}  "
                          f"loud_score={loud_score:.2f}")
                    print(f"  gentle/flat : gentle_audio_ok={bool(gentle_audio_ok)}  "
                          f"flat_audio_ok={bool(flat_audio_ok)}  flat_gentle_ok={bool(flat_gentle_ok)}  "
                          f"gentle_score={gentle_score:.2f}  flat_audio_score={flat_score:.3f}")
                    print(f"  release     : t={rel_t:.2f}s  drop_height={drop_mm}mm" if rel_t is not None
                          else f"  release     : (timeout, no release)")
                    print(f"  descent     : steps={step_count} min_height={min_height_mm}mm "
                          f"dz(actor/raw/eff)={actor_dz_no_cem}/{raw_dz}/{effective_dz} "
                          f"gate(actor/raw/eff)={actor_gate_no_cem}/{raw_gate}/{effective_gate}")
                    print(f"  tool pose   : rx={release_rx_deg} ry={release_ry_deg} "
                          f"d_rx={release_rx_delta_deg} d_ry={release_ry_delta_deg} "
                          f"tilt={release_tool_tilt_deg}")
                    print(f"  guard       : raw_release_attempts={raw_release_attempts} "
                          f"blocked_release_steps={guard_blocks} "
                          f"auto_release={auto_release_count} "
                          f"cem_low_release={cem_low_release_count} "
                          f"cem_gate_delay={cem_gate_delay_count} "
                          f"cem_failsafe={cem_release_failsafe_count} "
                          f"gentle_best_step={gentle_best_release_after_step} "
                          f"low_hold={low_hold_steps}")
                    cem_label = "height_trim, ry_tilt" if phase == "flat" and bool(getattr(real_cfg, "real_flat_cem_tune_height", True)) else "applied"
                    print(f"  CEM         : {cem_label}={applied_s}  {cem_status}")
                    print(f"  policy      : rollout={'deterministic' if rollout_deterministic else 'stochastic'} "
                          f"({rollout_deterministic_reason})")
                    if phase == "gentle":
                        cm = cem_diag["mean"] if cem_diag else [float("nan"), float("nan")]
                        cs = cem_diag["std"] if cem_diag else [float("nan"), float("nan")]
                        print(f"  gentle CEM  : mean=[{cm[0]:+.3f}, {cm[1]:+.3f}] "
                              f"std=[{cs[0]:.3f}, {cs[1]:.3f}] "
                              f"best_step={cem_diag['best_release_step'] if cem_diag else None} "
                              f"best_score={cem_diag['best_score'] if cem_diag else None}")
                        advance_stats = _gentle_advance_stats(recent_gate_events, agent, real_cfg)
                        recent_stats = advance_stats["recent"]
                        elite_stats = advance_stats["elite"]
                        print(f"  -> flat gate : recent={recent_stats['count']}/{recent_stats['total']} "
                              f"(need {recent_stats['need']})  "
                              f"cem_elite={elite_stats['count']}/{elite_stats['total']} "
                              f"(need {elite_stats['need']}, best_gentle={elite_stats['best_gentle']}); "
                              f"diagnostics: quiet_rate={recent_stats['quiet_rate']:.2f}")
                    else:
                        flat_best = agent.cem_refiner.best_score_value() if hasattr(agent.cem_refiner, "best_score_value") else None
                        flat_release_steps = max(
                            1,
                            int(getattr(real_cfg, "real_flat_cem_height_trim_release_steps", 36) or 36),
                        )
                        flat_trim_mm_scale = float(real_cfg.max_delta_z_mm) * float(flat_release_steps)
                        print(f"  flat CEM    : best_flat_score={flat_best}")
                        print(f"  flat search : height_trim_action=[{real_cfg.real_flat_cem_height_trim_min_action:+.4f}, "
                              f"{real_cfg.real_flat_cem_height_trim_max_action:+.4f}] "
                              f"height_trim_mm=[{real_cfg.real_flat_cem_height_trim_min_action * flat_trim_mm_scale:+.1f}, "
                              f"{real_cfg.real_flat_cem_height_trim_max_action * flat_trim_mm_scale:+.1f}] "
                              f"ry_tilt_action=[{real_cfg.real_flat_cem_tilt_trim_min_action:+.3f}, "
                              f"{real_cfg.real_flat_cem_tilt_trim_max_action:+.3f}] "
                              f"lift_unlocked={real_cfg.real_flat_cem_height_trim_max_action > 0.0}")
                        w = int(real_cfg.gentle_advance_window)
                        r = recent_flat_events[-w:] if len(recent_flat_events) >= w else recent_flat_events
                        flat_gentle_count = sum(1 for x in r if x.get("flat_gentle"))
                        need_count = int(np.ceil(float(real_cfg.gentle_advance_gate_rate) * real_cfg.gentle_advance_window))
                        print(f"  -> success  : flat+gentle={flat_gentle_count}/{len(r)} "
                              f"(need {need_count}/{int(real_cfg.gentle_advance_window)})")
                    if update_stats:
                        print(f"  SAC update  : critic_loss={update_stats.get('critic_loss', 0):.3f} "
                              f"actor_loss={update_stats.get('actor_loss', 0):.3f} "
                              f"distill={update_stats.get('distill_loss', 0):.4f} "
                              f"alpha={update_stats.get('alpha', 0):.3f}")
                    elif skip_sac_update_reason:
                        print(f"  SAC update  : skipped ({skip_sac_update_reason})")
                    print(f"  progress    : buffer={len(agent.replay)}  succ@20={np.mean(recent):.2f}  "
                          f"updates={agent.total_updates}")
                    print(f"{'='*64}")
    
                    with log_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps({
                            "ep": ep, "phase": phase, "gate_level": gate_level,
                            "gate_name": gate_name, "gate_fail_reason": gate_fail,
                            "terminal_reward": terminal_reward,
                            "raw_event_count": raw_ev, "effective_event_count": eff_ev,
                            "quiet_zero_event_success": bool(quiet_zero_event),
                            "quiet_zero_event_original_event_count": audio_summary.get("quiet_zero_event_original_event_count"),
                            "impact_db": audio_summary.get("impact_db"),
                            "tail_db": audio_summary.get("tail_db"),
                            "loudness_score": audio_summary.get("loudness_score"),
                            "gentle_audio_ok": bool(gentle_audio_ok),
                            "contact_valid_for_gentle": bool(contact_valid_for_gentle),
                            "flat_audio_ok": bool(flat_audio_ok),
                            "flat_gentle_ok": bool(flat_gentle_ok),
                            "flat_height_lift_unlocked": bool(flat_height_lift_unlocked),
                            "flat_height_trim_min_action": float(real_cfg.real_flat_cem_height_trim_min_action),
                            "flat_height_trim_max_action": float(real_cfg.real_flat_cem_height_trim_max_action),
                            "flat_baseline_probe": bool(flat_baseline_probe),
                            "flat_pre_flat_probe": bool(flat_pre_flat_probe),
                            "flat_pre_flat_probe_index": flat_pre_flat_probe_index,
                            "flat_pre_flat_probe_tilt_center": flat_pre_flat_probe_tilt_center,
                            "rollout_deterministic": bool(rollout_deterministic),
                            "rollout_deterministic_reason": rollout_deterministic_reason,
                            "gentle_score": gentle_score, "flat_audio_score": flat_score,
                            "drop_height_mm": drop_mm,
                            "release_t_sec": rel_t,
                            "step_count": step_count,
                            "terminal_raw_dz": raw_dz,
                            "terminal_effective_dz": effective_dz,
                            "terminal_actor_dz_no_cem": actor_dz_no_cem,
                            "terminal_raw_gate": raw_gate,
                            "terminal_effective_gate": effective_gate,
                            "terminal_actor_gate_no_cem": actor_gate_no_cem,
                            "terminal_raw_action": (
                                np.asarray(terminal_raw_action, dtype=np.float32).reshape(-1).tolist()
                                if terminal_raw_action is not None else None
                            ),
                            "terminal_effective_action": (
                                np.asarray(terminal_effective_action, dtype=np.float32).reshape(-1).tolist()
                                if terminal_effective_action is not None else None
                            ),
                            "terminal_actor_action_no_cem": (
                                np.asarray(terminal_actor_action_no_cem, dtype=np.float32).reshape(-1).tolist()
                                if terminal_actor_action_no_cem is not None else None
                            ),
                            "release_guard_block_count": guard_blocks,
                            "raw_release_attempt_count": raw_release_attempts,
                            "auto_release_count": auto_release_count,
                            "cem_low_height_release_count": cem_low_release_count,
                            "cem_gate_delay_count": cem_gate_delay_count,
                            "cem_release_failsafe_count": cem_release_failsafe_count,
                            "gentle_best_release_after_step": gentle_best_release_after_step,
                            "low_height_hold_steps": low_hold_steps,
                            "min_height_above_floor_mm": min_height_mm,
                            "release_rx_deg": release_rx_deg,
                            "release_ry_deg": release_ry_deg,
                            "release_rx_delta_deg": release_rx_delta_deg,
                            "release_ry_delta_deg": release_ry_delta_deg,
                            "release_tool_tilt_deg": release_tool_tilt_deg,
                            "cem_applied": applied.tolist() if applied is not None else None,
                            "flat_cem_applied": cem_residual.tolist() if cem_residual is not None else None,
                            "gentle_gate_assist_applied": (
                                gentle_cem_residual.tolist() if gentle_cem_residual is not None else None
                            ),
                            "cem_diag": cem_diag,
                            "gentle_advance_stats": (
                                _gentle_advance_stats(recent_gate_events, agent, real_cfg)
                                if phase == "gentle" else None
                            ),
                            "success": bool(success),
                            "update": update_stats,
                            "skip_sac_update_reason": skip_sac_update_reason,
                            "cem_update": {k: (v.tolist() if hasattr(v, "tolist") else v)
                                           for k, v in cem_update.items()} if cem_update else None,
                        }) + "\n")
    
                    training_complete = False
                    stop_window = int(real_cfg.adaptation_stop_window)
                    stop_count = int(real_cfg.adaptation_stop_count)
                    min_episodes = int(real_cfg.adaptation_min_episodes)
                    if ep + 1 >= min_episodes and len(successes) >= stop_window:
                        recent_outcomes = successes[-stop_window:]
                        success_count = int(sum(recent_outcomes))
                        failure_count = int(stop_window - success_count)
                        if success_count >= stop_count or failure_count >= stop_count:
                            outcome = "success" if success_count >= stop_count else "failure"
                            p = agent.save(
                                base_ep + ep + 1,
                                ckpt_dir / f"sac_real_adaptation_{outcome}.pt",
                            )
                            print(
                                f"  [adaptation-stop] {outcome}: "
                                f"{success_count} successes/{failure_count} failures in "
                                f"latest {stop_window}; checkpoint saved -> {p}"
                            )
                            training_complete = True
    
                    if (ep + 1) % real_cfg.checkpoint_every == 0:
                        p = agent.save(base_ep + ep + 1, ckpt_dir / f"sac_real_ep{ep+1}.pt")
                        print(f"  [ckpt] {p}")
                    ep += 1
                    if training_complete:
                        break
    
            except KeyboardInterrupt:
                print("\n[interrupt] stopping safely")
            except ConnectionLostError as exc:
                print(f"\n[connection lost] final recovery before shutdown: {exc!r}")
                try:
                    recover_robot_connection(robot, env, real_cfg, exc)
                except KeyboardInterrupt:
                    pass
            finally:
                try:
                    env.abort()
                except Exception:
                    pass
                agent.save(base_ep + ep, ckpt_dir / "sac_real_final.pt")
                print(f"[done] {ep} episodes; final checkpoint saved -> {ckpt_dir / 'sac_real_final.pt'}")
    finally:
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr
        console_log_file.close()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Real-robot SAC sim-to-real fine-tuning")
    p.add_argument("--episodes", type=int, default=120)
    p.add_argument("--phase", choices=["gentle", "flat"], default="gentle")
    p.add_argument("--gentle-episodes", type=int, default=20,
                   help="episodes in gentle phase before auto-advancing to flat")
    p.add_argument("--height-source", choices=["frozen_actor", "scripted"], default="frozen_actor")
    p.add_argument("--min-place-z", type=float, default=None,
                   help="MINIMUM SAFE PLACEMENT HEIGHT (absolute TCP Z in mm). The gripper "
                        "is hard-clamped to never descend below this, and it is the drop-height "
                        "datum (object rests on surface at this Z). REQUIRED for real runs.")
    p.add_argument("--pick-z", type=float, default=None,
                   help="override grasp TCP Z after loading positions.json")
    p.add_argument("--max-wait-z", type=float, default=600.0,
                   help="absolute ceiling for wait/lift Z in mm (your arm's safe reach, default 600)")
    p.add_argument("--camera-device", type=int, default=0,
                   help="OpenCV camera index for the placement camera (default 0)")
    p.add_argument("--audio-device", type=int, default=None,
                   help="sounddevice input index for the microphone (default None = system default)")
    p.add_argument("--release-guard-height", type=float, default=0.0,
                   help="optional debug guard: block release above this floor-relative height in mm (default 0=off)")
    p.add_argument("--release-guard-min-steps", type=int, default=0,
                   help="also block release before this many RL steps have executed (default 0)")
    p.add_argument("--auto-release-height", type=float, default=0.0,
                   help="optional debug fallback: force open after reaching this floor-relative height (default 0=off)")
    p.add_argument("--auto-release-low-hold-steps", type=int, default=1,
                   help="number of low-height RL steps before forced release (default 1)")
    p.add_argument("--handoff-descent-speed", type=int, default=None,
                   help="MovL speed for lift->12cm handoff descent; default is approach speed")
    p.add_argument("--lock-gentle-tilt", action=argparse.BooleanOptionalAction,
                   default=RealRobotConfig.lock_tilt_during_gentle,
                   help="freeze roll/pitch during gentle phase (default on; use --no-lock-gentle-tilt to ablate)")
    p.add_argument("--keep-gentle-cem-state", action=argparse.BooleanOptionalAction, default=True,
                   help="keep gentle CEM archive/best from checkpoint; use --no-keep-gentle-cem-state to reset")
    p.add_argument("--ckpt", type=str, default=None, help="override base checkpoint path")
    p.add_argument("--ip", type=str, default=None, help="override robot IP")
    p.add_argument("--deterministic", action="store_true",
                   help="evaluate deterministically (no exploration); use for validation runs")
    return p.parse_args()


if __name__ == "__main__":
    main()
