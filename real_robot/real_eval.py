"""Evaluate a real SAC/CEM checkpoint on the robot without learning.

Default behavior evaluates the flat phase deterministically and, when present,
applies the checkpoint's saved flat CEM best residual. This treats CEM state as
part of the learned checkpoint behavior while avoiding any new exploration.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import real_paths
from real_agent import RealSACAgent
from real_config import RealRobotConfig, apply_phase_detection, build_sac_cfg, build_task_cfg
from real_env import RealPlaceEnv
from real_obs import RealObservationBuilder
from real_train import (
    configure_flat_gate_assist,
    compute_audio_reward,
    discard_active_recording,
    operator_input_with_connection_recovery,
    recover_robot_connection,
    rollout_episode,
)

from audio_recorder import AudioRecorder
from camera_recorder import CameraRecorder
from dobot_controller import ConnectionLostError, DobotController


def _discard_hdcamera_clip(hd_camera) -> None:
    if hd_camera is None:
        return
    try:
        hd_camera.stop_clip()
    except Exception:
        pass


def _save_hdcamera_release_window(
    hd_camera,
    terminal_info: dict,
    env: RealPlaceEnv,
    path: str,
    *,
    pre_sec: float = 1.0,
    post_sec: float = 2.0,
) -> dict:
    frames, times = hd_camera.stop_clip()
    meta = {
        "path": path,
        "frames_total": int(len(frames)),
        "frames_saved": 0,
        "pre_release_sec": float(pre_sec),
        "post_release_sec": float(post_sec),
        "release_t_sec": terminal_info.get("release_t_sec"),
        "saved": False,
    }
    if not frames:
        return meta
    try:
        release_t = float(terminal_info.get("release_t_sec", 0.0))
        clip_start_perf = float(getattr(env, "clip_start_perf", 0.0))
        release_perf = clip_start_perf + release_t
        start_perf = release_perf - max(0.0, float(pre_sec))
        end_perf = release_perf + max(0.0, float(post_sec))
        selected = [
            idx for idx, ts in enumerate(times or [])
            if start_perf <= float(ts) <= end_perf
        ]
        if selected:
            frames = [frames[idx] for idx in selected]
            times = [times[idx] for idx in selected]
        hd_camera.save_clip(frames, path, times=times)
        meta["frames_saved"] = int(len(frames))
        meta["saved"] = True
        meta["window_start_t_sec"] = max(0.0, release_t - max(0.0, float(pre_sec)))
        meta["window_end_t_sec"] = release_t + max(0.0, float(post_sec))
    except Exception as exc:
        meta["error"] = repr(exc)
    return meta


def _checkpoint_run_real_cfg(ckpt_path: str | Path) -> dict:
    ckpt = Path(ckpt_path)
    candidates = []
    if ckpt.parent.name == "checkpoints":
        candidates.append(ckpt.parent.parent / "run_config.json")
    candidates.append(ckpt.parent / "run_config.json")
    for path in candidates:
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        real_cfg = data.get("real_cfg")
        if isinstance(real_cfg, dict):
            return real_cfg
    return {}


def _format_pose(pose: tuple | list) -> str:
    values = [float(x) for x in pose[:6]]
    return (
        f"({values[0]:.3f}, {values[1]:.3f}, {values[2]:.3f}, "
        f"{values[3]:.3f}, {values[4]:.3f}, {values[5]:.3f})"
    )


def _apply_pick_pose_override(real_cfg: RealRobotConfig, args: argparse.Namespace) -> str | None:
    if getattr(args, "pick_pose", None) is not None:
        real_cfg.pick_pose = tuple(float(x) for x in args.pick_pose[:6])
        return "pick_pose"
    if args.pick_z is not None:
        pick_pose = list(real_cfg.pick_pose)
        pick_pose[2] = float(args.pick_z)
        real_cfg.pick_pose = tuple(pick_pose)
        return "pick_z"
    return None


def _apply_grasp_wait_pose(real_cfg: RealRobotConfig, wait_pose: tuple | list) -> None:
    real_cfg.grasp_wait_pose = tuple(float(x) for x in wait_pose[:6])


def _pick_wait_pose(real_cfg: RealRobotConfig) -> tuple[float, float, float, float, float, float]:
    pick_pose = tuple(float(x) for x in real_cfg.pick_pose[:6])
    wait_z = float(getattr(real_cfg, "eval_lift_z_mm", real_cfg.z_lift_mm))
    wait_z = min(max(float(real_cfg.z_handoff_mm), wait_z), float(real_cfg.max_wait_z_mm))
    return (pick_pose[0], pick_pose[1], wait_z, pick_pose[3], pick_pose[4], pick_pose[5])


def _apply_wait_pose_override(real_cfg: RealRobotConfig, args: argparse.Namespace) -> str | None:
    if getattr(args, "wait_pose", None) is not None:
        _apply_grasp_wait_pose(real_cfg, args.wait_pose)
        return "wait_pose"
    return None


def _current_wait_pose(real_cfg: RealRobotConfig) -> tuple[float, float, float, float, float, float]:
    grasp_wait_pose = getattr(real_cfg, "grasp_wait_pose", None)
    if grasp_wait_pose is not None:
        return tuple(float(x) for x in grasp_wait_pose[:6])
    return _placement_wait_pose(real_cfg)


def _placement_wait_pose(real_cfg: RealRobotConfig) -> tuple[float, float, float, float, float, float]:
    start_pose = tuple(float(x) for x in real_cfg.start_pose[:6])
    wait_z = float(getattr(real_cfg, "eval_lift_z_mm", real_cfg.z_lift_mm))
    wait_z = min(max(float(real_cfg.z_handoff_mm), wait_z), float(real_cfg.max_wait_z_mm))
    return (start_pose[0], start_pose[1], wait_z, start_pose[3], start_pose[4], start_pose[5])


def _apply_checkpoint_replay_defaults(
    real_cfg: RealRobotConfig,
    saved_real_cfg: dict,
    args: argparse.Namespace,
) -> list[str]:
    if not saved_real_cfg:
        return []
    messages: list[str] = []
    if args.min_place_z is None:
        min_z = saved_real_cfg.get("min_safe_place_z_mm")
        table_z = saved_real_cfg.get("table_top_z_mm", min_z)
        try:
            if min_z is not None:
                real_cfg.min_safe_place_z_mm = float(min_z)
                messages.append(f"min_safe_place_z_mm={real_cfg.min_safe_place_z_mm:.3f} from run_config")
            if table_z is not None:
                real_cfg.table_top_z_mm = float(table_z)
        except (TypeError, ValueError):
            pass
    if getattr(args, "pick_pose", None) is None and getattr(args, "pick_z", None) is None:
        pick_pose = saved_real_cfg.get("pick_pose")
        if isinstance(pick_pose, (list, tuple)) and len(pick_pose) >= 6:
            try:
                real_cfg.pick_pose = tuple(float(x) for x in pick_pose[:6])
                messages.append(f"pick_pose={_format_pose(real_cfg.pick_pose)} from run_config")
            except (TypeError, ValueError):
                pass
    for key in ("real_gentle_pass_dbfs", "real_flat_gentle_pass_dbfs"):
        if key in saved_real_cfg and hasattr(real_cfg, key):
            try:
                setattr(real_cfg, key, float(saved_real_cfg[key]))
                messages.append(f"{key}={float(getattr(real_cfg, key)):.1f} from run_config")
            except (TypeError, ValueError):
                pass
    for key in (
        "real_flat_cem_height_trim_up_mm",
        "real_flat_cem_height_trim_down_mm",
        "real_flat_cem_height_trim_min_action",
        "real_flat_cem_height_trim_max_action",
        "real_flat_cem_tilt_trim_min_action",
        "real_flat_cem_tilt_trim_max_action",
        "real_flat_cem_tune_height",
        "real_flat_cem_initial_lift",
        "real_flat_neutral_tilt_baseline",
    ):
        if key not in saved_real_cfg or not hasattr(real_cfg, key):
            continue
        try:
            cur = getattr(real_cfg, key)
            if isinstance(cur, bool):
                setattr(real_cfg, key, bool(saved_real_cfg[key]))
            elif isinstance(cur, int) and not isinstance(cur, bool):
                setattr(real_cfg, key, int(saved_real_cfg[key]))
            else:
                setattr(real_cfg, key, float(saved_real_cfg[key]))
        except (TypeError, ValueError):
            pass
    return messages


def _flat_best_residual(
    agent: RealSACAgent,
    real_cfg: RealRobotConfig,
    enabled: bool,
    *,
    tilt_scale: float = 1.0,
    extra_drop_mm: float = 0.0,
    height_offset_mm: float = 0.0,
    tilt_offset_deg: float = 0.0,
) -> np.ndarray | None:
    has_manual_adjustment = any(
        abs(float(v)) > 1e-9
        for v in (extra_drop_mm, height_offset_mm, tilt_offset_deg)
    )
    residual = getattr(agent.cem_refiner, "best_residual", None) if enabled else None
    if bool(getattr(agent.task_cfg, "paper_g2s_curriculum", False)):
        if residual is None:
            return None
        out = np.asarray(residual, dtype=np.float32).reshape(-1)
        if out.size != 4:
            padded = np.zeros(4, dtype=np.float32)
            padded[:min(4, out.size)] = out[:4]
            out = padded
        return np.clip(out, -1.0, 1.0).astype(np.float32)
    if residual is None:
        if not has_manual_adjustment:
            return None
        out = np.zeros(2, dtype=np.float32)
    else:
        out = np.asarray(residual, dtype=np.float32).reshape(2).copy()
    if bool(getattr(real_cfg, "real_flat_cem_tune_height", True)):
        release_steps = max(1, int(getattr(agent.gentle_cem, "best_release_step", 36) or 36))
        per_step_mm = max(1e-6, float(getattr(real_cfg, "max_delta_z_mm", 3.0)))
        up_mm = max(0.0, float(getattr(real_cfg, "real_flat_cem_height_trim_up_mm", 6.0)))
        action_mm = per_step_mm * float(release_steps)
        extra_drop_action = float(extra_drop_mm) / action_mm
        height_offset_action = float(height_offset_mm) / action_mm
        height_action = float(out[0]) - extra_drop_action + height_offset_action
        residual_down_mm = max(0.0, -height_action) * action_mm
        residual_up_mm = max(0.0, height_action) * action_mm
        down_mm = max(
            0.0,
            float(getattr(real_cfg, "real_flat_cem_height_trim_down_mm", 3.0)),
            residual_down_mm,
        )
        up_mm = max(up_mm, residual_up_mm)
        height_min = -float(np.clip(down_mm / (per_step_mm * float(release_steps)), 0.0, 0.30))
        height_max = float(np.clip(up_mm / (per_step_mm * float(release_steps)), 0.0, 0.30))
        object.__setattr__(agent.sac_cfg, "flat_cem_height_trim_min_action", height_min)
        object.__setattr__(agent.sac_cfg, "flat_cem_height_trim_max_action", height_max)
        real_cfg.real_flat_cem_height_trim_min_action = height_min
        real_cfg.real_flat_cem_height_trim_max_action = height_max
        out[0] = np.clip(
            height_action,
            height_min,
            height_max,
        )
        per_step_deg = max(1e-6, float(getattr(real_cfg, "max_delta_angle_deg", 1.5)))
        tilt_offset_action = float(tilt_offset_deg) / (per_step_deg * float(release_steps))
        tilt_action = float(out[1]) * float(tilt_scale) + tilt_offset_action
        tilt_min = min(
            float(getattr(real_cfg, "real_flat_cem_tilt_trim_min_action", -0.55)),
            tilt_action,
        )
        tilt_max = max(
            float(getattr(real_cfg, "real_flat_cem_tilt_trim_max_action", 0.55)),
            tilt_action,
        )
        real_cfg.real_flat_cem_tilt_trim_min_action = tilt_min
        real_cfg.real_flat_cem_tilt_trim_max_action = tilt_max
        object.__setattr__(agent.sac_cfg, "flat_cem_tilt_trim_min_action", tilt_min)
        object.__setattr__(agent.sac_cfg, "flat_cem_tilt_trim_max_action", tilt_max)
        out[1] = np.clip(
            tilt_action,
            tilt_min,
            tilt_max,
        )
    elif bool(getattr(real_cfg, "ry_only_tilt", True)):
        out[1] = 0.0
    return out


def _gentle_gate_assist(agent: RealSACAgent, real_cfg: RealRobotConfig, enabled: bool) -> np.ndarray | None:
    real_cfg.real_flat_gate_assist_until_step = None
    if not enabled or not bool(getattr(real_cfg, "real_flat_use_gentle_gate_assist", True)):
        return None
    best_step = getattr(agent.gentle_cem, "best_release_step", None)
    best_action_bias = getattr(agent.gentle_cem, "best_action_bias", None)
    best_residual = best_action_bias if best_action_bias is not None else getattr(agent.gentle_cem, "best_residual", None)
    if best_step is None or best_residual is None:
        return None
    real_cfg.real_flat_gate_assist_until_step = max(
        0,
        int(best_step) - int(getattr(real_cfg, "real_flat_gate_assist_step_margin", 1)),
    )
    return np.asarray(best_residual, dtype=np.float32).reshape(2).copy()


def _allow_checkpoint_flat_tilt_for_replay(
    agent: RealSACAgent,
    real_cfg: RealRobotConfig,
    ckpt_sac_cfg: dict | None,
) -> list[str]:
    """Eval compatibility for old checkpoints whose flat tilt policy predates current clamps."""
    messages: list[str] = []
    if bool(getattr(agent.task_cfg, "paper_g2s_curriculum", False)):
        return messages
    residual = getattr(agent.cem_refiner, "best_residual", None)
    if residual is None:
        return messages
    ckpt_sac_cfg = ckpt_sac_cfg or {}
    if "flat_refine_neutral_tilt_baseline" not in ckpt_sac_cfg:
        modern_height_ry_replay = (
            bool(getattr(agent.sac_cfg, "flat_cem_tune_height", False))
            and getattr(agent, "frozen_height_dz_override", None) is not None
        )
        if modern_height_ry_replay:
            object.__setattr__(agent.sac_cfg, "flat_refine_neutral_tilt_baseline", True)
            messages.append("height+ry flat replay keeps neutral tilt baseline")
        else:
            object.__setattr__(agent.sac_cfg, "flat_refine_neutral_tilt_baseline", False)
            messages.append("legacy flat replay keeps frozen actor tilt baseline")
    try:
        tilt = float(np.asarray(residual, dtype=np.float32).reshape(2)[1])
    except (TypeError, ValueError, IndexError):
        return messages
    cur_min = float(getattr(real_cfg, "real_flat_cem_tilt_trim_min_action", -0.55))
    cur_max = float(getattr(real_cfg, "real_flat_cem_tilt_trim_max_action", 0.55))
    new_min = min(cur_min, tilt)
    new_max = max(cur_max, tilt)
    if new_min == cur_min and new_max == cur_max:
        return messages
    real_cfg.real_flat_cem_tilt_trim_min_action = new_min
    real_cfg.real_flat_cem_tilt_trim_max_action = new_max
    object.__setattr__(agent.sac_cfg, "flat_cem_tilt_trim_min_action", new_min)
    object.__setattr__(agent.sac_cfg, "flat_cem_tilt_trim_max_action", new_max)
    messages.append(f"flat tilt clamp expanded to [{new_min:+.4f}, {new_max:+.4f}] for saved residual {tilt:+.4f}")
    return messages


def main() -> None:
    args = parse_args()
    ckpt_path = args.ckpt
    real_cfg = RealRobotConfig(
        phase=args.phase,
        height_source=args.height_source,
        max_wait_z_mm=args.max_wait_z,
        camera_device=args.camera_device,
        audio_device=args.audio_device,
        release_guard_height_above_floor_mm=args.release_guard_height,
        release_guard_min_steps=args.release_guard_min_steps,
        auto_release_height_above_floor_mm=args.auto_release_height,
        auto_release_low_hold_steps=args.auto_release_low_hold_steps,
        handoff_descent_speed_pct=args.handoff_descent_speed,
    ).load_positions()
    replay_default_msgs = _apply_checkpoint_replay_defaults(
        real_cfg,
        _checkpoint_run_real_cfg(ckpt_path),
        args,
    )
    if args.min_place_z is not None:
        real_cfg.min_safe_place_z_mm = float(args.min_place_z)
        real_cfg.table_top_z_mm = float(args.min_place_z)
    if args.eval_lower_trajectory_mm < 0.0:
        raise SystemExit("--eval-lower-trajectory-mm must be >= 0")
    if args.eval_lower_trajectory_mm > 0.0:
        real_cfg.start_height_above_floor_mm = max(
            1.0,
            float(real_cfg.start_height_above_floor_mm) - float(args.eval_lower_trajectory_mm),
        )
    pick_override_source = _apply_pick_pose_override(real_cfg, args)
    if args.eval_motion_scale <= 0.0:
        raise SystemExit("--eval-motion-scale must be > 0")
    if args.eval_motion_scale != 1.0:
        scale = float(args.eval_motion_scale)
        real_cfg.post_grasp_lift_speed_pct = max(
            1,
            int(round(float(real_cfg.approach_speed_pct) * scale)),
        )
    if args.eval_lift_extra_mm < 0.0:
        raise SystemExit("--eval-lift-extra-mm must be >= 0")
    if args.eval_lift_extra_mm > 0.0:
        real_cfg.eval_lift_z_mm = min(
            max(float(real_cfg.z_handoff_mm), float(real_cfg.z_lift_mm) + float(args.eval_lift_extra_mm)),
            float(real_cfg.max_wait_z_mm),
        )
    wait_override_source = _apply_wait_pose_override(real_cfg, args)
    if args.ip:
        real_cfg.robot_ip = args.ip
    if not args.save_video:
        real_cfg.save_video = False

    head = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_sac_cfg = head.get("sac_cfg") or {}
    task_cfg = build_task_cfg(real_cfg, head.get("task_cfg"))
    sac_cfg = build_sac_cfg(real_cfg, ckpt_sac_cfg)
    del head

    agent = RealSACAgent(task_cfg, sac_cfg)
    base_ep = agent.load(ckpt_path)
    agent.set_phase(args.phase)
    if args.phase == "flat":
        configure_flat_gate_assist(real_cfg, agent)
    replay_compat_msgs = (
        _allow_checkpoint_flat_tilt_for_replay(agent, real_cfg, ckpt_sac_cfg)
        if args.phase == "flat" and args.use_flat_cem_best
        else []
    )

    detect_cfg = apply_phase_detection(task_cfg, real_cfg, args.phase)
    obs_builder = RealObservationBuilder(task_cfg)

    session = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else Path(real_cfg.out_root) / f"eval_{session}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "eval_log.jsonl"

    flat_cem_residual = _flat_best_residual(
        agent,
        real_cfg,
        args.use_flat_cem_best,
        tilt_scale=args.flat_cem_tilt_scale,
        extra_drop_mm=args.flat_cem_extra_drop_mm,
        height_offset_mm=args.eval_height_offset_mm,
        tilt_offset_deg=args.eval_tilt_offset_deg,
    )
    gentle_cem_residual = (
        _gentle_gate_assist(agent, real_cfg, args.use_gentle_gate_assist)
        if args.phase == "flat"
        else None
    )

    print(f"[load] checkpoint ep={base_ep} from {ckpt_path}")
    print(f"[cfg] phase={args.phase} deterministic={not args.stochastic} "
          f"height_source={real_cfg.height_source} out={out_dir}")
    eval_lift_z = float(getattr(real_cfg, "eval_lift_z_mm", real_cfg.z_lift_mm))
    operator_wait_pose = _current_wait_pose(real_cfg)
    placement_wait_pose = _placement_wait_pose(real_cfg)
    print(f"[pose] "
          f"pick_pose={_format_pose(real_cfg.pick_pose)} "
          f"pick_override={pick_override_source or 'default'} "
          f"operator_wait_pose={_format_pose(operator_wait_pose)} "
          f"wait_override={wait_override_source or 'default'} "
          f"placement_wait_pose={_format_pose(placement_wait_pose)} "
          f"min_place_z={float(real_cfg.z_floor_mm):.3f} "
          f"handoff_z={float(real_cfg.z_handoff_mm):.3f} "
          f"wait_z={eval_lift_z:.3f} "
          f"base_wait_z={float(real_cfg.z_lift_mm):.3f} "
          f"eval_lift_extra_mm={float(args.eval_lift_extra_mm):.3f} "
          f"eval_lower_trajectory_mm={float(args.eval_lower_trajectory_mm):.3f}")
    print(f"[motion] approach_speed={int(real_cfg.approach_speed_pct)} "
          f"post_grasp_lift_speed={real_cfg.post_grasp_lift_speed_pct} "
          f"handoff_speed={real_cfg.handoff_descent_speed_pct} "
          f"step_dt={float(real_cfg.step_dt_sec):.3f}s "
          f"lift_motion_scale={float(args.eval_motion_scale):.3f}")
    print(f"[audio] gentle pass <= {real_cfg.real_gentle_pass_dbfs:.1f} dBFS")
    for msg in replay_default_msgs:
        print(f"[compat] {msg}")
    for msg in replay_compat_msgs:
        print(f"[compat] {msg}")
    print(f"[eval] flat_cem_best={None if flat_cem_residual is None else flat_cem_residual.tolist()} "
          f"flat_cem_tilt_scale={float(args.flat_cem_tilt_scale):.3f} "
          f"flat_cem_extra_drop_mm={float(args.flat_cem_extra_drop_mm):.3f} "
          f"eval_height_offset_mm={float(args.eval_height_offset_mm):+.3f} "
          f"eval_tilt_offset_deg={float(args.eval_tilt_offset_deg):+.3f} "
          f"gentle_gate_assist={None if gentle_cem_residual is None else gentle_cem_residual.tolist()} "
          f"gate_assist_until_step={real_cfg.real_flat_gate_assist_until_step}")
    print(f"[hdcamera] enabled={bool(args.save_hdcamera_video)} "
          f"device={int(args.hdcamera_device)} "
          f"window=-{float(args.hdcamera_pre_release_sec):.3f}s/+{float(args.hdcamera_post_release_sec):.3f}s")

    results: list[dict] = []
    hd_camera = None
    with DobotController(real_cfg.robot_ip) as robot, \
            CameraRecorder(device=real_cfg.camera_device) as camera, \
            AudioRecorder(device=real_cfg.audio_device,
                          samplerate=real_cfg.audio_samplerate,
                          channels=real_cfg.audio_channels) as mic:
        if bool(args.save_hdcamera_video):
            hd_camera = CameraRecorder(device=int(args.hdcamera_device))
            hd_camera.open()
        robot.init_robot(speed=real_cfg.approach_speed_pct, use_gripper=real_cfg.use_gripper)
        env = RealPlaceEnv(robot, camera, mic, real_cfg, task_cfg, obs_builder)
        print(f"[init] moving to operator wait pose (z={operator_wait_pose[2]:.1f}mm)")
        env.go_to_wait()

        try:
            for ep in range(int(args.episodes)):
                msg = operator_input_with_connection_recovery(
                    f"\n[eval {ep+1}/{args.episodes} | phase={args.phase}] "
                    f"robot waiting at z={operator_wait_pose[2]:.1f}mm. "
                    "Place the object on the stand, then Enter (q=quit): ",
                    robot,
                    env,
                    real_cfg,
                )
                if msg.strip().lower() == "q":
                    break

                ep_dir = out_dir / f"ep{ep:04d}"
                ep_dir.mkdir(exist_ok=True)
                if hd_camera is not None:
                    hd_camera.start_clip()
                try:
                    trajectory, terminal_info = rollout_episode(
                        env,
                        agent,
                        deterministic=not args.stochastic,
                        cem_residual=flat_cem_residual if args.phase == "flat" else None,
                        gentle_cem_residual=gentle_cem_residual,
                    )
                except KeyboardInterrupt:
                    raise
                except ConnectionLostError as exc:
                    _discard_hdcamera_clip(hd_camera)
                    discard_active_recording(camera, mic)
                    recover_robot_connection(robot, env, real_cfg, exc)
                    continue
                except Exception as exc:
                    _discard_hdcamera_clip(hd_camera)
                    print(f"[warn] eval episode error: {exc!r}; recovering")
                    env.abort()
                    continue

                audio_path = str(ep_dir / "audio.wav")
                video_path = str(ep_dir / "video.mp4") if real_cfg.save_video else None
                audio_array = env.save_clips(terminal_info, audio_path, video_path)
                hdcamera_meta = None
                if hd_camera is not None:
                    hdcamera_meta = _save_hdcamera_release_window(
                        hd_camera,
                        terminal_info,
                        env,
                        str(ep_dir / "hdcamera.mp4"),
                        pre_sec=float(args.hdcamera_pre_release_sec),
                        post_sec=float(args.hdcamera_post_release_sec),
                    )
                rebuilt, gate_level, terminal_reward, audio_summary = compute_audio_reward(
                    trajectory,
                    terminal_info,
                    audio_path,
                    audio_array,
                    real_cfg,
                    task_cfg,
                    detect_cfg=detect_cfg,
                )
                env.retreat_to_wait()

                impact_db = audio_summary.get("impact_db")
                gentle_audio_ok = bool(audio_summary.get("gentle", False))
                flat_audio_ok = bool(audio_summary.get("stable", audio_summary.get("flat", False)))
                released_ok = bool(terminal_info.get("released", False))
                flat_gentle_ok = bool(released_ok and gentle_audio_ok and flat_audio_ok)
                gate_name = rebuilt[-1]["info"].get("gate_name", "?") if rebuilt else "?"
                gate_fail = rebuilt[-1]["info"].get("gate_fail_reason") if rebuilt else None
                terminal_raw_action = None
                terminal_effective_action = None
                if trajectory:
                    last_info = trajectory[-1].get("info", {})
                    terminal_raw_action = last_info.get("raw_action")
                    terminal_effective_action = last_info.get("effective_action")
                try:
                    terminal_raw_action = np.asarray(terminal_raw_action, dtype=np.float32).reshape(-1).tolist()
                except (TypeError, ValueError):
                    terminal_raw_action = None
                try:
                    terminal_effective_action = np.asarray(terminal_effective_action, dtype=np.float32).reshape(-1).tolist()
                except (TypeError, ValueError):
                    terminal_effective_action = None
                row = {
                    "ep": ep,
                    "phase": args.phase,
                    "gate_level": int(gate_level),
                    "gate_name": gate_name,
                    "gate_fail_reason": gate_fail,
                    "terminal_reward": float(terminal_reward),
                    "impact_db": impact_db,
                    "tail_db": audio_summary.get("tail_db"),
                    "raw_event_count": audio_summary.get("event_count"),
                    "effective_event_count": audio_summary.get("effective_audio_event_count", audio_summary.get("event_count")),
                    "gentle_audio_ok": bool(gentle_audio_ok),
                    "flat_audio_ok": bool(flat_audio_ok),
                    "flat_gentle_ok": bool(flat_gentle_ok),
                    "released": bool(released_ok),
                    "release_t_sec": terminal_info.get("release_t_sec"),
                    "release_step": terminal_info.get("step_count"),
                    "drop_height_mm": terminal_info.get("audio_collision", {}).get("drop_height_mm"),
                    "release_rx_deg": terminal_info.get("release_rx_deg"),
                    "release_ry_deg": terminal_info.get("release_ry_deg"),
                    "release_rx_delta_deg": terminal_info.get("release_rx_delta_deg"),
                    "release_ry_delta_deg": terminal_info.get("release_ry_delta_deg"),
                    "release_tool_tilt_deg": terminal_info.get("release_tool_tilt_deg"),
                    "min_height_above_floor_mm": terminal_info.get("min_height_above_floor_mm"),
                    "terminal_raw_action": terminal_raw_action,
                    "terminal_effective_action": terminal_effective_action,
                    "flat_cem_residual": None if flat_cem_residual is None else flat_cem_residual.tolist(),
                    "flat_cem_tilt_scale": float(args.flat_cem_tilt_scale),
                    "flat_cem_extra_drop_mm": float(args.flat_cem_extra_drop_mm),
                    "eval_height_offset_mm": float(args.eval_height_offset_mm),
                    "eval_tilt_offset_deg": float(args.eval_tilt_offset_deg),
                    "eval_lower_trajectory_mm": float(args.eval_lower_trajectory_mm),
                    "eval_lift_extra_mm": float(args.eval_lift_extra_mm),
                    "eval_lift_z_mm": eval_lift_z,
                    "pick_pose": [float(x) for x in real_cfg.pick_pose[:6]],
                    "pick_override": pick_override_source,
                    "operator_wait_pose": [float(x) for x in operator_wait_pose],
                    "placement_wait_pose": [float(x) for x in placement_wait_pose],
                    "wait_override": wait_override_source,
                    "handoff_z_mm": float(real_cfg.z_handoff_mm),
                    "base_wait_z_mm": float(real_cfg.z_lift_mm),
                    "post_grasp_lift_speed_pct": real_cfg.post_grasp_lift_speed_pct,
                    "lift_motion_scale": float(args.eval_motion_scale),
                    "gentle_gate_assist": None if gentle_cem_residual is None else gentle_cem_residual.tolist(),
                    "gate_assist_until_step": real_cfg.real_flat_gate_assist_until_step,
                    "hdcamera_video": None if hdcamera_meta is None else hdcamera_meta.get("path"),
                    "hdcamera_meta": hdcamera_meta,
                }
                results.append(row)
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")

                print(f"[eval] ep={ep:03d} gate={gate_level} ({gate_name}) "
                      f"fail={gate_fail} impact={impact_db} "
                      f"gentle={gentle_audio_ok} flat={flat_audio_ok} "
                      f"flat+gentle={flat_gentle_ok}")
        except KeyboardInterrupt:
            print("\n[interrupt] stopping safely")
        except ConnectionLostError as exc:
            print(f"\n[connection lost] final recovery before shutdown: {exc!r}")
            try:
                recover_robot_connection(robot, env, real_cfg, exc)
            except KeyboardInterrupt:
                pass
        finally:
            if hd_camera is not None:
                try:
                    hd_camera.close()
                except Exception:
                    pass
            try:
                env.abort()
            except Exception:
                pass

    total = len(results)
    if total:
        flat_gentle = sum(1 for r in results if r.get("flat_gentle_ok"))
        gentle = sum(1 for r in results if r.get("gentle_audio_ok"))
        flat = sum(1 for r in results if r.get("flat_audio_ok"))
        pass_count = int(np.ceil(float(args.pass_rate) * total))
        print(f"[summary] flat+gentle={flat_gentle}/{total} "
              f"gentle={gentle}/{total} flat={flat}/{total} "
              f"pass_need={pass_count}/{total} log={log_path}")
    else:
        print(f"[summary] no eval episodes completed; log={log_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a real SAC/CEM checkpoint without learning")
    p.add_argument("--ckpt", type=str, required=True, help="checkpoint to evaluate")
    p.add_argument("--episodes", type=int, default=90,
                   help="evaluation trials (paper protocol: three groups of 30)")
    p.add_argument("--phase", choices=["flat", "gentle"], default="flat")
    p.add_argument("--height-source", choices=["frozen_actor", "scripted"], default="frozen_actor")
    p.add_argument("--min-place-z", type=float, default=None)
    p.add_argument("--pick-pose", type=float, nargs=6, metavar=("X", "Y", "Z", "RX", "RY", "RZ"),
                   default=None,
                   help="override full grasp TCP pose in mm/degrees: X Y Z RX RY RZ")
    p.add_argument("--pick-z", type=float, default=None,
                   help="override grasp TCP Z after loading positions.json")
    p.add_argument("--wait-pose", type=float, nargs=6, metavar=("X", "Y", "Z", "RX", "RY", "RZ"),
                   default=None,
                   help="override pre-grasp operator wait pose in mm/degrees: X Y Z RX RY RZ")
    p.add_argument("--max-wait-z", type=float, default=600.0)
    p.add_argument("--camera-device", type=int, default=0)
    p.add_argument("--audio-device", type=int, default=None)
    p.add_argument("--release-guard-height", type=float, default=0.0)
    p.add_argument("--release-guard-min-steps", type=int, default=0)
    p.add_argument("--auto-release-height", type=float, default=0.0)
    p.add_argument("--auto-release-low-hold-steps", type=int, default=1)
    p.add_argument("--handoff-descent-speed", type=int, default=None)
    p.add_argument("--eval-motion-scale", type=float, default=0.35,
                   help="scale only the post-grasp lift speed; default 0.35 makes the grasp lift much slower")
    p.add_argument("--eval-lift-extra-mm", type=float, default=40.0,
                   help="raise only the eval wait/post-grasp lift height by this many mm; handoff height is unchanged")
    p.add_argument("--eval-lower-trajectory-mm", type=float, default=0.0,
                   help="lower the eval handoff and policy trajectory by this many physical mm")
    p.add_argument("--ip", type=str, default=None)
    p.add_argument("--out-dir", type=str, default=None)
    p.add_argument("--pass-rate", type=float, default=0.80)
    p.add_argument("--stochastic", action="store_true", help="sample actor actions instead of deterministic mean")
    p.add_argument("--use-flat-cem-best", action=argparse.BooleanOptionalAction, default=True,
                   help="apply checkpoint's saved flat CEM best residual when present")
    p.add_argument("--flat-cem-tilt-scale", type=float, default=1.0,
                   help="scale only the saved flat CEM tilt residual; 0 keeps the actor's full tilt")
    p.add_argument("--flat-cem-extra-drop-mm", type=float, default=0.0,
                   help="lower the saved flat CEM height replay by this many mm")
    p.add_argument("--eval-height-offset-mm", type=float, default=0.0,
                   help="signed eval-only height offset on top of policy/CEM replay; + raises, - lowers")
    p.add_argument("--eval-tilt-offset-deg", type=float, default=0.0,
                   help="signed eval-only final ry tilt offset in degrees on top of policy/CEM replay")
    p.add_argument("--use-gentle-gate-assist", action=argparse.BooleanOptionalAction, default=False,
                   help="reuse gentle learned release-step gate assist in flat eval")
    p.add_argument("--save-video", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--save-hdcamera-video", action=argparse.BooleanOptionalAction, default=False,
                   help="also save an HDCamera release window video for each eval episode")
    p.add_argument("--hdcamera-device", type=int, default=1,
                   help="OpenCV camera index for the third-view HDCamera")
    p.add_argument("--hdcamera-pre-release-sec", type=float, default=1.0,
                   help="seconds before gripper release to include in HDCamera video")
    p.add_argument("--hdcamera-post-release-sec", type=float, default=2.0,
                   help="seconds after gripper release to include in HDCamera video")
    return p.parse_args()


if __name__ == "__main__":
    main()
