"""Reward bridge for the real robot.

The simulation's terminal reward is composed by gate_reward.compose_gate_reward
from three dicts: `metrics` (physics bookkeeping), `audio` (impact analysis),
and `collision` (release timing / drop height). The checkpoint's task_cfg already
gates on AUDIO ONLY (gate_flat_source="audio", gate_require_mujoco_contact=False,
gate_use_mujoco_stability=False, gate_use_drop_height_limits=False), so on real
hardware we only have to supply:

  * audio dict  -> from audio_reward.analyze_collision_audio(real_wav)
  * metrics dict -> release bookkeeping we actually know (released / release_t /
                    commanded release tilt). All physics-only fields default to
                    benign values so the gate helpers short-circuit to False.
  * collision dict -> release_t + drop_height_mm (release height above the surface).

This module builds the metrics/collision dicts and an optional light dense
per-step shaping signal. The dominant learning signal is the terminal gate
reward, whose credit is spread back over the trajectory prefix by
audio_reward.apply_audio_terminal_reward (HER + valid-release/audio credit).
"""

from __future__ import annotations

from typing import Any

import numpy as np


def build_terminal_metrics(
    *,
    released: bool,
    timeout: bool,
    release_t_sec: float,
    release_tilt_deg: float,
    release_z_mm: float,
    table_top_z_mm: float,
    grasp_failed: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (metrics, collision) dicts consumable by compose_gate_reward.

    No force/torque sensor exists on this rig, so every contact/velocity field
    is set to a value that makes the corresponding gate guard evaluate to the
    permissive branch (release_contact_count=0 -> release_in_contact False;
    release_linvel/angvel=0 -> release_too_fast False; pre_release_contact False).
    `released`/`timeout`/`release_t` and the audio dict do the real gating.
    """
    drop_height_mm = max(0.0, float(release_z_mm) - float(table_top_z_mm))
    metrics: dict[str, Any] = {
        "released": bool(released),
        "timeout": bool(timeout),
        "grasp_failed": bool(grasp_failed),
        "pre_release_contact": False,
        "gentle_touchdown_release": False,
        "release_t": float(release_t_sec),
        "release_tilt_deg": float(release_tilt_deg),
        "release_linvel": 0.0,
        "release_angvel": 0.0,
        "release_contact_count": 0,
        "release_contact_force": 0.0,
        "release_contact_penetration": 0.0,
        # physics-only stability fields (ignored: gate_use_mujoco_stability=False)
        "final_tilt_deg": float(release_tilt_deg),
        "final_linvel": 0.0,
        "final_angvel": 0.0,
        "xy_slip": 0.0,
        "drop_height_mm": float(drop_height_mm),
    }
    collision: dict[str, Any] = {
        "release_t": float(release_t_sec),
        "drop_height_mm": float(drop_height_mm),
        # let the audio event_count drive `has_contact` (gate uses event_count
        # when post_release_contact_events < 0).
        "post_release_contact_events": -1,
    }
    return metrics, collision


def dense_step_reward(
    *,
    height_above_table_mm: float,
    target_release_height_mm: float,
    tilt_deg: float,
    action: np.ndarray,
    cfg,
    released: bool,
) -> float:
    """Small pre-release shaping, kept deliberately tiny so it never competes
    with the terminal gate reward. Encourages a controlled descent toward the
    target release band and discourages thrashing tilt. Returns 0 once released
    (the terminal gate reward handles the release step).

    Disable entirely by setting cfg.dense_shaping_scale <= 0 (default mild).
    """
    scale = float(getattr(cfg, "dense_shaping_scale", 0.0))
    if scale <= 0.0 or released:
        return 0.0
    # progress toward target band: closer is better, normalized by start height.
    gap = abs(float(height_above_table_mm) - float(target_release_height_mm))
    span = max(float(getattr(cfg, "max_height_above_table_mm", 130.0)), 1e-3)
    approach = 1.0 - np.clip(gap / span, 0.0, 1.0)
    # tilt-rate / action smoothness penalty (dims 1,2 = roll,pitch deltas)
    tilt_pen = 0.5 * float(np.mean(np.abs(np.asarray(action, dtype=np.float32)[1:3])))
    return float(scale * (approach - tilt_pen))


def estimate_release_tilt_deg(rx_deg: float, ry_deg: float, rx0_deg: float, ry0_deg: float) -> float:
    """Tool tilt magnitude relative to the nominal (start) orientation, in deg.

    Used only for logging / the metrics dict; flat-ness on this rig is judged
    from audio, not from this estimate.
    """
    droll = float(rx_deg) - float(rx0_deg)
    dpitch = float(ry_deg) - float(ry0_deg)
    return float(np.sqrt(droll * droll + dpitch * dpitch))


__all__ = ["build_terminal_metrics", "dense_step_reward", "estimate_release_tilt_deg"]


