from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

try:
    from .config import TASK_CFG, PlaceTaskConfig
except ImportError:
    from config import TASK_CFG, PlaceTaskConfig

SUCCESS_GATE_LEVEL = 4

# Auto-stabilize / refine phases: set by train_sac from real audio results.
_gate_stabilized = False
_flat_source_override: str | None = None
_flat_tighten_progress = 0.0


def set_gate_stabilized(v: bool):
    global _gate_stabilized
    _gate_stabilized = bool(v)


def _gate_is_stabilized() -> bool:
    return _gate_stabilized


def set_flat_source_override(source: str | None):
    global _flat_source_override
    if source is None:
        _flat_source_override = None
        return
    cleaned = str(source).strip().lower()
    _flat_source_override = cleaned if cleaned in {"audio", "mujoco"} else None


def set_flat_tighten_progress(progress: float):
    global _flat_tighten_progress
    _flat_tighten_progress = float(np.clip(progress, 0.0, 1.0))


def _flat_source(cfg: PlaceTaskConfig) -> str:
    source = _flat_source_override or str(getattr(cfg, "gate_flat_source", "audio"))
    source = source.strip().lower()
    return source if source in {"audio", "mujoco"} else "audio"


GATE_NAMES = (
    "invalid_attempt",
    "valid_release_no_contact",
    "contact_not_gentle",
    "gentle_not_flat",
    "success",
)

DEFAULT_GATE_RANGES = (
    (-12.0, -8.0),
    (-8.0, -5.0),
    (-5.0, 0.0),
    (-2.0, 4.0),
    (16.0, 20.0),
)

DEFAULT_GATE_BASES = (-10.0, -6.5, -2.5, -0.5, 16.0)


@dataclass(frozen=True)
class GateRewardResult:
    gate_level: int
    gate_name: str
    gate_fail_reason: str | None
    terminal_reward: float
    gate_min: float
    gate_max: float
    gate_base: float
    local_margin: float
    local_penalty: float
    valid_release: bool
    has_contact: bool
    flat: bool
    flat_source: str
    gentle: bool
    mujoco_stable: bool
    audio_event_count: int
    impact_db: float
    tail_db: float
    final_tilt_deg: float
    final_linvel: float
    final_angvel: float
    release_contact_force: float
    release_contact_count: int
    release_contact_penetration: float
    early_release: bool
    late_release: bool
    release_too_fast: bool
    release_tilt_deg: float
    release_linvel: float
    release_angvel: float
    xy_slip: float
    post_release_bounce_mm: float
    drop_height_mm: float
    release_t: float
    effective_audio_event_count: int
    event_deduped: bool
    soft_extra_events: int
    components: dict[str, float]


def gate_result_to_dict(result: GateRewardResult) -> dict[str, Any]:
    return asdict(result)


def compose_gate_reward(
    metrics: dict[str, Any],
    audio: dict[str, Any],
    collision: dict[str, Any] | None = None,
    cfg: PlaceTaskConfig = TASK_CFG,
) -> GateRewardResult:
    """Compose terminal reward from ordered gates.

    The reward is intentionally not additive across task concepts. Each local
    score is clipped inside the reward range for the gate it belongs to, so a
    lower-level behavior cannot outscore a higher-level behavior.
    """
    collision = collision or {}
    released = _bool(metrics.get("released", False))
    timeout = _bool(metrics.get("timeout", False))
    grasp_failed = _bool(metrics.get("grasp_failed", False))
    pre_release_contact = _bool(metrics.get("pre_release_contact", False)) and not _bool(
        getattr(cfg, "contact_guided_placement", False)
    )
    release_in_contact = _release_in_contact(metrics, cfg)
    release_t = _float(collision.get("release_t", metrics.get("release_t", 0.0)), 0.0)
    early_release = _early_release(metrics, release_t, cfg)
    late_release = _late_release(metrics, release_t, cfg)
    release_too_fast = _release_too_fast(metrics, cfg)
    valid_release = (
        released
        and not timeout
        and not grasp_failed
        and not pre_release_contact
        and not release_in_contact
        and not late_release
    )

    event_count = _int(audio.get("event_count", audio.get("audio_event_count", 0)), 0)
    impact_db = _float(audio.get("impact_db", audio.get("peak_db", -120.0)), -120.0)
    min_valid_impact_db = float(getattr(cfg, "audio_min_valid_impact_db", -21.0))
    impact_abnormally_quiet = bool(event_count > 0 and impact_db < min_valid_impact_db)
    tail_db = _float(audio.get("tail_db", -120.0), -120.0)
    loudness_score = _float(audio.get("loudness_score", _loudness_score(impact_db, cfg)), 0.0)
    tail_quiet_score = _float(audio.get("tail_quiet_score", _tail_quiet_score(tail_db, cfg)), 0.0)
    gentle_score = _gentle_score(loudness_score, tail_quiet_score, cfg)

    post_release_events = _int(collision.get("post_release_contact_events", -1), -1)
    if _bool(getattr(cfg, "gate_require_mujoco_contact", True)):
        has_contact = post_release_events > 0 if post_release_events >= 0 else event_count > 0
    else:
        has_contact = event_count > 0 or post_release_events > 0

    effective_event_count, event_deduped = _effective_audio_event_count(event_count, audio, cfg)
    soft_extra_events = max(0, int(event_count) - int(effective_event_count))
    audio_flat_score = _float(audio.get("flat_audio_score", 0.0), 0.0)
    audio_flat_limit = _audio_flat_score_limit(cfg)
    audio_flat = bool(effective_event_count == 1 and audio_flat_score <= audio_flat_limit)
    mujoco_flat = _mujoco_flat(metrics, cfg)
    flat_source = _flat_source(cfg)
    flat = bool(mujoco_flat if flat_source == "mujoco" else audio_flat)
    gentle = bool(
        event_count > 0
        and not impact_abnormally_quiet
        and gentle_score >= float(getattr(cfg, "gate_gentle_loudness_min", 0.75))
    )
    mujoco_stable = _mujoco_stable(metrics, cfg)
    if not _bool(getattr(cfg, "gate_use_mujoco_stability", True)):
        mujoco_stable = True
    drop_height_mm = _drop_height_mm(metrics, collision)

    gate_level = 4
    fail_reason: str | None = None
    if not valid_release:
        gate_level, fail_reason = 0, _invalid_reason(
            released,
            timeout,
            grasp_failed,
            pre_release_contact,
            release_in_contact,
            early_release,
            late_release,
            release_too_fast,
        )
    elif not has_contact:
        gate_level, fail_reason = 1, "no_post_release_contact"
    elif impact_abnormally_quiet:
        gate_level, fail_reason = 2, "impact_abnormally_quiet"
    elif not gentle:
        gate_level, fail_reason = 2, _impact_loudness_fail_reason(loudness_score, cfg)
    elif not flat:
        gate_level, fail_reason = 3, (
            _mujoco_flat_fail_reason(metrics, cfg)
            if flat_source == "mujoco"
            else _audio_flat_fail_reason(event_count, audio_flat_score, audio_flat_limit)
        )
    if _bool(getattr(cfg, "gate_disable_flat_reward", False)) and gate_level >= 3:
        gate_level, fail_reason = 2, "flat_reward_disabled"
    if valid_release and _bool(getattr(cfg, "gate_use_drop_height_limits", False)):
        invalid_drop = float(getattr(cfg, "gate_invalid_drop_height_mm", 80.0))
        max_flat_drop = float(getattr(cfg, "gate_max_flat_drop_height_mm", 45.0))
        if drop_height_mm > invalid_drop:
            gate_level, fail_reason = 0, "release_too_high"
        elif gate_level > 2 and drop_height_mm > max_flat_drop:
            gate_level, fail_reason = 2, "release_too_high_for_gentle"
    gate_min, gate_max = _gate_range(cfg, gate_level)
    base = _gate_base(cfg, gate_level)
    margin, penalty = _local_adjustment(
        gate_level,
        metrics,
        event_count=effective_event_count,
        raw_event_count=event_count,
        event_deduped=event_deduped,
        soft_extra_events=soft_extra_events,
        flat_source=flat_source,
        loudness_score=loudness_score,
        tail_quiet_score=tail_quiet_score,
        gentle_score=gentle_score,
        audio_flat_score=audio_flat_score,
        audio_flat_limit=audio_flat_limit,
        collision=collision,
        cfg=cfg,
    )
    # Strict penalties during stabilize phase: prevent drift from good behaviour.
    strict_extra = 0.0
    if _gate_is_stabilized():
        if gate_level == 2:
            if fail_reason == "impact_too_loud":
                strict_extra += float(getattr(cfg, "gate_strict_loud_penalty", 3.0))
            elif fail_reason == "impact_very_loud":
                strict_extra += float(getattr(cfg, "gate_strict_very_loud_penalty", 5.0))
        if gate_level == 3 and fail_reason == "two_audio_events":
            strict_extra += float(getattr(cfg, "gate_strict_two_event_penalty", 3.0))
    penalty += strict_extra
    unclipped = base + margin - penalty
    reward = float(np.clip(unclipped, gate_min, gate_max))
    clip_adjust = reward - unclipped
    height_margin, height_penalty = _height_gradient_adjustment(gate_level, metrics, collision, cfg)
    release_quality_penalty = _release_quality_penalty(metrics, collision, cfg)
    components = {
        "r_gate_base": float(base),
        "r_gate_margin": float(margin),
        "r_gate_penalty": float(-penalty),
        "r_gate_height_margin": float(height_margin),
        "r_gate_height_penalty": float(-height_penalty),
        "r_gate_release_quality_penalty": float(-release_quality_penalty),
        "r_gate_event_dedup_penalty": float(
            -float(getattr(cfg, "gate_dedup_success_penalty", 0.0)) * float(soft_extra_events)
            if gate_level == 4 and event_deduped
            else 0.0
        ),
        "r_gate_flat_source_mujoco": float(flat_source == "mujoco"),
        "r_gate_audio_flat_score": float(audio_flat_score),
        "r_gate_audio_flat_limit": float(audio_flat_limit),
        "r_gate_clip": float(clip_adjust),
    }

    return GateRewardResult(
        gate_level=int(gate_level),
        gate_name=GATE_NAMES[gate_level],
        gate_fail_reason=fail_reason,
        terminal_reward=reward,
        gate_min=float(gate_min),
        gate_max=float(gate_max),
        gate_base=float(base),
        local_margin=float(margin),
        local_penalty=float(penalty),
        valid_release=bool(valid_release),
        has_contact=bool(has_contact),
        flat=bool(flat),
        flat_source=str(flat_source),
        gentle=bool(gentle),
        mujoco_stable=bool(mujoco_stable),
        audio_event_count=int(event_count),
        impact_db=float(impact_db),
        tail_db=float(tail_db),
        final_tilt_deg=_float(metrics.get("final_tilt_deg", 0.0), 0.0),
        final_linvel=_float(metrics.get("final_linvel", 0.0), 0.0),
        final_angvel=_float(metrics.get("final_angvel", 0.0), 0.0),
        release_contact_force=_float(metrics.get("release_contact_force", 0.0), 0.0),
        release_contact_count=_int(metrics.get("release_contact_count", 0), 0),
        release_contact_penetration=_float(metrics.get("release_contact_penetration", 0.0), 0.0),
        early_release=bool(early_release),
        late_release=bool(late_release),
        release_too_fast=bool(release_too_fast),
        release_tilt_deg=_float(metrics.get("release_tilt_deg", 0.0), 0.0),
        release_linvel=_float(metrics.get("release_linvel", 0.0), 0.0),
        release_angvel=_float(metrics.get("release_angvel", 0.0), 0.0),
        xy_slip=_float(metrics.get("slip_distance", metrics.get("xy_slip", 0.0)), 0.0),
        post_release_bounce_mm=_post_release_bounce_mm(metrics),
        drop_height_mm=drop_height_mm,
        release_t=release_t,
        effective_audio_event_count=int(effective_event_count),
        event_deduped=bool(event_deduped),
        soft_extra_events=int(soft_extra_events),
        components=components,
    )


def _local_adjustment(
    gate_level: int,
    metrics: dict[str, Any],
    *,
    event_count: int,
    raw_event_count: int,
    event_deduped: bool,
    soft_extra_events: int,
    flat_source: str,
    loudness_score: float,
    tail_quiet_score: float,
    gentle_score: float,
    audio_flat_score: float,
    audio_flat_limit: float,
    collision: dict[str, Any],
    cfg: PlaceTaskConfig,
) -> tuple[float, float]:
    height_margin, height_penalty = _height_gradient_adjustment(gate_level, metrics, collision, cfg)
    release_quality_penalty = _release_quality_penalty(metrics, collision, cfg)
    if gate_level == 0:
        penalty = 0.0
        penalty += float(getattr(cfg, "gate_timeout_penalty", 3.0)) if _bool(metrics.get("timeout", False)) else 0.0
        penalty += 1.0 if _bool(metrics.get("grasp_failed", False)) else 0.0
        penalty += (
            1.5
            if _bool(metrics.get("pre_release_contact", False))
            and not _bool(getattr(cfg, "contact_guided_placement", False))
            else 0.0
        )
        penalty += (
            float(getattr(cfg, "gate_no_release_penalty", 3.0))
            if not _bool(metrics.get("released", False))
            else 0.0
        )
        release_t = _float(collision.get("release_t", metrics.get("release_t", 0.0)), 0.0)
        penalty += (
            float(getattr(cfg, "gate_late_release_penalty", 4.0))
            if _late_release(metrics, release_t, cfg)
            else 0.0
        )
        penalty += height_penalty + 0.5 * release_quality_penalty
        return height_margin, penalty
    if gate_level == 1:
        return 0.2, 0.5 * release_quality_penalty
    if gate_level == 2:
        score = float(np.clip(gentle_score, 0.0, 1.0))
        margin = 2.2 * score + height_margin
        penalty = 1.2 * (1.0 - score) + height_penalty
        if score < 0.25:
            penalty += 0.6
        return margin, penalty + 0.25 * release_quality_penalty
    if gate_level == 3:
        if flat_source == "mujoco":
            score = _mujoco_flat_score(metrics, cfg)
            release_tilt = abs(_float(metrics.get("release_tilt_deg", 0.0), 0.0))
            good = float(
                getattr(
                    cfg,
                    "gate_mujoco_flat_release_tilt_deg",
                    getattr(cfg, "release_tilt_gate_deg", 8.0),
                )
            )
            near = max(good + 1e-6, float(getattr(cfg, "mujoco_flat_credit_near_deg", 12.0)))
            near_score = 1.0 - float(np.clip((release_tilt - good) / (near - good), 0.0, 1.0))
            margin = 2.0 * score + 1.2 * near_score + height_margin
            penalty = 2.2 * (1.0 - score) + height_penalty + 0.5 * release_quality_penalty
            return margin, penalty
        if event_count <= 0:
            return height_margin, 1.5 + height_penalty + 0.5 * release_quality_penalty
        if event_count == 1:
            denom = max(float(audio_flat_limit), 1e-6)
            flat_quality = 1.0 - float(np.clip(float(audio_flat_score) / denom, 0.0, 1.0))
            return (
                1.0 + 1.5 * flat_quality + height_margin,
                0.3 + 1.4 * (1.0 - flat_quality) + height_penalty + 0.5 * release_quality_penalty,
            )
        if raw_event_count == 2:
            soft_score = float(np.clip(loudness_score, 0.0, 1.0))
            tail_score = float(np.clip(tail_quiet_score, 0.0, 1.0))
            soft_margin = (
                float(getattr(cfg, "gate_g2_soft_event_loudness_margin", 1.10)) * soft_score
                + float(getattr(cfg, "gate_g2_soft_event_tail_margin", 0.30)) * tail_score
            )
            return 1.4 + soft_margin + height_margin, height_penalty + 0.5 * release_quality_penalty
        if raw_event_count == 3:
            return 0.7 + height_margin, 0.5 + height_penalty + 0.5 * release_quality_penalty
        return (
            height_margin,
            min(3.0, 0.75 * float(max(0, raw_event_count - 1)))
            + height_penalty
            + 0.5 * release_quality_penalty,
        )
    if gate_level == 4:
        if _bool(getattr(cfg, "gate_g5_refine", False)):
            base = float(getattr(cfg, "gate_gentle_loudness_min", 0.75))
            denom = max(1e-6, 1.0 - base)
            success_zone_score = float(np.clip((float(loudness_score) - base) / denom, 0.0, 1.0))
            margin = float(getattr(cfg, "gate_g5_refine_loudness_margin_max", 4.0)) * success_zone_score
        else:
            margin = float(getattr(cfg, "gate_g5_loudness_margin_max", 4.0)) * float(
                np.clip(loudness_score, 0.0, 1.0)
            )
        penalty = 0.5 * (1.0 - _stable_margin(metrics, cfg))
        if flat_source == "mujoco":
            flat_score = _mujoco_flat_score(metrics, cfg)
            margin *= float(np.clip(getattr(cfg, "gate_mujoco_flat_g5_margin", 1.0), 0.0, 4.0)) * flat_score
            penalty += float(getattr(cfg, "gate_mujoco_flat_g5_tilt_penalty", 0.0)) * (1.0 - flat_score)
        if event_deduped:
            penalty += float(getattr(cfg, "gate_dedup_success_penalty", 0.60)) * float(
                max(1, soft_extra_events)
            )
        return margin, penalty
    return 0.0, 0.0


def _effective_audio_event_count(
    event_count: int,
    audio: dict[str, Any],
    cfg: PlaceTaskConfig,
) -> tuple[int, bool]:
    raw_count = max(0, int(event_count))
    if raw_count <= 1 or not _bool(getattr(cfg, "gate_audio_event_dedup", True)):
        return raw_count, False
    max_raw = max(2, int(getattr(cfg, "gate_event_dedup_max_raw_events", 2)))
    if raw_count > max_raw:
        return raw_count, False

    peaks = audio.get("peaks") if isinstance(audio, dict) else None
    if not isinstance(peaks, list) or len(peaks) < raw_count:
        return raw_count, False
    parsed = []
    for peak in peaks[:raw_count]:
        if not isinstance(peak, dict):
            return raw_count, False
        parsed.append(
            (
                _float(peak.get("time_sec", peak.get("time", 0.0)), 0.0),
                _float(peak.get("peak_db", peak.get("impact_db", -120.0)), -120.0),
            )
        )
    parsed.sort(key=lambda item: item[0])

    max_gap = float(getattr(cfg, "gate_event_dedup_max_gap_sec", 0.18))
    settle_window = float(getattr(cfg, "gate_event_dedup_settle_window_sec", 0.35))
    secondary_drop_db = float(getattr(cfg, "gate_event_dedup_secondary_drop_db", 6.0))
    primary_t, primary_db = parsed[0]
    clusters = 1
    cluster_t = primary_t
    cluster_db = primary_db
    for time_sec, peak_db in parsed[1:]:
        dt_primary = max(0.0, float(time_sec - primary_t))
        dt_cluster = max(0.0, float(time_sec - cluster_t))
        relative_drop = float(cluster_db - peak_db)
        close_peak = dt_cluster <= max_gap
        weak_settle = dt_primary <= settle_window and relative_drop >= secondary_drop_db
        if close_peak or weak_settle:
            cluster_t = time_sec
            cluster_db = max(cluster_db, peak_db)
            continue
        clusters += 1
        cluster_t = time_sec
        cluster_db = peak_db
    effective = max(1, int(clusters))
    return effective, bool(effective < raw_count)


def _mujoco_stable(metrics: dict[str, Any], cfg: PlaceTaskConfig) -> bool:
    if not _bool(metrics.get("released", False)):
        return False
    if _bool(metrics.get("timeout", False)) or _bool(metrics.get("grasp_failed", False)):
        return False
    if _bool(metrics.get("pre_release_contact", False)) and not _bool(getattr(cfg, "contact_guided_placement", False)):
        return False
    if _release_in_contact(metrics, cfg):
        return False
    failure_flags = [
        "hard_collision",
        "out_of_bounds",
        "too_much_slip",
        "no_table_contact",
    ]
    if not _bool(getattr(cfg, "contact_guided_placement", False)):
        failure_flags.extend(["dropped", "bounced"])
    if any(_bool(metrics.get(flag, False)) for flag in failure_flags):
        return False
    if _float(metrics.get("final_linvel", 1e9), 1e9) > float(cfg.stable_linvel_max):
        return False
    if _float(metrics.get("final_angvel", 1e9), 1e9) > float(cfg.stable_angvel_max):
        return False
    if _float(metrics.get("slip_distance", 1e9), 1e9) > float(cfg.slip_fail_radius):
        return False
    return True


def _mujoco_flat(metrics: dict[str, Any], cfg: PlaceTaskConfig) -> bool:
    if not _mujoco_stable(metrics, cfg):
        return False
    if abs(_float(metrics.get("release_tilt_deg", 1e9), 1e9)) > float(
        _mujoco_flat_limit(
            cfg,
            "gate_mujoco_flat_release_tilt_start_deg",
            "gate_mujoco_flat_release_tilt_deg",
            getattr(cfg, "release_tilt_gate_deg", 8.0),
        )
    ):
        return False
    if _float(metrics.get("slip_distance", metrics.get("xy_slip", 1e9)), 1e9) > float(
        getattr(cfg, "gate_mujoco_flat_slip_max", cfg.success_slip_max)
    ):
        return False
    return True


def _mujoco_flat_limit(
    cfg: PlaceTaskConfig,
    start_name: str,
    final_name: str,
    fallback: float,
) -> float:
    final = float(getattr(cfg, final_name, fallback))
    start = float(getattr(cfg, start_name, final))
    p = float(np.clip(_flat_tighten_progress, 0.0, 1.0))
    return start + (final - start) * p


def _audio_flat_score_limit(cfg: PlaceTaskConfig) -> float:
    start = float(getattr(cfg, "gate_audio_flat_score_start", 1.0))
    target = float(getattr(cfg, "gate_audio_flat_score_target", start))
    p = float(np.clip(_flat_tighten_progress, 0.0, 1.0))
    return float(start + (target - start) * p)


def _mujoco_flat_score(metrics: dict[str, Any], cfg: PlaceTaskConfig) -> float:
    release_tilt = abs(_float(metrics.get("release_tilt_deg", 0.0), 0.0))
    release_good = float(
        getattr(
            cfg,
            "gate_mujoco_flat_release_tilt_deg",
            getattr(cfg, "release_tilt_gate_deg", 8.0),
        )
    )
    release_bad = max(release_good + 1e-6, float(getattr(cfg, "gate_mujoco_flat_release_tilt_bad_deg", 28.0)))
    release_score = 1.0 - float(np.clip((release_tilt - release_good) / (release_bad - release_good), 0.0, 1.0))

    ang_score = 1.0 - _ratio(
        metrics.get("release_angvel", 0.0),
        getattr(cfg, "release_angvel_max", cfg.success_angvel_max),
    )
    lin_score = 1.0 - _ratio(
        metrics.get("release_linvel", 0.0),
        getattr(cfg, "release_linvel_max", cfg.success_linvel_max),
    )
    slip_score = 1.0 - _ratio(
        metrics.get("slip_distance", metrics.get("xy_slip", 0.0)),
        getattr(cfg, "gate_mujoco_flat_slip_max", cfg.success_slip_max),
    )
    motion_score = float(np.clip(0.5 * ang_score + 0.5 * lin_score, 0.0, 1.0))

    release_w = max(0.0, float(getattr(cfg, "gate_mujoco_flat_release_weight", 0.70)))
    motion_w = max(0.0, float(getattr(cfg, "gate_mujoco_flat_motion_weight", 0.25)))
    slip_w = max(0.0, float(getattr(cfg, "gate_mujoco_flat_slip_weight", 0.05)))
    denom = max(1e-6, release_w + motion_w + slip_w)
    score = (release_w * release_score + motion_w * motion_score + slip_w * slip_score) / denom
    return float(np.clip(score, 0.0, 1.0))


def _stable_margin(metrics: dict[str, Any], cfg: PlaceTaskConfig) -> float:
    terms = [
        1.0 - _ratio(metrics.get("final_linvel", 0.0), cfg.stable_linvel_max),
        1.0 - _ratio(metrics.get("final_angvel", 0.0), cfg.stable_angvel_max),
        1.0 - _ratio(metrics.get("slip_distance", 0.0), cfg.slip_fail_radius),
    ]
    return float(np.clip(np.mean(terms), 0.0, 1.0))


def _stable_fail_reason(metrics: dict[str, Any], cfg: PlaceTaskConfig) -> str:
    ordered_flags = [
        "hard_collision",
        "out_of_bounds",
        "too_much_slip",
        "no_table_contact",
    ]
    if not _bool(getattr(cfg, "contact_guided_placement", False)):
        ordered_flags.extend(["dropped", "bounced"])
    for flag in ordered_flags:
        if _bool(metrics.get(flag, False)):
            return flag
    if _release_in_contact(metrics, cfg):
        return "release_in_contact"
    checks = (
        ("final_linvel", metrics.get("final_linvel", 0.0), cfg.stable_linvel_max),
        ("final_angvel", metrics.get("final_angvel", 0.0), cfg.stable_angvel_max),
        ("slip", metrics.get("slip_distance", 0.0), cfg.slip_fail_radius),
    )
    for name, value, limit in checks:
        if _float(value, 0.0) > float(limit):
            return f"{name}_too_high"
    return "mujoco_unstable"


def _mujoco_flat_fail_reason(metrics: dict[str, Any], cfg: PlaceTaskConfig) -> str:
    if not _mujoco_stable(metrics, cfg):
        return _stable_fail_reason(metrics, cfg)
    checks = (
        (
            "release_tilt",
            abs(_float(metrics.get("release_tilt_deg", 0.0), 0.0)),
            _mujoco_flat_limit(
                cfg,
                "gate_mujoco_flat_release_tilt_start_deg",
                "gate_mujoco_flat_release_tilt_deg",
                getattr(cfg, "release_tilt_gate_deg", 8.0),
            ),
        ),
        (
            "slip",
            _float(metrics.get("slip_distance", metrics.get("xy_slip", 0.0)), 0.0),
            getattr(cfg, "gate_mujoco_flat_slip_max", cfg.success_slip_max),
        ),
    )
    for name, value, limit in checks:
        if float(value) > float(limit):
            return f"{name}_not_flat"
    return "mujoco_not_flat"


def _audio_flat_fail_reason(event_count: int, flat_score: float = 0.0, limit: float = 1.0) -> str:
    if event_count <= 0:
        return "zero_audio_events"
    if event_count == 1:
        return "audio_flat_score_high" if float(flat_score) > float(limit) else "audio_not_flat"
    if event_count == 2:
        return "two_audio_events"
    if event_count == 3:
        return "three_audio_events"
    return "many_audio_events"


def _impact_loudness_fail_reason(loudness_score: float, cfg: PlaceTaskConfig) -> str:
    gentle_min = float(getattr(cfg, "gate_gentle_loudness_min", 0.75))
    score = float(np.clip(loudness_score, 0.0, 1.0))
    if score >= max(0.0, gentle_min - 0.15):
        return "impact_slightly_too_loud"
    if score >= 0.25:
        return "impact_too_loud"
    return "impact_very_loud"


def _release_in_contact(metrics: dict[str, Any], cfg: PlaceTaskConfig) -> bool:
    if _bool(metrics.get("gentle_touchdown_release", False)):
        return False
    contact_count = _int(metrics.get("release_contact_count", 0), 0)
    if contact_count <= 0:
        return False
    force = _float(metrics.get("release_contact_force", 0.0), 0.0)
    penetration = _float(metrics.get("release_contact_penetration", 0.0), 0.0)
    return bool(
        force > float(getattr(cfg, "release_contact_force_max", 0.0))
        or penetration > float(getattr(cfg, "release_contact_penetration_max", 0.0))
    )


def _early_release(metrics: dict[str, Any], release_t: float, cfg: PlaceTaskConfig) -> bool:
    if _bool(metrics.get("early_release", False)):
        return True
    if not _bool(metrics.get("released", False)):
        return False
    min_time = float(getattr(cfg, "min_release_time_s", 0.0))
    return bool(min_time > 0.0 and float(release_t) < min_time)


def _late_release(metrics: dict[str, Any], release_t: float, cfg: PlaceTaskConfig) -> bool:
    if not _bool(metrics.get("released", False)):
        return False
    max_time = float(getattr(cfg, "gate_max_release_time_s", 0.0))
    if max_time <= 0.0:
        return False
    return bool(float(release_t) > max_time)


def _release_too_fast(metrics: dict[str, Any], cfg: PlaceTaskConfig) -> bool:
    if _bool(metrics.get("release_too_fast", False)):
        return True
    if not _bool(metrics.get("released", False)):
        return False
    linvel = _float(metrics.get("release_linvel", 0.0), 0.0)
    angvel = _float(metrics.get("release_angvel", 0.0), 0.0)
    return bool(
        linvel > float(getattr(cfg, "release_linvel_max", 1e9))
        or angvel > float(getattr(cfg, "release_angvel_max", 1e9))
    )


def _invalid_reason(
    released: bool,
    timeout: bool,
    grasp_failed: bool,
    pre_release_contact: bool,
    release_in_contact: bool = False,
    early_release: bool = False,
    late_release: bool = False,
    release_too_fast: bool = False,
) -> str:
    if grasp_failed:
        return "grasp_failed"
    if timeout:
        return "timeout"
    if pre_release_contact:
        return "pre_release_contact"
    if release_in_contact:
        return "release_in_contact"
    if early_release:
        return "early_release"
    if late_release:
        return "late_release"
    if release_too_fast:
        return "release_too_fast"
    if not released:
        return "no_release"
    return "invalid_release"


def _gate_range(cfg: PlaceTaskConfig, gate_level: int) -> tuple[float, float]:
    ranges = getattr(cfg, "gate_reward_ranges", DEFAULT_GATE_RANGES)
    try:
        lo, hi = ranges[gate_level]
        return float(lo), float(hi)
    except Exception:
        return DEFAULT_GATE_RANGES[gate_level]


def _gate_base(cfg: PlaceTaskConfig, gate_level: int) -> float:
    if gate_level == 4 and _bool(getattr(cfg, "gate_g5_refine", False)):
        return float(getattr(cfg, "gate_g5_refine_base", 16.0))
    bases = getattr(cfg, "gate_reward_bases", DEFAULT_GATE_BASES)
    try:
        return float(bases[gate_level])
    except Exception:
        return float(DEFAULT_GATE_BASES[gate_level])


def _post_release_bounce_mm(metrics: dict[str, Any]) -> float:
    final_gap = _float(metrics.get("final_root_gap", 0.0), 0.0)
    max_gap = _float(metrics.get("max_post_release_root_gap", final_gap), final_gap)
    return float(max(0.0, max_gap - final_gap) * 1000.0)


def _drop_height_mm(metrics: dict[str, Any], collision: dict[str, Any]) -> float:
    if collision.get("drop_height_mm") is not None:
        return max(0.0, _float(collision.get("drop_height_mm"), 0.0))
    if metrics.get("release_root_gap") is not None:
        return max(0.0, 1000.0 * _float(metrics.get("release_root_gap"), 0.0))
    return 0.0


def _height_gradient_adjustment(
    gate_level: int,
    metrics: dict[str, Any],
    collision: dict[str, Any],
    cfg: PlaceTaskConfig,
) -> tuple[float, float]:
    if not _bool(getattr(cfg, "gate_use_height_gradient", False)):
        return 0.0, 0.0
    drop_mm = _drop_height_mm(metrics, collision)
    if gate_level == 0 and _bool(metrics.get("released", False)):
        invalid_mm = float(getattr(cfg, "gate_invalid_drop_height_mm", 80.0))
        upper_mm = float(getattr(cfg, "gate_height_gradient_upper_mm", 120.0))
        if drop_mm <= invalid_mm:
            return 0.0, 0.0
        t = float(np.clip((drop_mm - invalid_mm) / max(upper_mm - invalid_mm, 1e-6), 0.0, 1.0))
        margin = float(getattr(cfg, "gate_g0_height_margin_max", 1.8)) * (1.0 - t)
        penalty = float(getattr(cfg, "gate_g0_height_penalty_max", 2.0)) * t
        return float(margin), float(penalty)
    if gate_level == 2:
        target_mm = float(getattr(cfg, "gate_target_drop_height_mm", 30.0))
        max_flat_mm = float(getattr(cfg, "gate_max_flat_drop_height_mm", 45.0))
        invalid_mm = float(getattr(cfg, "gate_invalid_drop_height_mm", 80.0))
        if drop_mm <= target_mm:
            return float(getattr(cfg, "gate_g2_height_margin_max", 1.6)), 0.0
        t = float(np.clip((drop_mm - target_mm) / max(invalid_mm - target_mm, 1e-6), 0.0, 1.0))
        margin = float(getattr(cfg, "gate_g2_height_margin_max", 1.6)) * (1.0 - t)
        penalty = float(getattr(cfg, "gate_g2_height_penalty_max", 1.2)) * t
        if drop_mm <= max_flat_mm:
            penalty *= 0.5
        return float(margin), float(penalty)
    return 0.0, 0.0


def _release_quality_penalty(metrics: dict[str, Any], collision: dict[str, Any], cfg: PlaceTaskConfig) -> float:
    penalty = 0.0
    release_t = _float(collision.get("release_t", metrics.get("release_t", 0.0)), 0.0)
    min_t = float(getattr(cfg, "min_release_time_s", 0.0))
    if _bool(metrics.get("released", False)) and min_t > 0.0 and release_t > 0.0 and release_t < min_t:
        scale = float(np.clip((min_t - release_t) / max(min_t, 1e-6), 0.0, 1.0))
        penalty += float(getattr(cfg, "gate_early_release_penalty", 0.4)) * scale
    linvel = _float(metrics.get("release_linvel", 0.0), 0.0)
    angvel = _float(metrics.get("release_angvel", 0.0), 0.0)
    lin_limit = float(getattr(cfg, "release_linvel_max", 1e9))
    ang_limit = float(getattr(cfg, "release_angvel_max", 1e9))
    lin_over = max(0.0, linvel / max(lin_limit, 1e-6) - 1.0)
    ang_over = max(0.0, angvel / max(ang_limit, 1e-6) - 1.0)
    speed_over = float(np.clip(max(lin_over, ang_over), 0.0, 1.0))
    penalty += float(getattr(cfg, "gate_release_speed_penalty", 0.4)) * speed_over
    return float(penalty)


def _loudness_score(impact_db: float, cfg: PlaceTaskConfig) -> float:
    return float(
        1.0
        - np.clip(
            (impact_db - float(cfg.audio_gentle_db))
            / max(float(cfg.audio_hard_db) - float(cfg.audio_gentle_db), 1e-6),
            0.0,
            1.0,
        )
    )


def _gentle_score(loudness_score: float, tail_quiet_score: float, cfg: PlaceTaskConfig) -> float:
    """Gentle = 90% impact loudness + 10% tail quietness.

    Loudness is the primary soft-contact signal; the tail term penalizes
    post-impact ringing/rolling. Must match audio_reward._audio_reward_from_stats.
    """
    w_loud = float(getattr(cfg, "gentle_loudness_weight", 0.90))
    w_tail = float(getattr(cfg, "gentle_tail_weight", 0.10))
    return float(w_loud * float(loudness_score) + w_tail * float(tail_quiet_score))


def _tail_quiet_score(tail_db: float, cfg: PlaceTaskConfig) -> float:
    return float(
        1.0
        - np.clip(
            (tail_db - float(cfg.audio_tail_quiet_db))
            / max(float(cfg.audio_tail_loud_db) - float(cfg.audio_tail_quiet_db), 1e-6),
            0.0,
            1.0,
        )
    )


def _ratio(value: Any, limit: float) -> float:
    return float(np.clip(_float(value, 0.0) / max(float(limit), 1e-6), 0.0, 1.0))


def _float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _bool(value: Any) -> bool:
    return bool(value)
