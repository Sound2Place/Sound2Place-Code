"""
Collision conditioning tensors for MMAudio.

Converts collision parameters (contact time, velocity, drop height, RMS loudness, etc.)
into frame-level conditioning signals aligned to the audio latent sequence.

Supports **multiple collision events per sample** (e.g., an object bouncing on a surface).
Each event contributes its own onset pulse and event window; overlapping events
are superposed in the power domain.

Collision parameters can come from:
  - MuJoCo physics simulation (info.json with peak_force, impulse, etc.)
  - Real audio RMS detection (collision_info.json with rms_peak, rms_norm)

The current real-data path can use a compact 3-channel collision_f:
  0. onset pulse
  1. height norm
  2. RMS/event-strength norm

The legacy 6-channel layout is still supported for old checkpoints:
  0. onset pulse
  1. velocity norm
  2. height norm
  3. energy log
  4. impulse norm
  5. peak force norm
"""

import math
from typing import Dict, List, Optional, Union

import torch
from torch import Tensor

# ── Constants ────────────────────────────────────────────────────────────────
SETTLE_VIDEO_SEC = 3.0          # seconds of video after release
HEIGHT_REF_MM = 180.0           # reference drop height for normalisation
IMPULSE_REF = 0.1               # reference impulse for log1p scaling
FORCE_REF = 10.0                # reference peak force for log1p scaling
ENERGY_REF = 0.01               # reference energy for impact score
MIN_LOUD_DB = -26.0             # floor for loudness normalisation (model training)
MAX_LOUD_DB = -4.4              # ceiling for loudness normalisation (model training)
SHORT_EVENT_DURATION_SEC = 0.08
ONSET_SIGMA_TOKENS = 2.0
PRIMARY_MIN_RMS_NORM = 0.15
REAL_EVENT_MIN_RMS_NORM = 0.12
REAL_EVENT_MIN_RMS_PEAK = 0.02
SIM_EVENT_MIN_PEAK_FORCE_REL = 0.08
MIN_EVENT_GAP_SEC = 0.055

# Generic physical height-to-loudness prior (only used if a legacy loudness-conditioned
# mode is explicitly requested; unused by the paper's 2-channel ReCAudio + ELC pipeline).
def _time_to_token(t_sec: float, duration_sec: float, latent_seq_len: int) -> int:
    """Convert a time in seconds to a latent-sequence token index."""
    token = int(t_sec / (duration_sec / latent_seq_len))
    return max(0, min(token, latent_seq_len - 1))


def _gaussian_pulse(seq_len: int, centre: int, sigma: float) -> Tensor:
    """1-D Gaussian centred at *centre* with width *sigma* (in tokens)."""
    idx = torch.arange(seq_len, dtype=torch.float32)
    pulse = torch.exp(-0.5 * ((idx - centre) / max(sigma, 1e-6)) ** 2)
    return pulse


def _target_db_from_height(drop_height_mm: float) -> float:
    """Monotonic sqrt-height fallback loudness proxy (unused by 2-ch ReCAudio)."""
    h_norm = max(0.0, min(float(drop_height_mm) / HEIGHT_REF_MM, 1.0))
    db = MIN_LOUD_DB + (MAX_LOUD_DB - MIN_LOUD_DB) * math.sqrt(h_norm)
    return max(MIN_LOUD_DB, min(MAX_LOUD_DB, db))


def _loud_norm_from_db(target_db: float) -> float:
    loud_norm = (target_db - MIN_LOUD_DB) / (MAX_LOUD_DB - MIN_LOUD_DB)
    return max(0.0, min(loud_norm, 1.0))


def _target_loud_norm_from_height(drop_height_mm: float) -> float:
    return _loud_norm_from_db(_target_db_from_height(drop_height_mm))


def _scale_db_by_relative_strength(target_db: float, relative_strength: float) -> float:
    rel = max(0.10, min(float(relative_strength), 1.0))
    scaled_db = target_db + 10.0 * math.log10(rel + 1e-8)
    return max(MIN_LOUD_DB, min(MAX_LOUD_DB, scaled_db))


def _event_float(event: Dict, key: str, default: float = 0.0) -> float:
    try:
        return float(event.get(key, default))
    except (TypeError, ValueError):
        return default


def _rms_norm_for_condition(event: Dict, fallback: float = 1.0) -> float:
    """Return the RMS-like event-strength used by the 3-channel conditioning.

    Real-data labels provide rms_norm directly. Synthetic or hand-written JSON
    may not have it, so use a caller-provided fallback instead of depending on
    unavailable physics fields.
    """
    rms_norm = _event_float(event, "rms_norm", 0.0)
    if rms_norm > 0.0:
        return max(0.0, min(rms_norm, 1.0))
    return max(0.0, min(float(fallback), 1.0))


def _sort_events_by_start(collision_events: List[Dict], duration_sec: float) -> List[Dict]:
    valid_events = []
    for event in collision_events:
        start_t = _event_float(event, "start_t", -1.0)
        end_t = _event_float(event, "end_t", start_t)
        if start_t < 0.0 or start_t > duration_sec:
            continue
        if end_t < 0.0:
            continue
        valid_events.append(event)
    return sorted(valid_events, key=lambda e: _event_float(e, "start_t", 0.0))


def _has_real_audio_measure(event: Dict) -> bool:
    return "rms_norm" in event or "rms_peak" in event


def _event_strength(event: Dict) -> float:
    rms_norm = _event_float(event, "rms_norm", 0.0)
    if rms_norm > 0.0:
        return rms_norm
    peak_force = _event_float(event, "peak_force", 0.0)
    if peak_force > 0.0:
        return peak_force
    impulse = _event_float(event, "impulse", 0.0)
    if impulse > 0.0:
        return impulse
    return abs(_event_float(event, "contact_vel", 0.0))


def _is_credible_real_audio_event(event: Dict) -> bool:
    """Reject very weak RMS detections while keeping quiet later bounces."""
    rms_norm = _event_float(event, "rms_norm", 0.0)
    rms_peak = _event_float(event, "rms_peak", 0.0)
    return rms_norm >= REAL_EVENT_MIN_RMS_NORM and rms_peak >= REAL_EVENT_MIN_RMS_PEAK


def _filter_credible_events(collision_events: List[Dict], duration_sec: float) -> List[Dict]:
    """Keep all credible impacts, not just the first or strongest event.

    Real-audio labels are RMS detections, so weak peaks below the adaptive
    detector floor are treated as noise. Simulation labels use peak force as the
    event-existence signal because accumulated impulse overweights long contact
    or rolling segments. Events closer than MIN_EVENT_GAP_SEC are merged by
    keeping the stronger candidate.
    """
    events = _sort_events_by_start(collision_events, duration_sec)
    if not events:
        return []

    has_real_audio = any(_has_real_audio_measure(e) for e in events)
    if has_real_audio:
        filtered = [e for e in events if _is_credible_real_audio_event(e)]
    else:
        max_force = max(_event_float(e, "peak_force", 0.0) for e in events)
        if max_force > 0.0:
            min_force = max_force * SIM_EVENT_MIN_PEAK_FORCE_REL
            filtered = [e for e in events if _event_float(e, "peak_force", 0.0) >= min_force]
        else:
            filtered = events

    if not filtered:
        filtered = [max(events, key=_event_strength)]

    merged: List[Dict] = []
    for event in filtered:
        if not merged:
            merged.append(event)
            continue
        start_t = _event_float(event, "start_t", 0.0)
        prev_start_t = _event_float(merged[-1], "start_t", 0.0)
        if start_t - prev_start_t < MIN_EVENT_GAP_SEC:
            if _event_strength(event) > _event_strength(merged[-1]):
                merged[-1] = event
        else:
            merged.append(event)
    return merged


def _select_primary_event_index(collision_events: List[Dict]) -> int:
    """Return the first valid event in the already filtered, time-sorted Tc."""
    if not collision_events:
        return -1
    return 0


def _relative_event_strength(event: Dict, primary_event: Dict) -> float:
    rms = _event_float(event, "rms_norm", 0.0)
    primary_rms = _event_float(primary_event, "rms_norm", 0.0)
    if rms > 0.0 and primary_rms > 0.0:
        return rms / max(primary_rms, 1e-6)

    force = _event_float(event, "peak_force", 0.0)
    primary_force = _event_float(primary_event, "peak_force", 0.0)
    if force > 0.0 and primary_force > 0.0:
        return force / max(primary_force, 1e-6)

    impulse = _event_float(event, "impulse", 0.0)
    primary_impulse = _event_float(primary_event, "impulse", 0.0)
    if impulse > 0.0 and primary_impulse > 0.0:
        return impulse / max(primary_impulse, 1e-6)

    return 1.0


# ── Single-event builder (internal) ──────────────────────────────────────────

def _build_single_event(
    contact_t: float,
    settle_t: float,
    abs_vel: float,
    drop_height_mm: float,
    normal_impulse: float,
    peak_normal_force: float,
    effective_mass: float,
    latent_seq_len: int,
    duration_sec: float,
    collision_dim: int,
    rms_norm: float = 0.0,
) -> Dict[str, Tensor]:
    """Build tensors for a **single** collision event.

    Returns dict with keys: collision_f, onset_pulse, event_mask, event_env,
    contact_token, event_end_token.
    """

    contact_token = _time_to_token(contact_t, duration_sec, latent_seq_len)
    event_end_t = min(max(contact_t, 0.0) + SHORT_EVENT_DURATION_SEC, duration_sec)
    event_end_token = max(
        contact_token,
        _time_to_token(event_end_t, duration_sec, latent_seq_len),
    )
    event_duration_tokens = max(event_end_token - contact_token, 1)

    # Gaussian onset pulse
    onset_pulse = _gaussian_pulse(latent_seq_len, contact_token, ONSET_SIGMA_TOKENS)

    # Normalised quantities
    vel_norm = math.log1p(abs_vel)
    height_norm = max(0.0, min(drop_height_mm / HEIGHT_REF_MM, 1.0))
    rms_norm = max(0.0, min(float(rms_norm), 1.0))
    energy = 0.5 * effective_mass * abs_vel ** 2 if effective_mass > 0 else abs_vel ** 2
    energy_log = math.log1p(energy)
    impulse_norm = math.log1p(normal_impulse / IMPULSE_REF) if normal_impulse > 0 else 0.0
    force_norm = math.log1p(peak_normal_force / FORCE_REF) if peak_normal_force > 0 else 0.0

    # Event mask
    event_mask = torch.zeros(latent_seq_len, dtype=torch.float32)
    event_mask[contact_token:event_end_token + 1] = 1.0

    # collision_f channels
    collision_f = torch.zeros(latent_seq_len, collision_dim, dtype=torch.float32)
    if collision_dim > 0:
        collision_f[:, 0] = onset_pulse
    if collision_dim == 3:
        collision_f[contact_token:event_end_token + 1, 1] = height_norm
        collision_f[contact_token:event_end_token + 1, 2] = rms_norm
    elif collision_dim >= 6:
        collision_f[contact_token:event_end_token + 1, 1] = vel_norm
        collision_f[contact_token:event_end_token + 1, 2] = height_norm
        collision_f[contact_token:event_end_token + 1, 3] = energy_log
        collision_f[contact_token:event_end_token + 1, 4] = impulse_norm
        collision_f[contact_token:event_end_token + 1, 5] = force_norm
    elif collision_dim > 1:
        # Minimal fallback for experiments with fewer channels.
        collision_f[contact_token:event_end_token + 1, 1] = height_norm

    # Exponential decay envelope
    tau = max(0.3 * event_duration_tokens, 1.0)
    idx = torch.arange(latent_seq_len, dtype=torch.float32)
    decay = torch.exp(-(idx - contact_token) / tau)
    decay[idx < contact_token] = 0.0
    event_env = decay

    # Impact score (scalar)
    E = 0.5 * effective_mass * abs_vel ** 2 if effective_mass > 0 else abs_vel ** 2
    if collision_dim == 3:
        impact_score_val = _target_loud_norm_from_height(drop_height_mm) + 0.1 * rms_norm
    else:
        impact_score_val = _target_loud_norm_from_height(drop_height_mm) + 0.1 * impulse_norm

    # Target loudness follows the empirical drop-height loudness curve.
    target_db = _target_db_from_height(drop_height_mm)
    loud_norm = _loud_norm_from_db(target_db)

    target_loud_db_norm = torch.zeros(latent_seq_len, dtype=torch.float32)
    target_loud_db_norm[contact_token:event_end_token + 1] = loud_norm

    return {
        "collision_f": collision_f,
        "onset_pulse": onset_pulse,
        "event_mask": event_mask,
        "event_env": event_env,
        "target_loud_db_norm": target_loud_db_norm,
        "impact_score_val": impact_score_val,
        "contact_token": contact_token,
        "event_end_token": event_end_token,
    }


# ── Public: single-event API (kept for backward compat) ─────────────────────

def build_collision_controls(
    collision_params: Union[Dict, Tensor],
    latent_seq_len: int = 345,
    duration_sec: float = 8.0,
    collision_dim: int = 6,
) -> Dict[str, Tensor]:
    """Build collision conditioning tensors from a **single** collision event.

    Parameters
    ----------
    collision_params : dict
        Must contain: contact_t, abs_vel, drop_height_mm, settle_t,
        release_t, and optionally normal_impulse, peak_normal_force,
        effective_mass.
    latent_seq_len : int
    duration_sec : float
    collision_dim : int

    Returns
    -------
    dict[str, Tensor]
    """
    if isinstance(collision_params, Tensor):
        raise TypeError("collision_params must be a dict; raw tensor input is not supported.")

    contact_t = float(collision_params["contact_t"])
    abs_vel = float(collision_params["abs_vel"])
    drop_height_mm = float(collision_params["drop_height_mm"])
    settle_t = float(collision_params["settle_t"])
    normal_impulse = float(collision_params.get("normal_impulse", 0.0))
    peak_normal_force = float(collision_params.get("peak_normal_force", 0.0))
    effective_mass = float(collision_params.get("effective_mass", 0.0))
    rms_norm = float(collision_params.get("rms_norm", 1.0))

    result = _build_single_event(
        contact_t=contact_t,
        settle_t=settle_t,
        abs_vel=abs_vel,
        drop_height_mm=drop_height_mm,
        normal_impulse=normal_impulse,
        peak_normal_force=peak_normal_force,
        effective_mass=effective_mass,
        latent_seq_len=latent_seq_len,
        duration_sec=duration_sec,
        collision_dim=collision_dim,
        rms_norm=rms_norm,
    )

    loudness_target_scalar = _loud_norm_from_db(_target_db_from_height(drop_height_mm))

    return {
        "collision_f": result["collision_f"],
        "event_onset": result["onset_pulse"].unsqueeze(-1),
        "event_mask": result["event_mask"].unsqueeze(-1),
        "event_env": result["event_env"].unsqueeze(-1),
        "target_loud_db_norm": result["target_loud_db_norm"].unsqueeze(-1),
        "impact_score": torch.tensor([result["impact_score_val"]], dtype=torch.float32),
        "primary_event_mask": result["event_mask"].unsqueeze(-1),
        "primary_target_loud_db_norm": result["target_loud_db_norm"].unsqueeze(-1),
        "primary_impact_score": torch.tensor([result["impact_score_val"]], dtype=torch.float32),
        "loudness_target_scalar": torch.tensor([loudness_target_scalar], dtype=torch.float32),
    }


# ── Public: multi-event API ──────────────────────────────────────────────────

def build_collision_controls_multi(
    collision_events: List[Dict],
    drop_height_mm_global: float,
    effective_mass: float,
    latent_seq_len: int = 345,
    duration_sec: float = 3.0,
    collision_dim: int = 6,
) -> Dict[str, Tensor]:
    """Build collision conditioning tensors from **multiple** collision events.

    Each event in *collision_events* should have keys:
        start_t, end_t, peak_force, impulse, contact_vel

    Events are superposed: onset pulses are summed (clamped to 1.0),
    event masks are unioned, collision_f channels are max-pooled per token.

    Parameters
    ----------
    collision_events : list[dict]
        List of per-event dicts from info.json ``collision_events``.
    drop_height_mm_global : float
        Global drop height for this sample (used for height channel
        and target loudness).
    effective_mass : float
        Object mass in kg.
    latent_seq_len : int
    duration_sec : float
    collision_dim : int

    Returns
    -------
    dict[str, Tensor]
        collision_f, event_onset, event_mask, event_env,
        target_loud_db_norm, impact_score
    """

    collision_events = _filter_credible_events(collision_events, duration_sec)

    if not collision_events:
        # No events → return zeros (silence sample)
        zero_mask = torch.zeros(latent_seq_len, 1, dtype=torch.float32)
        return {
            "collision_f": torch.zeros(latent_seq_len, collision_dim, dtype=torch.float32),
            "event_onset": zero_mask.clone(),
            "event_mask": zero_mask.clone(),
            "event_env": zero_mask.clone(),
            "target_loud_db_norm": zero_mask.clone(),
            "impact_score": torch.tensor([0.0], dtype=torch.float32),
            "primary_event_mask": zero_mask.clone(),
            "primary_target_loud_db_norm": zero_mask.clone(),
            "primary_impact_score": torch.tensor([0.0], dtype=torch.float32),
            "loudness_target_scalar": torch.tensor([0.0], dtype=torch.float32),
        }

    # Accumulate per-event contributions
    combined_collision_f = torch.zeros(latent_seq_len, collision_dim, dtype=torch.float32)
    combined_onset = torch.zeros(latent_seq_len, dtype=torch.float32)
    combined_mask = torch.zeros(latent_seq_len, dtype=torch.float32)
    combined_env = torch.zeros(latent_seq_len, dtype=torch.float32)
    combined_loud = torch.zeros(latent_seq_len, dtype=torch.float32)
    max_impact_score = 0.0

    primary_event_idx = _select_primary_event_index(collision_events)
    primary_event = collision_events[primary_event_idx] if primary_event_idx >= 0 else collision_events[0]
    primary_result = None
    primary_impact_score_val = 0.0

    for event_idx, ev in enumerate(collision_events):
        start_t = float(ev["start_t"])
        end_t = float(ev["end_t"])
        peak_force = float(ev.get("peak_force", 0.0))
        impulse = float(ev.get("impulse", 0.0))
        contact_vel = float(ev.get("contact_vel", 0.0))
        abs_vel = abs(contact_vel)
        # Primary is only used for scalar loudness/impact losses. All credible
        # events keep full onset and event-window supervision for timing.
        rel_strength = _relative_event_strength(ev, primary_event)
        ev_rms_norm = _rms_norm_for_condition(ev, fallback=rel_strength)
        main_target_db = _target_db_from_height(drop_height_mm_global)
        ev_target_db = _scale_db_by_relative_strength(main_target_db, rel_strength)
        ev_loud_norm = _loud_norm_from_db(ev_target_db)
        ev_height_mm = drop_height_mm_global

        result = _build_single_event(
            contact_t=start_t,
            settle_t=end_t,
            abs_vel=abs_vel,
            drop_height_mm=ev_height_mm,
            normal_impulse=impulse,
            peak_normal_force=peak_force,
            effective_mass=effective_mass,
            latent_seq_len=latent_seq_len,
            duration_sec=duration_sec,
            collision_dim=collision_dim,
            rms_norm=ev_rms_norm,
        )
        result["target_loud_db_norm"] = result["event_mask"] * ev_loud_norm
        if collision_dim == 3:
            result["impact_score_val"] = ev_loud_norm + 0.1 * ev_rms_norm
        else:
            result["impact_score_val"] = ev_loud_norm + 0.1 * (
                math.log1p(impulse / IMPULSE_REF) if impulse > 0 else 0.0)

        # Superpose onset pulses (sum, later clamped)
        combined_onset += result["onset_pulse"]

        # Union event masks
        combined_mask = torch.max(combined_mask, result["event_mask"])

        # Superpose envelopes (sum, later clamped)
        combined_env += result["event_env"]

        # collision_f: channel 0 = onset (set after accumulation).
        # Other channels are max-pooled per token.
        for ch in range(1, collision_dim):
            combined_collision_f[:, ch] = torch.max(
                combined_collision_f[:, ch], result["collision_f"][:, ch])

        # Loudness: take max across overlapping events at each token position
        combined_loud = torch.max(combined_loud, result["target_loud_db_norm"])

        # Impact score: take the maximum across all events
        max_impact_score = max(max_impact_score, result["impact_score_val"])

        if event_idx == primary_event_idx:
            primary_result = result
            primary_impact_score_val = result["impact_score_val"]

    # Clamp onset to [0, 1]
    combined_onset = combined_onset.clamp(max=1.0)

    # Clamp envelope to [0, 1]
    combined_env = combined_env.clamp(max=1.0)

    # Set channel 0 to combined onset
    combined_collision_f[:, 0] = combined_onset

    if primary_result is None:
        primary_mask = torch.zeros(latent_seq_len, dtype=torch.float32)
        primary_loud = torch.zeros(latent_seq_len, dtype=torch.float32)
    else:
        primary_mask = primary_result["event_mask"]
        primary_loud = primary_result["target_loud_db_norm"]

    loudness_target_scalar = _loud_norm_from_db(_target_db_from_height(drop_height_mm_global))

    return {
        "collision_f": combined_collision_f,
        "event_onset": combined_onset.unsqueeze(-1),
        "event_mask": combined_mask.unsqueeze(-1),
        "event_env": combined_env.unsqueeze(-1),
        "target_loud_db_norm": combined_loud.unsqueeze(-1),
        "impact_score": torch.tensor([max_impact_score], dtype=torch.float32),
        "primary_event_mask": primary_mask.unsqueeze(-1),
        "primary_target_loud_db_norm": primary_loud.unsqueeze(-1),
        "primary_impact_score": torch.tensor([primary_impact_score_val], dtype=torch.float32),
        "loudness_target_scalar": torch.tensor([loudness_target_scalar], dtype=torch.float32),
    }


# ── Public: from info.json ───────────────────────────────────────────────────

def build_collision_controls_from_info_json(
    info_dict: Dict,
    latent_seq_len: int = 345,
    duration_sec: float = 8.0,
    collision_dim: int = 6,
) -> Dict[str, Tensor]:
    """Extract collision parameters from an info.json dictionary and build controls.

    Supports two formats:
      1. **Multi-event** (preferred): info.json has a ``collision_events`` list.
         Each event dict has start_t, end_t, peak_force, impulse, contact_vel.
      2. **Single-event** (legacy): info.json has flat contact_t, abs_vel, etc.

    Parameters
    ----------
    info_dict : dict
        Parsed contents of an ``info.json`` file.
    latent_seq_len, duration_sec, collision_dim
        Forwarded to builders.

    Returns
    -------
    dict[str, Tensor]
    """

    src = info_dict.get("collision", info_dict)

    # ── Multi-event path ───────────────────────────────────────────────
    collision_events = src.get("collision_events", None)
    if collision_events and isinstance(collision_events, list) and len(collision_events) > 0:
        drop_height_mm = float(src.get("drop_height_mm", src.get("drop_height", 0.0)))
        effective_mass = float(src.get("effective_mass", src.get("object_mass", 0.0)))

        return build_collision_controls_multi(
            collision_events=collision_events,
            drop_height_mm_global=drop_height_mm,
            effective_mass=effective_mass,
            latent_seq_len=latent_seq_len,
            duration_sec=duration_sec,
            collision_dim=collision_dim,
        )

    # ── Single-event fallback ──────────────────────────────────────────
    collision_params = {
        "contact_t": float(src.get("contact_t", src.get("contact_time", 0.0))),
        "abs_vel": float(src.get("abs_vel", src.get("absolute_velocity",
                        abs(float(src.get("contact_vel", 0.0)))))),
        "drop_height_mm": float(src.get("drop_height_mm", src.get("drop_height", 0.0))),
        "settle_t": float(src.get("settle_t", src.get("settle_time", 0.0))),
        "release_t": float(src.get("release_t", src.get("release_time", 0.0))),
        "normal_impulse": float(src.get("normal_impulse", 0.0)),
        "peak_normal_force": float(src.get("peak_normal_force", 0.0)),
        "effective_mass": float(src.get("effective_mass", src.get("object_mass", 0.0))),
    }

    return build_collision_controls(
        collision_params,
        latent_seq_len=latent_seq_len,
        duration_sec=duration_sec,
        collision_dim=collision_dim,
    )
