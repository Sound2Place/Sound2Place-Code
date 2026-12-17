"""Dependency-free implementation of the Sound2Place audio reward equations."""

from __future__ import annotations


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def compute_paper_audio_reward(
    *,
    event_count: int,
    impact_db: float,
    tail_db: float,
    min_valid_impact_db: float,
    impact_low_db: float,
    impact_high_db: float,
    tail_low_db: float,
    tail_high_db: float,
    alpha: float,
    reward_clip_min: float = -12.0,
    reward_clip_max: float = 20.0,
) -> dict[str, float | bool]:
    """Evaluate the contact-audio reward.

    ``*_low_db`` is the quiet anchor and ``*_high_db`` the loud anchor.
    The reward terms are summed first, then the transition reward is clipped to [-12, 20] before replay insertion.
    """
    valid = bool(int(event_count) > 0 and float(impact_db) >= float(min_valid_impact_db))
    gate = float(valid)
    s_impact = gate * _clip01(
        (float(impact_high_db) - float(impact_db))
        / max(float(impact_high_db) - float(impact_low_db), 1e-12)
    )
    s_tail = gate * _clip01(
        (float(tail_high_db) - float(tail_db))
        / max(float(tail_high_db) - float(tail_low_db), 1e-12)
    )
    alpha = _clip01(alpha)
    s_gentle = alpha * s_impact + (1.0 - alpha) * s_tail
    r_gentle = 10.0 * (2.0 * s_gentle - 1.0)
    r_stable = 10.0 * gate * float(int(event_count) == 1)
    p_tail = 10.0 * gate * (1.0 - s_tail)
    p_invalid = 6.0 * (1.0 - gate)
    reward_unclipped = r_gentle + r_stable - p_tail - p_invalid
    reward = max(float(reward_clip_min), min(float(reward_clip_max), reward_unclipped))
    return {
        "audio_valid": valid,
        "audio_validity_gate": gate,
        "impact_score": s_impact,
        "tail_score": s_tail,
        "gentleness_score": s_gentle,
        "stability_score": gate * float(int(event_count) == 1),
        "r_gentle": r_gentle,
        "r_stable": r_stable,
        "p_tail": p_tail,
        "p_invalid": p_invalid,
        "reward_unclipped": reward_unclipped,
        "reward": reward,
    }
