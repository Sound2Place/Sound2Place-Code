"""Collision-specific loss functions for MMAudio fine-tuning."""

import math
import torch
import torch.nn.functional as F


def focal_bce_onset(onset_logits: torch.Tensor, event_onset: torch.Tensor,
                    gamma: float = 2.0) -> torch.Tensor:
    """
    Focal BCE loss for onset detection.

    onset_logits: (B, N, 1) — raw logits from onset_head
    event_onset:  (B, N, 1) — Gaussian onset target [0,1]
    gamma: focal loss exponent

    Weight positive samples 9x (weight = 1 + 8 * event_onset).
    Return scalar mean loss.
    """
    # Per-element positive weight: ranges from 1 (background) to 9 (peak onset)
    pos_weight = 1.0 + 8.0 * event_onset  # (B, N, 1)

    # Numerically stable BCE per element (no reduction)
    bce = F.binary_cross_entropy_with_logits(
        onset_logits, event_onset, reduction='none'
    )  # (B, N, 1)

    # Predicted probability for focal modulation
    p_t = torch.sigmoid(onset_logits)
    # p_t for the *correct* class
    p_t = event_onset * p_t + (1.0 - event_onset) * (1.0 - p_t)

    # Focal factor: down-weight easy examples
    focal_factor = (1.0 - p_t) ** gamma  # (B, N, 1)

    loss = focal_factor * pos_weight * bce  # (B, N, 1)

    return loss.mean()


def huber_loudness(loudness_pred: torch.Tensor, target_loud_db_norm: torch.Tensor,
                   event_mask: torch.Tensor, delta: float = 0.5) -> torch.Tensor:
    """
    Huber loss for loudness, masked to event regions only.

    loudness_pred:       (B, N, 1)
    target_loud_db_norm: (B, N, 1) — [0,1] normalized target
    event_mask:          (B, N, 1) — 1.0 in event region

    Return scalar masked mean loss.
    """
    # Element-wise Huber loss (no reduction)
    huber = F.huber_loss(loudness_pred, target_loud_db_norm,
                         reduction='none', delta=delta)  # (B, N, 1)

    # Mask to event regions
    masked_loss = huber * event_mask  # (B, N, 1)

    # Number of active elements
    num_active = event_mask.sum()

    if num_active < 1e-8:
        # No event regions — return zero loss on the correct device / dtype
        return masked_loss.sum() * 0.0

    return masked_loss.sum() / num_active


def pairwise_rank_loudness(loudness_pred: torch.Tensor, impact_score: torch.Tensor,
                           event_mask: torch.Tensor, delta: float = 0.1,
                           margin: float = 0.1) -> torch.Tensor:
    """
    Pairwise ranking loss: stronger impact -> louder prediction.

    For each pair (i, j) in the batch where |S_i - S_j| > delta:
      If S_i > S_j: require mean_loud_i > mean_loud_j
      Loss = softplus(margin - (mean_loud_i - mean_loud_j)) when S_i > S_j

    loudness_pred: (B, N, 1)
    impact_score:  (B, 1) or (B,) — scalar per sample
    event_mask:    (B, N, 1) — used to compute per-sample mean loudness

    Return scalar loss.  If no valid pairs, return 0.
    """
    B = loudness_pred.size(0)

    # Need at least 2 samples to form a pair
    if B < 2:
        return loudness_pred.sum() * 0.0

    # Flatten impact_score to (B,)
    impact = impact_score.view(B)

    # Compute per-sample mean loudness over event regions
    # Sum of loudness in event region / count of event-region frames
    masked_loud = loudness_pred * event_mask  # (B, N, 1)
    count_per_sample = event_mask.sum(dim=(1, 2))  # (B,)
    sum_per_sample = masked_loud.sum(dim=(1, 2))    # (B,)

    # Avoid division by zero for samples with no event frames
    safe_count = count_per_sample.clamp(min=1.0)
    mean_loud = sum_per_sample / safe_count  # (B,)

    # Build all pairs (i, j) — upper triangle only to avoid duplicates
    idx_i, idx_j = torch.triu_indices(B, B, offset=1,
                                       device=loudness_pred.device)

    score_i = impact[idx_i]   # (P,)
    score_j = impact[idx_j]   # (P,)
    loud_i = mean_loud[idx_i]  # (P,)
    loud_j = mean_loud[idx_j]  # (P,)

    # Only keep pairs where the score difference exceeds delta
    score_diff = score_i - score_j          # (P,)
    valid = score_diff.abs() > delta        # (P,)

    if not valid.any():
        return loudness_pred.sum() * 0.0

    # For valid pairs, ensure the higher-score sample has louder prediction.
    # If score_i > score_j  -> want loud_i > loud_j  -> loss = softplus(margin - (loud_i - loud_j))
    # If score_j > score_i  -> want loud_j > loud_i  -> loss = softplus(margin - (loud_j - loud_i))
    # Equivalently: orient so that "high" is the higher-score side.
    loud_diff = loud_i - loud_j                       # (P,)
    # sign(score_diff): +1 when i is stronger, -1 when j is stronger
    oriented_diff = loud_diff * score_diff.sign()     # positive when ordering is correct

    loss_per_pair = F.softplus(margin - oriented_diff)  # (P,)

    # Mask to valid pairs and average
    loss = (loss_per_pair * valid.float()).sum() / valid.float().sum()

    return loss


def latent_amplitude_loss(latent_hidden: torch.Tensor,
                          loudness_target: torch.Tensor,
                          event_mask: torch.Tensor,
                          delta: float = 0.05) -> torch.Tensor:
    """
    Directly supervise latent amplitude in the primary event window.

    latent_hidden:    (B, N, D) transformer hidden states used by final_layer
    loudness_target:  (B, 1) or (B,) normalized target loudness in [0,1]
    event_mask:       (B, N, 1) primary event mask

    Returns a scalar Huber loss between per-sample event-window latent amplitude
    and target loudness, plus a batchwise ranking term so higher targets induce
    larger latent amplitude.
    """
    B = latent_hidden.size(0)
    target = loudness_target.view(B)

    # RMS-like amplitude over hidden dim, then masked mean over primary event window
    token_amp = latent_hidden.pow(2).mean(dim=-1, keepdim=True).sqrt()  # (B, N, 1)
    masked_amp = token_amp * event_mask
    count_per_sample = event_mask.sum(dim=(1, 2)).clamp(min=1.0)
    mean_amp = masked_amp.sum(dim=(1, 2)) / count_per_sample  # (B,)

    target_loss = F.huber_loss(mean_amp, target, reduction='mean', delta=0.2)

    if B < 2:
        return target_loss

    idx_i, idx_j = torch.triu_indices(B, B, offset=1, device=latent_hidden.device)
    target_i = target[idx_i]
    target_j = target[idx_j]
    amp_i = mean_amp[idx_i]
    amp_j = mean_amp[idx_j]
    target_diff = target_i - target_j
    valid = target_diff.abs() > delta

    if not valid.any():
        return target_loss

    amp_diff = amp_i - amp_j
    oriented_diff = amp_diff * target_diff.sign()
    rank_loss = (F.softplus(0.1 - oriented_diff) * valid.float()).sum() / valid.float().sum()

    return target_loss + 0.5 * rank_loss


def masked_log_rms_latent(latent: torch.Tensor,
                          event_mask: torch.Tensor,
                          eps: float = 1e-6) -> torch.Tensor:
    """
    Event-window log RMS over latent tokens/channels.

    latent:     (B, N, D)
    event_mask: (B, N, 1)
    """
    mask = event_mask.to(dtype=latent.dtype)
    denom = (mask.sum(dim=(1, 2)) * latent.shape[-1]).clamp_min(1.0)
    energy = (latent.pow(2) * mask).sum(dim=(1, 2)) / denom
    return torch.log(energy.clamp_min(eps).sqrt())


def event_latent_amplitude_loss(pred_latent: torch.Tensor,
                                target_latent: torch.Tensor,
                                event_mask: torch.Tensor,
                                delta: float = 0.2) -> torch.Tensor:
    """
    Directly match generated event-window latent energy to the real audio latent.
    This supervises the generated output path instead of only an auxiliary head.
    """
    pred_amp = masked_log_rms_latent(pred_latent, event_mask)
    target_amp = masked_log_rms_latent(target_latent.detach(), event_mask)
    return F.huber_loss(pred_amp, target_amp, reduction='mean', delta=delta)


def event_latent_amplitude_db_calibration_loss(
        pred_latent: torch.Tensor,
        target_latent: torch.Tensor,
        event_mask: torch.Tensor,
        height_score: torch.Tensor | None = None,
        delta_db: float = 3.0,
        floor_margin_db: float = 3.0,
        floor_weight: float = 0.5,
        target_offset_low_db: float = 0.0,
        target_offset_high_db: float = 0.0,
        target_offset_curve: str = 'linear') -> torch.Tensor:
    """
    Data-calibrated event amplitude loss in dB units.

    The previous log-RMS Huber was numerically tiny, so it could be dominated by
    FM/onset losses. This version uses dB-scaled error and adds a one-sided
    lower-bound penalty so low/mid-height impacts cannot collapse to silence
    while still allowing natural variation above the target.
    """
    log_to_db = 20.0 / torch.log(torch.tensor(10.0, device=pred_latent.device,
                                              dtype=pred_latent.dtype))
    pred_db = masked_log_rms_latent(pred_latent, event_mask) * log_to_db
    target_db = masked_log_rms_latent(target_latent.detach(), event_mask) * log_to_db

    if height_score is not None and (target_offset_low_db != 0.0 or target_offset_high_db != 0.0):
        height = height_score.view(-1).to(device=target_db.device, dtype=target_db.dtype).clamp(0.0, 1.0)
        if target_offset_curve == 'sqrt':
            height = height.sqrt()
        elif target_offset_curve != 'linear':
            raise ValueError(f'Unsupported target_offset_curve: {target_offset_curve}')
        offset_db = target_offset_low_db + (target_offset_high_db - target_offset_low_db) * height
        target_db = target_db + offset_db

    abs_loss = F.huber_loss(pred_db, target_db, reduction='mean', delta=delta_db)
    min_allowed_db = target_db - floor_margin_db
    floor_loss = F.relu(min_allowed_db - pred_db).pow(2).mean()
    return abs_loss + floor_weight * floor_loss


def height_rank_latent_amplitude_loss(pred_latent: torch.Tensor,
                                      event_mask: torch.Tensor,
                                      height_score: torch.Tensor,
                                      min_height_diff: float = 0.05,
                                      margin: float = 0.05) -> torch.Tensor:
    """
    Pairwise ordering loss: higher drop height should produce higher
    event-window latent energy.
    """
    B = pred_latent.size(0)
    if B < 2:
        return pred_latent.sum() * 0.0

    pred_amp = masked_log_rms_latent(pred_latent, event_mask)
    height = height_score.view(B).to(dtype=pred_amp.dtype, device=pred_amp.device)

    idx_i, idx_j = torch.triu_indices(B, B, offset=1, device=pred_latent.device)
    height_diff = height[idx_i] - height[idx_j]
    valid = height_diff.abs() > min_height_diff
    if not valid.any():
        return pred_latent.sum() * 0.0

    amp_diff = pred_amp[idx_i] - pred_amp[idx_j]
    oriented_diff = amp_diff * height_diff.sign()
    loss = F.softplus(margin - oriented_diff)
    return (loss * valid.float()).sum() / valid.float().sum()


def silence_penalty(onset_logits: torch.Tensor, event_mask: torch.Tensor) -> torch.Tensor:
    """
    Penalize high onset probability outside event regions.

    onset_logits: (B, N, 1)
    event_mask:   (B, N, 1)

    outside_mask = 1 - event_mask
    Loss = mean(sigmoid(onset_logits) * outside_mask)
    """
    outside_mask = 1.0 - event_mask  # (B, N, 1)

    num_outside = outside_mask.sum()

    if num_outside < 1e-8:
        # Everything is inside the event region — no penalty
        return onset_logits.sum() * 0.0

    onset_prob = torch.sigmoid(onset_logits)  # (B, N, 1)
    loss = (onset_prob * outside_mask).sum() / num_outside

    return loss


def masked_mel_db(mel_spec: torch.Tensor,
                  event_mask: torch.Tensor,
                  eps: float = 1e-6) -> torch.Tensor:
    """
    Event-window acoustic energy in dB computed from a decoded log-mel spectrogram.

    mel_spec:   (B, M, T_mel) log-mel amplitude spectrogram from the frozen VAE decoder
    event_mask: (B, N, 1) binary/soft mask at audio-latent resolution
    Returns:    (B,) event-window energy in dB
    """
    spec = mel_spec.float().clamp(-20.0, 10.0)
    t_mel = spec.shape[-1]
    if event_mask.ndim == 2:
        event_mask = event_mask.unsqueeze(-1)
    mask = F.interpolate(
        event_mask.transpose(1, 2).float(),
        size=t_mel,
        mode='nearest',
    ).squeeze(1)  # (B, T_mel)
    active = mask > 0.5
    # Log acoustic power per mel frame: log(sum_m exp(2 * spec_m))
    frame_log_pwr = torch.logsumexp(2.0 * spec, dim=1)  # (B, T_mel)
    masked_log_pwr = frame_log_pwr.masked_fill(~active, -1e9)
    count = active.float().sum(dim=1).clamp_min(1.0)
    # 10 * log10(mean_t power_t)
    log_mean_pwr = torch.logsumexp(masked_log_pwr, dim=1) - torch.log(count + eps)
    has_event = active.any(dim=1)
    db = (10.0 / math.log(10.0)) * log_mean_pwr
    return torch.where(has_event, db, torch.zeros_like(db))


def event_mel_db_calibration_loss(
        pred_mel: torch.Tensor,
        target_mel: torch.Tensor,
        event_mask: torch.Tensor,
        sample_weight: torch.Tensor | None = None,
        delta_db: float = 3.0,
        floor_margin_db: float = 3.0,
        floor_weight: float = 0.75) -> torch.Tensor:
    """
    Acoustic dB calibration loss in frozen-VAE decoded log-mel space.

    Operating in decoded mel-energy space aligns supervision with physical
    waveform loudness, avoiding the negative correlation between raw VAE
    latent L2 norm and impact loudness.
    """
    has_event = (event_mask.sum(dim=(1, 2)) > 0.5).float()
    if sample_weight is not None:
        w = has_event * sample_weight.view(-1).to(
            dtype=has_event.dtype, device=has_event.device
        ).clamp(0.0, 1.0)
    else:
        w = has_event
    if w.sum() < 1e-6:
        return pred_mel.sum() * 0.0

    pred_db = masked_mel_db(pred_mel, event_mask)
    target_db = masked_mel_db(target_mel.detach(), event_mask)
    abs_loss = F.huber_loss(pred_db, target_db, reduction='none', delta=delta_db)
    floor_loss = F.relu((target_db - floor_margin_db) - pred_db).pow(2)
    per_sample = abs_loss + floor_weight * floor_loss
    return (per_sample * w).sum() / w.sum().clamp_min(1e-6)


def height_rank_mel_db_loss(
        pred_mel: torch.Tensor,
        event_mask: torch.Tensor,
        height_score: torch.Tensor,
        sample_weight: torch.Tensor | None = None,
        min_height_diff: float = 0.05,
        margin_db: float = 1.5) -> torch.Tensor:
    """
    Pairwise height-loudness monotonicity loss in frozen-VAE decoded acoustic dB space.
    """
    B = pred_mel.size(0)
    if B < 2:
        return pred_mel.sum() * 0.0

    has_event = event_mask.sum(dim=(1, 2)) > 0.5
    pred_db = masked_mel_db(pred_mel, event_mask)
    height = height_score.view(B).to(dtype=pred_db.dtype, device=pred_db.device)

    idx_i, idx_j = torch.triu_indices(B, B, offset=1, device=pred_mel.device)
    height_diff = height[idx_i] - height[idx_j]
    valid = (height_diff.abs() > min_height_diff) & has_event[idx_i] & has_event[idx_j]
    if not valid.any():
        return pred_mel.sum() * 0.0

    if sample_weight is not None:
        sw = sample_weight.view(B).to(dtype=pred_db.dtype, device=pred_db.device).clamp(0.0, 1.0)
        pair_w = torch.minimum(sw[idx_i], sw[idx_j]) * valid.float()
    else:
        pair_w = valid.float()
    if pair_w.sum() < 1e-6:
        return pred_mel.sum() * 0.0

    db_diff = pred_db[idx_i] - pred_db[idx_j]
    oriented_diff = db_diff * height_diff.sign()
    scaled_margin = margin_db * (height_diff.abs() / 0.20).clamp(0.35, 2.0)
    loss = F.softplus(scaled_margin - oriented_diff)
    return (loss * pair_w).sum() / pair_w.sum().clamp_min(1e-6)
