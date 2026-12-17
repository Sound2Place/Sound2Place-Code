import json
import logging
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from sac_train.cem import LocalCEMRefiner
from sac_train.config import SAC_CFG, TASK_CFG
from sac_train.paper_reward import compute_paper_audio_reward

REPO_ROOT = Path(__file__).resolve().parents[1]


def _reward(**values):
    return compute_paper_audio_reward(
        min_valid_impact_db=TASK_CFG.audio_min_valid_impact_db,
        impact_low_db=TASK_CFG.audio_gentle_db,
        impact_high_db=TASK_CFG.audio_hard_db,
        tail_low_db=TASK_CFG.audio_tail_quiet_db,
        tail_high_db=TASK_CFG.audio_tail_loud_db,
        alpha=TASK_CFG.gentle_loudness_weight,
        reward_clip_min=TASK_CFG.reward_clip_min,
        reward_clip_max=TASK_CFG.reward_clip_max,
        **values,
    )


def test_paper_reward_and_supplementary_clipping():
    invalid = _reward(event_count=0, impact_db=-120.0, tail_db=-120.0)
    ideal = _reward(
        event_count=1,
        impact_db=TASK_CFG.audio_gentle_db,
        tail_db=TASK_CFG.audio_tail_quiet_db,
    )
    harsh_multi = _reward(
        event_count=2,
        impact_db=TASK_CFG.audio_hard_db,
        tail_db=TASK_CFG.audio_tail_loud_db,
    )

    assert invalid["reward_unclipped"] == -16.0
    assert invalid["reward"] == -12.0
    assert ideal["reward"] == 20.0
    assert harsh_multi["reward"] == -12.0


def test_paper_facing_defaults():
    assert TASK_CFG.gentle_loudness_weight == 0.8
    assert TASK_CFG.gentle_tail_weight == 0.2
    assert TASK_CFG.audio_tail_offset_sec == 0.22
    assert TASK_CFG.audio_tail_window_sec == 0.24
    assert TASK_CFG.audio_credit_sample_n == 12
    assert TASK_CFG.valid_release_credit_sample_n == 8
    assert TASK_CFG.no_release_credit_sample_n == 40
    assert SAC_CFG.batch_size == 256
    assert SAC_CFG.replay_capacity == 30_000
    assert SAC_CFG.updates_per_episode == 8
    assert SAC_CFG.num_envs == 4
    assert SAC_CFG.her_k == 0
    assert SAC_CFG.her_terminal_window == 220
    assert SAC_CFG.success_replay_repeat == 1
    assert SAC_CFG.flat_refine_success_replay_repeat == 1
    assert SAC_CFG.flat_refine_her_k == 0
    assert SAC_CFG.flat_refine_success_sample_fraction == 0.0
    assert SAC_CFG.audio_fail_sample_n == 220
    assert SAC_CFG.success_sample_fraction == 0.0
    assert SAC_CFG.audio_dropout_fraction == 0.0
    assert SAC_CFG.audio_stop_on_g5 is False
    assert SAC_CFG.cem_refine_action_dim == 4
    assert SAC_CFG.cem_rank_by_audio_reward is True
    assert SAC_CFG.gentle_cem_init_std == 0.30
    assert SAC_CFG.cem_refine_init_std == 0.30
    assert SAC_CFG.cem_refine_use_frozen_baseline is False
    assert 0.0 < SAC_CFG.stage2_dz_gate_scale < 1.0


def test_paper_stable_cem_is_four_dimensional_and_loads_legacy_state():
    cem = LocalCEMRefiner(SAC_CFG)
    cem.load_state_dict(
        {
            "enabled": True,
            "active": True,
            "mean": [0.1, -0.2],
            "std": [0.3, 0.3],
            "score_version": SAC_CFG.flat_cem_score_version,
        }
    )

    assert cem.action_dim == 4
    assert np.allclose(cem.mean, [0.1, -0.2, 0.0, 0.0])
    assert cem.std.shape == (4,)
    assert (cem.std > 0.0).all()
    assert cem.sample_for_episodes([0, 1, 2, 3])[0].shape == (4,)


def test_elc_calibrate_handles_2d_and_1d_waveforms():
    mm_dir = str(REPO_ROOT / "ReCAudio")
    if mm_dir not in sys.path:
        sys.path.insert(0, mm_dir)
    from demo_collision import EventLoudnessCalibrator, elc_calibrate

    model = EventLoudnessCalibrator(max_gain_db=5.0, min_gain_db=-5.0, input_dim=2, output_activation="tanh").eval()
    with torch.no_grad():
        model.net[-1].bias.fill_(2.0)  # non-zero gain
    payload = {
        "sigma_sec": 0.20,
        "height_ref_mm": 85.0,
        "use_pre_loudness": True,
        "limiter_drive": 0.8,
    }
    info = json.loads((REPO_ROOT / "examples" / "collision_info.json").read_text(encoding="utf-8"))
    sr = 44100
    wav_1d = 0.05 * np.random.RandomState(0).randn(3 * sr).astype(np.float32)
    wav_2d = wav_1d[np.newaxis, :]  # exact (1, T) shape produced by vocode()[0]

    cal_1d, stats_1d = elc_calibrate(wav_1d, info, sr, model, payload, device="cpu")
    cal_2d, stats_2d = elc_calibrate(wav_2d, info, sr, model, payload, device="cpu")

    assert len(stats_1d) == 1
    assert len(stats_2d) == 1
    assert np.allclose(cal_2d[0], cal_1d, atol=1e-5)
    assert float(np.max(np.abs(cal_2d - wav_2d))) > 1e-3


def test_recaudio_logger_works_outside_git_repo():
    mm_dir = str(REPO_ROOT / "ReCAudio")
    if mm_dir not in sys.path:
        sys.path.insert(0, mm_dir)
    from mmaudio.utils.logger import TensorboardLogger

    orig_cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            os.chdir(tmpdir)
            tb = TensorboardLogger("test_nongit", Path(tmpdir) / "run", logging.getLogger("test"), is_rank0=False)
            tb.complete()
        finally:
            os.chdir(orig_cwd)


def test_real_robot_config_paper_aligned_and_sanitized():
    rr_dir = str(REPO_ROOT / "real_robot")
    if rr_dir not in sys.path:
        sys.path.insert(0, rr_dir)
    from real_config import RealRobotConfig

    cfg = RealRobotConfig()
    assert cfg.real_flat_ry_negative_only is False
    assert cfg.real_flat_cem_init_std == 0.30
    assert cfg.stage1_residual_bound == (1.0, 0.0, 0.0, 1.0)
    assert cfg.stage2_residual_bound == (0.5, 1.0, 1.0, 0.5)
    assert cfg.robot_ip == "YOUR_ROBOT_IP"
    assert not (REPO_ROOT / "real_robot" / "positions.json").exists()
    assert (REPO_ROOT / "real_robot" / "positions.example.json").exists()


def test_recaudio_vae_mel_loudness_losses_and_gradients():
    mm_dir = str(REPO_ROOT / "ReCAudio")
    if mm_dir not in sys.path:
        sys.path.insert(0, mm_dir)
    from mmaudio.model.losses_collision import (
        event_mel_db_calibration_loss,
        height_rank_mel_db_loss,
        masked_mel_db,
    )

    B, F_bins, T_mel = 2, 128, 258
    # Ground-truth mel: sample 1 (60mm) is louder at contact than sample 0 (5mm)
    target_mel = torch.full((B, F_bins, T_mel), -6.0)
    target_mel[0, :, 80:100] = -3.0
    target_mel[1, :, 80:100] = -1.0

    # Predicted mel initially inverted (sample 0 louder than sample 1)
    pred_mel = torch.full((B, F_bins, T_mel), -6.0, requires_grad=True)
    with torch.no_grad():
        pred_mel[0, :, 80:100] = -1.5
        pred_mel[1, :, 80:100] = -3.0

    event_mask = torch.zeros((B, 130, 1))
    event_mask[:, 40:50, :] = 1.0
    has_event = torch.tensor([1.0, 1.0])
    drop_heights = torch.tensor([5.0, 60.0])

    gt_db = masked_mel_db(target_mel, event_mask)
    assert float(gt_db[1] - gt_db[0]) > 10.0

    cal_loss = event_mel_db_calibration_loss(pred_mel, target_mel, event_mask, has_event)
    rank_loss = height_rank_mel_db_loss(
        pred_mel, event_mask, drop_heights, has_event, margin_db=1.5
    )
    total = cal_loss + rank_loss
    assert torch.isfinite(cal_loss) and float(cal_loss) > 0.0
    assert torch.isfinite(rank_loss) and float(rank_loss) > 0.0
    total.backward()
    assert pred_mel.grad is not None and torch.isfinite(pred_mel.grad).all()
    assert float(pred_mel.grad.abs().sum()) > 0.0


def test_elc_sliding_rms_parity_and_default_prompt():
    mm_dir = str(REPO_ROOT / "ReCAudio")
    if mm_dir not in sys.path:
        sys.path.insert(0, mm_dir)
    from demo_collision import _default_contact_prompt, _sliding_window_loudness
    from train_gaussian_event_gain import (
        _torch_sliding_max_rms_db,
        event_window,
        local_sliding_rms_db,
    )

    sr = 44100
    t = np.arange(3 * sr, dtype=np.float64) / sr
    event_t = 1.05
    # Place a sharp impact pulse 40 ms after nominal event_t
    wav = 0.002 * np.random.RandomState(7).randn(3 * sr)
    wav += 0.35 * np.exp(-0.5 * ((t - (event_t + 0.04)) / 0.015) ** 2) * np.sin(2 * np.pi * 650 * t)

    inf_db, _ = _sliding_window_loudness(wav, event_t, sr)
    np_db, _ = local_sliding_rms_db(wav, event_t, sr)
    chunk = torch.from_numpy(event_window(wav, sr, event_t, window_sec=0.50)).unsqueeze(0)
    torch_db = float(_torch_sliding_max_rms_db(chunk, int(round(0.20 * sr)), int(round(0.005 * sr))).item())

    assert abs(inf_db - np_db) < 1e-6
    assert abs(torch_db - inf_db) < 0.05

    info = json.loads((REPO_ROOT / "examples" / "collision_info.json").read_text(encoding="utf-8"))
    prompt = _default_contact_prompt(info)
    assert isinstance(prompt, str) and len(prompt) > 10 and "mm above" in prompt


def test_recaudio_config_matches_paper_hyperparameters():
    import yaml

    cfg_path = REPO_ROOT / "ReCAudio" / "config" / "recaudio.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    assert cfg["exp_id"] == "recaudio"
    assert cfg["num_iterations"] == 50000
    assert cfg["batch_size"] == 2
    assert cfg["learning_rate"] == 1.0e-4
    assert cfg["weight_decay"] == 1.0e-6
    assert cfg["loss_weight_onset"] == 1.2
    assert cfg["loss_weight_event_amp_db"] == 0.12
    assert cfg["loss_weight_height_rank"] == 0.15
    assert cfg["loss_weight_silence"] == 0.05
    assert cfg["use_vae_mel_loudness_loss"] is True
    assert cfg["lr_schedule"] == "poly"
    assert cfg["weights"] == "weights/mmaudio_large_44k_v2.pth"
    assert cfg["checkpoint"] is None
    assert "empty_clip_feat" in cfg["trainable_prefixes"]
    assert "empty_sync_feat" in cfg["trainable_prefixes"]
