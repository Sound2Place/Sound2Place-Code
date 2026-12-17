"""ReCAudio inference with learned Event Loudness Calibration (ELC).

Synthesizes 44.1-kHz contact-conditioned audio from a video clip and
collision timing/drop-height JSON using ReCAudio (2-channel onset + height
conditioning) followed by the learned ELC gain-MLP and Gaussian soft-limiter.
"""

import json
import logging
import math
import os
from argparse import ArgumentParser
from pathlib import Path
from typing import Optional

os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')

import numpy as np
import torch
import torchaudio

from mmaudio.data.collision_control import (
    _filter_credible_events,
    build_collision_controls_from_info_json,
)
from mmaudio.eval_utils import load_video, make_video, setup_eval_logging
from mmaudio.model.flow_matching import FlowMatching
from mmaudio.model.networks import MMAudio, get_my_mmaudio
from mmaudio.model.sequence_config import CONFIG_44K, CONFIG_44K_3S
from mmaudio.model.utils.features_utils import FeaturesUtils

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

log = logging.getLogger()
SCRIPT_DIR = Path(__file__).resolve().parent


def resolve_weight_path(filename: str, explicit: Optional[Path] = None) -> Path:
    """Resolve a weight file from explicit path, weights/, or ext_weights/."""
    if explicit is not None:
        return Path(explicit).expanduser()
    for subdir in ('weights', 'ext_weights'):
        cand = SCRIPT_DIR / subdir / filename
        if cand.exists():
            return cand
    return SCRIPT_DIR / 'weights' / filename


DEFAULT_CHECKPOINT = SCRIPT_DIR / 'weights' / 'recaudio.pth'
DEFAULT_ELC_CKPT = SCRIPT_DIR / 'weights' / 'recaudio_elc.pt'
DEFAULT_VAE_CKPT = resolve_weight_path('v1-44.pth')
DEFAULT_SYNCHFORMER_CKPT = resolve_weight_path('synchformer_state_dict.pth')


def _collision_src(info_dict: dict) -> dict:
    return info_dict.get('collision', info_dict)


def _drop_height_mm(info_dict: dict) -> float:
    src = _collision_src(info_dict)
    return float(src.get('drop_height_mm', src.get('drop_height', 0.0)))


def _default_contact_prompt(info_dict: dict,
                            object_desc: str = 'an object',
                            surface_desc: str = 'a surface') -> str:
    """Build a height-consistent placement prompt so CFG remains active by default."""
    h_int = round(_drop_height_mm(info_dict))
    if h_int <= 5:
        action, sound = 'gently placed', 'a very soft, barely audible contact sound'
    elif h_int <= 15:
        action, sound = 'gently placed', 'a soft and gentle contact sound'
    elif h_int <= 35:
        action, sound = 'lightly dropped', 'a soft contact sound'
    elif h_int <= 60:
        action, sound = 'dropped', 'a clear impact sound'
    elif h_int <= 100:
        action, sound = 'dropped', 'a moderately loud impact sound'
    else:
        action, sound = 'dropped', 'a loud impact sound'
    return (
        f'Silence, then {object_desc} is {action} onto {surface_desc} from {h_int}mm above, '
        f'producing {sound} upon contact.'
    )


def _event_float(event: dict, key: str, default: float = 0.0) -> float:
    try:
        return float(event.get(key, default))
    except (TypeError, ValueError):
        return default


def _audio_num_samples(audio_np: np.ndarray) -> int:
    if audio_np.ndim == 2 and audio_np.shape[0] <= 8:
        return int(audio_np.shape[-1])
    return int(len(audio_np))


def _collision_events(info_dict: dict, duration_sec: float) -> list[dict]:
    src = _collision_src(info_dict)
    events = src.get('collision_events', [])
    if isinstance(events, list) and events:
        return _filter_credible_events(events, duration_sec)

    contact_t = float(src.get('contact_t', src.get('contact_time', 0.0)))
    if 0.0 <= contact_t <= duration_sec:
        return [{'start_t': contact_t, 'end_t': min(duration_sec, contact_t + 0.08)}]
    return []


def _as_mono(audio_np: np.ndarray) -> np.ndarray:
    if audio_np.ndim == 1:
        return audio_np
    if audio_np.shape[0] <= 8:
        return audio_np.mean(axis=0)
    return audio_np.mean(axis=-1)


def _sliding_window_loudness(audio_np: np.ndarray,
                             event_t: float,
                             sr: int,
                             *,
                             window_sec: float = 0.20,
                             search_radius_sec: float = 0.15,
                             hop_sec: float = 0.005) -> tuple[float, float]:
    """Return (best_db, best_center_sec) near an event using sliding RMS."""
    mono = _as_mono(audio_np)
    if mono.size == 0:
        return -120.0, max(0.0, event_t)

    win = max(1, int(round(window_sec * sr)))
    half = win // 2
    hop = max(1, int(round(hop_sec * sr)))
    center_start = max(0, int(round((event_t - search_radius_sec) * sr)))
    center_end = min(len(mono) - 1, int(round((event_t + search_radius_sec) * sr)))

    best_rms = 0.0
    best_center = max(0, min(len(mono) - 1, int(round(event_t * sr))))
    for center in range(center_start, center_end + 1, hop):
        start = max(0, center - half)
        end = min(len(mono), start + win)
        if end - start <= 0:
            continue
        rms = float(np.sqrt(np.mean(mono[start:end] ** 2) + 1e-12))
        if rms > best_rms:
            best_rms = rms
            best_center = center

    return 20.0 * math.log10(best_rms + 1e-10), best_center / sr


class EventLoudnessCalibrator(torch.nn.Module):
    """Lightweight ELC gain MLP used by ReCAudio at inference time."""

    def __init__(self,
                 max_gain_db: float,
                 min_gain_db: float,
                 input_dim: int,
                 output_activation: str = 'sigmoid'):
        super().__init__()
        self.max_gain_db = float(max_gain_db)
        self.min_gain_db = float(min_gain_db)
        self.output_activation = str(output_activation)
        self.net = torch.nn.Sequential(
            torch.nn.Linear(input_dim, 32),
            torch.nn.SiLU(),
            torch.nn.Linear(32, 32),
            torch.nn.SiLU(),
            torch.nn.Linear(32, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if self.output_activation == 'tanh':
            bound = max(abs(self.max_gain_db), abs(self.min_gain_db))
            return bound * torch.tanh(self.net(features))
        span = self.max_gain_db - self.min_gain_db
        return self.min_gain_db + span * torch.sigmoid(self.net(features))


def load_elc_checkpoint(
    path: Path,
    device: str | torch.device = 'cpu',
) -> tuple[EventLoudnessCalibrator, dict]:
    payload = torch.load(path, map_location=device, weights_only=True)
    use_pre = bool(payload.get('use_pre_loudness', True))
    model = EventLoudnessCalibrator(
        max_gain_db=float(payload['max_gain_db']),
        min_gain_db=float(payload['min_gain_db']),
        input_dim=2 if use_pre else 1,
        output_activation=str(payload.get('output_activation', 'sigmoid')),
    ).to(device).eval()
    model.load_state_dict(payload['model_state_dict'])
    return model, payload


def elc_calibrate(audio_np: np.ndarray,
                  info_dict: dict,
                  sr: int,
                  model: EventLoudnessCalibrator,
                  payload: dict,
                  device: str | torch.device = 'cpu') -> tuple[np.ndarray, list[dict]]:
    """Apply the learned primary-impact gain and Gaussian SoftLimit."""
    num_samples = _audio_num_samples(audio_np)
    duration_sec = num_samples / max(float(sr), 1.0)
    events = _collision_events(info_dict, duration_sec)
    if not events:
        return audio_np.astype(np.float32, copy=False), []

    # Filtered events are sorted by start_t; ELC calibrates around the primary impact.
    event_t = _event_float(events[0], 'start_t', 0.0)
    pre_db, measured_center = _sliding_window_loudness(audio_np, event_t, sr)
    height_ref = max(float(payload.get('height_ref_mm', 85.0)), 1e-6)
    features = [_drop_height_mm(info_dict) / height_ref]
    if bool(payload.get('use_pre_loudness', True)):
        features.append((pre_db + 30.0) / 24.0)
    with torch.no_grad():
        x = torch.tensor([features], dtype=torch.float32, device=device)
        gain_db = float(model(x).item())

    sigma_sec = float(payload.get('sigma_sec', 0.20))
    t_axis = np.arange(num_samples, dtype=np.float64) / float(sr)
    envelope = np.exp(-0.5 * ((t_axis - event_t) / max(sigma_sec, 1e-6)) ** 2)
    gain = np.power(10.0, envelope * gain_db / 20.0)
    if audio_np.ndim == 2 and audio_np.shape[0] <= 8:
        calibrated = audio_np * gain[np.newaxis, :]
    elif audio_np.ndim == 2:
        calibrated = audio_np * gain[:, np.newaxis]
    else:
        calibrated = audio_np * gain

    drive = max(float(payload.get('limiter_drive', 0.8)), 1e-6)
    calibrated = np.tanh(drive * calibrated) / math.tanh(drive)
    calibrated = np.clip(calibrated, -0.999, 0.999).astype(np.float32)
    post_db, post_center = _sliding_window_loudness(calibrated, event_t, sr)
    return calibrated, [{
        'event_t': float(event_t),
        'pre_db': float(pre_db),
        'post_db': float(post_db),
        'gain_db': float(gain_db),
        'measured_center_sec': float(measured_center),
        'post_measured_center_sec': float(post_center),
        'calibrator': 'learned_elc_mlp',
    }]


def _resolve_output_paths(output_arg: Path, video_path: Path,
                          skip_video_composite: bool) -> tuple[Path, Optional[Path]]:
    if not output_arg.suffix:
        audio_path = output_arg / f'{video_path.stem}.flac'
        video_save_path = None if skip_video_composite else output_arg / f'{video_path.stem}.mp4'
        return audio_path, video_save_path

    audio_path = output_arg
    video_save_path = None if skip_video_composite else output_arg.with_suffix('.mp4')
    return audio_path, video_save_path


@torch.inference_mode()
def main():
    setup_eval_logging()

    parser = ArgumentParser(description='ReCAudio contact-conditioned audio synthesis with ELC')
    parser.add_argument('--video', type=Path, required=True, help='Path to input video file')
    parser.add_argument('--collision_json', type=Path, required=True, help='Path to collision info JSON')
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT,
                        help='Path to finetuned ReCAudio checkpoint')
    parser.add_argument('--elc_checkpoint', type=Path, default=DEFAULT_ELC_CKPT,
                        help='Path to learned ELC gain-MLP checkpoint')
    parser.add_argument('--vae_ckpt', type=Path, default=None,
                        help='Optional path to v1-44.pth (defaults to weights/ or ext_weights/)')
    parser.add_argument('--synchformer_ckpt', type=Path, default=None,
                        help='Optional path to synchformer_state_dict.pth (defaults to weights/ or ext_weights/)')
    parser.add_argument('--model', type=str, default='collision_large_44k_v2_3s_h2',
                        choices=['collision_large_44k_v2_3s_h2',
                                 'collision_large_44k_v2_3s',
                                 'collision_large_44k_v2'],
                        help='Model variant name')
    parser.add_argument('--collision_dim', type=int, default=None,
                        help='Collision feature dimension (defaults to 2 for ReCAudio _h2)')
    parser.add_argument('--prompt', type=str, default=None,
                        help='Text prompt (if omitted, uses a height-consistent placement prompt so CFG is active; pass --prompt "" for empty text)')
    parser.add_argument('--object_desc', type=str, default='an object',
                        help='Object phrase used in the default prompt when --prompt is omitted')
    parser.add_argument('--surface_desc', type=str, default='a surface',
                        help='Surface phrase used in the default prompt when --prompt is omitted')
    parser.add_argument('--negative_prompt', type=str, default='', help='Optional negative prompt')
    parser.add_argument('--duration', type=float, default=3.0, help='Audio duration in seconds')
    parser.add_argument('--cfg_strength', type=float, default=4.5, help='Classifier-free guidance strength')
    parser.add_argument('--num_steps', type=int, default=25, help='Number of Euler ODE solver steps')
    parser.add_argument('--output', type=Path, default=Path('./output'), help='Output file or directory')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--skip_video_composite', action='store_true')
    parser.add_argument('--full_precision', action='store_true')
    parser.add_argument('--use_real_video_features', action='store_true',
                        help='Encode CLIP/SynchFormer video features instead of empty video embeddings')
    parser.add_argument('--no_post_loudness_calibration', action='store_true',
                        help='Disable learned ELC calibration and save raw waveform')
    parser.add_argument('--save_raw_audio', action='store_true',
                        help='Also save the uncalibrated waveform alongside the final output')
    args = parser.parse_args()

    if args.collision_dim is None:
        args.collision_dim = 2 if args.model.endswith('_h2') else 6

    video_path = args.video.expanduser()
    collision_json_path = args.collision_json.expanduser()
    checkpoint_path = args.checkpoint.expanduser()
    vae_ckpt = resolve_weight_path('v1-44.pth', args.vae_ckpt)
    synchformer_ckpt = resolve_weight_path('synchformer_state_dict.pth', args.synchformer_ckpt)

    if torch.cuda.is_available():
        device = 'cuda'
    elif torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'
        log.warning('CUDA/MPS not available; running on CPU')
    dtype = torch.float32 if args.full_precision else torch.bfloat16

    model_name = args.model
    seq_cfg = CONFIG_44K_3S if '3s' in model_name else CONFIG_44K

    net: MMAudio = get_my_mmaudio(model_name).to(device, dtype).eval()
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if 'weights' in ckpt:
        ckpt = ckpt['weights']
    net.load_weights(ckpt)
    log.info('Loaded weights from %s', checkpoint_path)

    rng = torch.Generator(device=device)
    rng.manual_seed(args.seed)
    fm = FlowMatching(min_sigma=0, inference_mode='euler', num_steps=args.num_steps)

    feature_utils = FeaturesUtils(
        tod_vae_ckpt=vae_ckpt,
        synchformer_ckpt=synchformer_ckpt,
        enable_conditions=True,
        mode='44k',
        bigvgan_vocoder_ckpt=None,
        need_vae_encoder=False,
    )
    feature_utils = feature_utils.to(device, dtype).eval()

    log.info('Using video %s', video_path)
    video_info = load_video(video_path, args.duration)
    clip_frames = video_info.clip_frames.unsqueeze(0)
    sync_frames = video_info.sync_frames.unsqueeze(0)
    duration = video_info.duration_sec

    seq_cfg.duration = duration
    net.update_seq_lengths(seq_cfg.latent_seq_len, seq_cfg.clip_seq_len, seq_cfg.sync_seq_len)

    if args.use_real_video_features:
        log.info('Encoding real video features with CLIP and SynchFormer')
        clip_frames = clip_frames.to(device, dtype, non_blocking=True)
        sync_frames = sync_frames.to(device, dtype, non_blocking=True)
        clip_features = feature_utils.encode_video_with_clip(clip_frames, batch_size=40)
        sync_features = feature_utils.encode_video_with_sync(sync_frames, batch_size=40)
    else:
        log.info('Using empty CLIP/SynchFormer embeddings')
        clip_features = net.empty_clip_feat.expand(net.clip_seq_len, -1).unsqueeze(0).expand(1, -1, -1)
        sync_features = net.empty_sync_feat.expand(net.sync_seq_len, -1).unsqueeze(0).expand(1, -1, -1)

    log.info('Loading collision info from %s', collision_json_path)
    with collision_json_path.open('r', encoding='utf-8') as f:
        collision_info = json.load(f)

    prompt = (
        _default_contact_prompt(collision_info, args.object_desc, args.surface_desc)
        if args.prompt is None else args.prompt
    )
    text_features = feature_utils.encode_text([prompt]) if prompt else net.get_empty_string_sequence(1)
    negative_text_features = feature_utils.encode_text([args.negative_prompt]) if args.negative_prompt else None

    collision_controls = build_collision_controls_from_info_json(
        collision_info,
        latent_seq_len=seq_cfg.latent_seq_len,
        duration_sec=duration,
        collision_dim=args.collision_dim,
    )
    collision_f = collision_controls['collision_f'].unsqueeze(0).to(device, dtype)

    preprocessed_conditions = net.preprocess_conditions(
        clip_features, sync_features, text_features, collision_f=collision_f)
    empty_conditions = net.get_empty_conditions(
        1,
        negative_text_features=negative_text_features,
        collision_f=collision_f,
    )

    log.info('Duration: %.2fs | CFG: %.3f | Steps: %d', duration, args.cfg_strength, args.num_steps)

    x0 = torch.randn(1, net.latent_seq_len, net.latent_dim, device=device, dtype=dtype, generator=rng)

    def cfg_ode_wrapper(t, x):
        return net.ode_wrapper(
            t, x, preprocessed_conditions, empty_conditions, args.cfg_strength,
            loudness_target=None, empty_loudness=None,
        )

    x1 = fm.to_data(cfg_ode_wrapper, x0)
    x1 = net.unnormalize(x1)
    spec = feature_utils.decode(x1)
    audio = feature_utils.vocode(spec).float().cpu()[0]

    output_arg = args.output.expanduser()
    save_path, video_save_path = _resolve_output_paths(
        output_arg,
        video_path,
        args.skip_video_composite,
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)

    if args.save_raw_audio:
        raw_save_path = save_path.with_name(f'{save_path.stem}_raw{save_path.suffix}')
        torchaudio.save(raw_save_path, audio, seq_cfg.sampling_rate)
        log.info('Raw audio saved to %s', raw_save_path)

    if not args.no_post_loudness_calibration:
        if args.elc_checkpoint is not None and args.elc_checkpoint.expanduser().exists():
            elc_model, elc_payload = load_elc_checkpoint(args.elc_checkpoint.expanduser(), device='cpu')
            calibrated_np, stats = elc_calibrate(
                audio.numpy(), collision_info, seq_cfg.sampling_rate, elc_model, elc_payload, device='cpu'
            )
            audio = torch.from_numpy(calibrated_np).float()
        else:
            raise FileNotFoundError(
                f'Learned ELC checkpoint not found: {args.elc_checkpoint}. '
                'Provide the ELC checkpoint or pass --no_post_loudness_calibration.'
            )
        if stats:
            for stat in stats:
                log.info(
                    'ELC calibration: event=%.3fs raw=%.1fdB final=%.1fdB '
                    'gain=%+.1fdB measured_center=%.3fs',
                    stat['event_t'],
                    stat['pre_db'],
                    stat['post_db'],
                    stat['gain_db'],
                    stat['measured_center_sec'],
                )
        else:
            log.info('ELC calibration skipped: no valid collision events')
    else:
        log.info('ELC calibration disabled; saving raw model output')

    torchaudio.save(save_path, audio, seq_cfg.sampling_rate)
    log.info('Audio saved to %s', save_path)

    if video_save_path is not None:
        video_save_path.parent.mkdir(parents=True, exist_ok=True)
        make_video(video_info, video_save_path, audio, sampling_rate=seq_cfg.sampling_rate)

    if device == 'cuda':
        log.info('Peak GPU memory usage: %.2f GB', torch.cuda.max_memory_allocated() / 1e9)


if __name__ == '__main__':
    main()
