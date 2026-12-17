from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchaudio
import torchaudio.transforms as T

try:
    from .config import TASK_CFG, PlaceTaskConfig
    from .gate_reward import SUCCESS_GATE_LEVEL, compose_gate_reward, gate_result_to_dict, set_gate_stabilized
    from .paper_reward import compute_paper_audio_reward
except ImportError:
    from config import TASK_CFG, PlaceTaskConfig
    from gate_reward import SUCCESS_GATE_LEVEL, compose_gate_reward, gate_result_to_dict, set_gate_stabilized
    from paper_reward import compute_paper_audio_reward


def clip_key_segment(
    video_path: str | Path,
    anchor_sec: float,
    out_dir: str | Path,
    *,
    duration_sec: float = 3.0,
    pre_anchor_sec: float = 1.0,
) -> tuple[Path, float]:
    """Clip/pad a segment around the collision/release anchor for ReCAudio."""
    video_path = Path(video_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_start = float(anchor_sec) - float(pre_anchor_sec)
    start_pad = max(0.0, -raw_start)
    seek_sec = max(0.0, raw_start)
    clip_start = raw_start if start_pad > 0.0 else seek_sec
    clip_path = out_dir / f"{video_path.stem}_key_{uuid.uuid4().hex[:8]}.mp4"
    tpad_filter = (
        f"tpad=start_mode=clone:start_duration={start_pad:.6f}:stop_mode=clone:stop_duration={duration_sec:.6f}"
        if start_pad > 1e-6
        else f"tpad=stop_mode=clone:stop_duration={duration_sec:.6f}"
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{seek_sec:.6f}",
        "-i",
        str(video_path),
        "-vf",
        f"fps=30,{tpad_filter},setpts=PTS-STARTPTS",
        "-t",
        f"{duration_sec:.6f}",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        str(clip_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True, timeout=90)
    return clip_path, clip_start


def write_clip_collision_json(
    full_info: dict[str, Any],
    out_path: str | Path,
    *,
    clip_start_sec: float,
    duration_sec: float,
    merge_gap_sec: float = 0.055,
) -> Path:
    """Write ReCAudio collision json in clip-local time.

    Keeps post-release contact events and merges simulator micro-chatter
    separated by less than ``merge_gap_sec`` (55 ms, matching ReCAudio label
    merging) so gentle touchdown contacts before release do not inject
    spurious pre-release impacts.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    release_abs = float(full_info.get("release_t", 0.0))
    source_events = full_info.get("collision_events") or []
    post_source = [
        ev
        for ev in source_events
        if float(ev.get("end_t", ev.get("start_t", 0.0))) >= release_abs - 1e-6
    ]
    selected_source = post_source if post_source else source_events

    raw_events = []
    for event in selected_source:
        raw_start = float(event.get("start_t", 0.0))
        if post_source:
            raw_start = max(raw_start, release_abs)
        start_t = raw_start - clip_start_sec
        end_t = float(event.get("end_t", raw_start)) - clip_start_sec
        if end_t < 0.0 or start_t > duration_sec:
            continue
        start_t = float(np.clip(start_t, 0.0, duration_sec))
        end_t = float(np.clip(max(end_t, start_t + 0.052), 0.0, duration_sec))
        item = {
            "event_id": len(raw_events) + 1,
            "start_t": start_t,
            "end_t": end_t,
        }
        for key in ("peak_force", "impulse", "contact_vel", "root_gap", "rms_norm", "rms_peak"):
            if key not in event:
                continue
            try:
                item[key] = float(event.get(key, 0.0) or 0.0)
            except (TypeError, ValueError):
                item[key] = 0.0
        raw_events.append(item)

    raw_events = sorted(raw_events, key=lambda e: float(e.get("start_t", 0.0)))
    events = []
    for event in raw_events:
        if not events or (float(event["start_t"]) - float(events[-1]["start_t"])) >= float(merge_gap_sec):
            events.append(dict(event))
        else:
            prev = events[-1]
            prev["end_t"] = max(float(prev["end_t"]), float(event["end_t"]))
            if float(event.get("peak_force", 0.0)) > float(prev.get("peak_force", 0.0)):
                for key in ("peak_force", "contact_vel", "rms_norm", "rms_peak"):
                    if key in event:
                        prev[key] = event[key]
            if "impulse" in event:
                prev["impulse"] = max(float(prev.get("impulse", 0.0)), float(event["impulse"]))
    for idx, event in enumerate(events):
        event["event_id"] = idx + 1

    release_t = float(np.clip(release_abs - clip_start_sec, 0.0, duration_sec))
    contact_t = (
        float(events[0]["start_t"])
        if events
        else float(np.clip(float(full_info.get("contact_t", release_abs)) - clip_start_sec, 0.0, duration_sec))
    )
    if not events:
        events = [
            {
                "event_id": 1,
                "start_t": contact_t,
                "end_t": min(duration_sec, contact_t + 0.052),
            }
        ]

    payload = {
        "contact_t": contact_t,
        "release_t": release_t,
        "clip_duration": float(duration_sec),
        "drop_height_mm": float(full_info.get("drop_height_mm", 0.0)),
        "drop_height_source": str(full_info.get("drop_height_source", "")),
        "post_release_contact_events": int(len(events)),
        "source_collision_event_count": int(len(source_events)),
        "collision_events": events,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def format_mmaudio_prompt(
    collision_info: dict[str, Any],
    cfg: PlaceTaskConfig = TASK_CFG,
) -> str:
    """Fill the per-episode height/event fields in the ReCAudio text prompt."""
    src = collision_info.get("collision", collision_info) if isinstance(collision_info, dict) else {}
    try:
        height_mm = float(src.get("drop_height_mm", src.get("drop_height", 0.0)))
    except (TypeError, ValueError):
        height_mm = 0.0
    events = src.get("collision_events", []) if isinstance(src, dict) else []
    if not isinstance(events, list):
        events = []
    event_times = []
    for event in events[:4]:
        if not isinstance(event, dict):
            continue
        try:
            event_times.append(f"{float(event.get('start_t', 0.0)):.2f}s")
        except (TypeError, ValueError):
            continue
    values = {
        "height_mm": height_mm,
        "height_cm": height_mm / 10.0,
        "height_m": height_mm / 1000.0,
        "event_count": len(events),
        "events_text": ", ".join(event_times),
    }
    template = str(cfg.mmaudio_prompt)
    if "___" in template:
        template = template.replace("___", f"{height_mm:.1f} mm")
    try:
        return template.format(**values)
    except (KeyError, IndexError, ValueError):
        return template


class MMAudioCollisionWorker:
    """Persistent ReCAudio inference worker."""

    def __init__(
        self,
        cfg: PlaceTaskConfig = TASK_CFG,
        *,
        seed: int = 42,
        cuda_device: str | None = None,
    ):
        self.cfg = cfg
        env = os.environ.copy()
        env.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        if cuda_device is not None and str(cuda_device).strip() != "":
            dev_str = str(cuda_device).strip()
            # If the user restricted CUDA_VISIBLE_DEVICES externally, keep it when
            # dev_str refers to an index outside the visible count.
            visible = env.get("CUDA_VISIBLE_DEVICES", "").strip()
            if visible:
                vis_list = [d.strip() for d in visible.split(",") if d.strip()]
                if dev_str in vis_list:
                    env["CUDA_VISIBLE_DEVICES"] = dev_str
                elif dev_str.isdigit() and int(dev_str) < len(vis_list):
                    env["CUDA_VISIBLE_DEVICES"] = vis_list[int(dev_str)]
                else:
                    env["CUDA_VISIBLE_DEVICES"] = vis_list[0]
            else:
                env["CUDA_VISIBLE_DEVICES"] = dev_str

        cmd = [
            sys.executable,
            str(Path(__file__).resolve().parent / "mmaudio_collision_worker.py"),
            "--mmaudio_dir",
            str(Path(cfg.mmaudio_dir).expanduser().resolve()),
            "--checkpoint",
            str(Path(cfg.mmaudio_checkpoint).expanduser().resolve()),
            "--model",
            str(cfg.mmaudio_model),
            "--output",
            str(Path(cfg.mmaudio_output_dir).expanduser().resolve()),
            "--seed",
            str(seed),
            "--cfg_strength",
            str(cfg.mmaudio_cfg_strength),
            "--num_steps",
            str(cfg.mmaudio_num_steps),
            "--elc_checkpoint",
            str(Path(cfg.recaudio_elc_checkpoint).expanduser().resolve()),
        ]
        if cfg.mmaudio_use_real_video_features:
            cmd.append("--use_real_video_features")

        self.proc = subprocess.Popen(
            cmd,
            cwd=str(cfg.mmaudio_dir),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        msg = self._read_json()
        if not msg.get("ready"):
            raise RuntimeError(f"ReCAudio worker not ready: {msg}")
        self.ready_msg = msg

    def _read_json(self) -> dict:
        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("ReCAudio worker exited before responding")
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                print(f"  [ReCAudio worker] {line.rstrip()}")

    def generate(
        self,
        *,
        video_path: str | Path,
        collision_json: str | Path,
        output_stem: str,
        duration_sec: float,
    ) -> Path | None:
        if self.proc.poll() is not None:
            raise RuntimeError("ReCAudio worker is not running")
        assert self.proc.stdin is not None
        prompt = self.cfg.mmaudio_prompt
        try:
            with Path(collision_json).open("r", encoding="utf-8") as f:
                prompt = format_mmaudio_prompt(json.load(f), self.cfg)
        except Exception:
            prompt = self.cfg.mmaudio_prompt
        request = {
            "video_path": str(Path(video_path).expanduser().resolve()),
            "collision_json": str(Path(collision_json).expanduser().resolve()),
            "duration": float(duration_sec),
            "prompt": prompt,
            "negative_prompt": self.cfg.mmaudio_negative_prompt,
            "output_stem": output_stem,
            "cfg_strength": float(self.cfg.mmaudio_cfg_strength),
            "post_loudness_events": self.cfg.mmaudio_post_loudness_events,
        }
        self.proc.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        msg = self._read_json()
        self.last_response = msg
        if not msg.get("ok"):
            print(f"[ReCAudio] generation failed: {msg.get('error')}")
            return None
        path = Path(msg["path"])
        return path if path.exists() else None

    def close(self):
        if self.proc.poll() is not None:
            return
        try:
            assert self.proc.stdin is not None
            self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=20)
        except Exception:
            self.proc.kill()
            self.proc.wait(timeout=20)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


def analyze_collision_audio(
    audio_path: str | Path,
    cfg: PlaceTaskConfig = TASK_CFG,
    *,
    start_sec: float = 0.0,
    end_sec: float | None = None,
) -> dict[str, Any]:
    """Detect post-release impact count/loudness as audio evidence."""
    wav, sr = torchaudio.load(str(audio_path))
    if wav.ndim == 2:
        wav = wav.mean(dim=0)
    wav = wav.float()
    if start_sec > 0.0 or end_sec is not None:
        start = max(0, int(round(float(start_sec) * sr)))
        end = int(wav.numel()) if end_sec is None else min(int(wav.numel()), int(round(float(end_sec) * sr)))
        wav = wav[start:end] if end > start else wav[:0]
    if wav.numel() == 0:
        out = _audio_reward_from_stats([], -120.0, cfg)
        out.update(
            {
                "late_energy_ratio": 1.0,
                "late_energy_ratio_db": 0.0,
                "secondary_peak_prominence_db": 0.0,
                "secondary_peak_score": 1.0,
                "tail_linger_score": 1.0,
                "tail_decay_db": 0.0,
                "tail_decay_score": 1.0,
                "settle_time_sec": 1.0,
                "settle_time_score": 1.0,
                "flat_audio_score": 1.0,
            }
        )
        out["analysis_start_sec"] = float(start_sec)
        out["analysis_end_sec"] = float(end_sec) if end_sec is not None else None
        return out

    frame = max(1, int(round(0.020 * sr)))
    hop = max(1, int(round(0.005 * sr)))
    if wav.numel() < frame:
        wav = torch.nn.functional.pad(wav, (0, frame - wav.numel()))
    frames = wav.unfold(0, frame, hop)
    rms = torch.sqrt(torch.mean(frames * frames, dim=-1) + 1e-12).cpu().numpy()
    db = 20.0 * np.log10(rms + 1e-10)
    if db.size >= 5:
        db = np.convolve(db, np.ones(5, dtype=np.float64) / 5.0, mode="same")

    max_db = float(np.max(db)) if db.size else -120.0
    floor_db = float(np.percentile(db, 35)) if db.size else -120.0
    threshold = max(
        float(cfg.audio_event_floor_db),
        floor_db + float(cfg.audio_event_rel_db),
        max_db - float(getattr(cfg, "audio_event_peak_margin_db", 18.0)),
    )
    min_sep = max(1, int(round(float(cfg.audio_event_min_separation_sec) / 0.005)))

    peaks: list[dict[str, float]] = []
    last_peak = -min_sep
    for idx in range(1, max(1, len(db) - 1)):
        if idx >= len(db) - 1:
            break
        is_peak = db[idx] > threshold and db[idx] >= db[idx - 1] and db[idx] >= db[idx + 1]
        if not is_peak:
            continue
        peak = {
            "time_sec": idx * hop / sr,
            "peak_db": float(db[idx]),
            "impact_db": _local_rms_db(wav, sr, idx * hop / sr, cfg.audio_loudness_window_sec),
            "tail_db": _local_rms_db(
                wav,
                sr,
                idx * hop / sr + float(cfg.audio_tail_offset_sec),
                cfg.audio_tail_window_sec,
            ),
        }
        if idx - last_peak < min_sep:
            if peaks and db[idx] > peaks[-1]["peak_db"]:
                peaks[-1] = peak
                last_peak = idx
            continue
        peaks.append(peak)
        last_peak = idx

    flat_features = _audio_flat_features(wav, sr, db, hop, peaks, cfg)
    out = _audio_reward_from_stats(peaks, max_db, cfg)
    out.update(flat_features)
    out["analysis_start_sec"] = float(start_sec)
    out["analysis_end_sec"] = float(end_sec) if end_sec is not None else None
    return out


def attach_audio_observations(
    trajectory: list[dict[str, Any]],
    audio_path: str | Path,
    *,
    clip_start_sec: float,
    duration_sec: float,
    full_duration_sec: float = 0.0,
    bg_timeline: np.ndarray | None = None,
    cfg: PlaceTaskConfig = TASK_CFG,
) -> list[dict[str, Any]]:
    """Fill each transition with 10-frame audio features after ReCAudio dubbing.

    Frames inside [clip_start_sec, clip_start_sec + duration_sec] use ReCAudio
    features; frames outside fall back to the background-audio timeline (or zeros
    if bg_timeline is not provided).
    """
    mmaudio_timeline = build_audio_feature_timeline(audio_path, duration_sec=duration_sec, cfg=cfg)
    rebuilt: list[dict[str, Any]] = []
    frame_dt = 1.0 / max(float(cfg.vid_fps), 1e-6)
    clip_end = float(clip_start_sec) + float(duration_sec)
    for item in trajectory:
        copied = dict(item)
        copied["obs"] = dict(item["obs"])
        copied["next_obs"] = dict(item["next_obs"])
        info = item.get("info") or {}
        next_video_t = float(info.get("next_video_time_sec", info.get("video_time_sec", 0.0)))
        obs_video_t = float(info.get("obs_video_time_sec", next_video_t - frame_dt))

        obs_clip_t = obs_video_t - float(clip_start_sec)
        copied["obs"]["audio"] = _audio_stack_mixed(
            mmaudio_timeline, bg_timeline, obs_clip_t, obs_video_t, duration_sec, cfg=cfg
        )
        next_clip_t = next_video_t - float(clip_start_sec)
        copied["next_obs"]["audio"] = _audio_stack_mixed(
            mmaudio_timeline, bg_timeline, next_clip_t, next_video_t, duration_sec, cfg=cfg
        )
        rebuilt.append(copied)
    return rebuilt


def _audio_stack_mixed(
    mmaudio_timeline: np.ndarray,
    bg_timeline: np.ndarray | None,
    clip_time_sec: float,
    abs_video_t: float,
    duration_sec: float,
    *,
    cfg: PlaceTaskConfig = TASK_CFG,
) -> np.ndarray:
    if 0.0 <= float(clip_time_sec) < float(duration_sec):
        return audio_stack_at_time(mmaudio_timeline, clip_time_sec, cfg=cfg)
    if bg_timeline is not None and bg_timeline.size > 0:
        return audio_stack_at_time(bg_timeline, float(abs_video_t), cfg=cfg)
    return np.zeros((cfg.frame_stack, cfg.audio_obs_dim), dtype=np.float32)


def build_audio_feature_timeline(
    audio_path: str | Path,
    *,
    duration_sec: float,
    cfg: PlaceTaskConfig = TASK_CFG,
) -> np.ndarray:
    """Return one normalized mel vector per video frame in the dubbed clip."""
    wav, sr = torchaudio.load(str(audio_path))
    if wav.ndim == 2:
        wav = wav.mean(dim=0, keepdim=True)
    else:
        wav = wav.reshape(1, -1)
    wav = wav.float()
    target_sr = 44100
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
        sr = target_sr

    n_frames = max(1, int(np.ceil(float(duration_sec) * float(cfg.vid_fps))))
    if wav.numel() == 0:
        return np.zeros((n_frames, cfg.audio_obs_dim), dtype=np.float32)

    mel_fn = T.MelSpectrogram(
        sample_rate=sr,
        n_fft=1024,
        hop_length=512,
        n_mels=int(cfg.audio_obs_dim),
        power=2.0,
    )
    with torch.no_grad():
        mel = mel_fn(wav)
        mel_db = T.AmplitudeToDB(stype="power", top_db=80.0)(mel)[0].cpu().numpy()
    mel_db = np.clip((mel_db + 80.0) / 80.0, 0.0, 1.0).astype(np.float32)
    mel_times = np.arange(mel_db.shape[-1], dtype=np.float64) * 512.0 / float(sr)

    timeline = np.zeros((n_frames, cfg.audio_obs_dim), dtype=np.float32)
    for frame_idx in range(n_frames):
        start_t = frame_idx / max(float(cfg.vid_fps), 1e-6)
        end_t = (frame_idx + 1) / max(float(cfg.vid_fps), 1e-6)
        mask = (mel_times >= start_t) & (mel_times < end_t)
        if np.any(mask):
            timeline[frame_idx] = mel_db[:, mask].mean(axis=-1)
        else:
            nearest = int(np.argmin(np.abs(mel_times - 0.5 * (start_t + end_t))))
            timeline[frame_idx] = mel_db[:, nearest]
    return timeline


def build_background_audio_timeline(
    bg_wav_path: str | Path,
    n_frames: int,
    cfg: PlaceTaskConfig = TASK_CFG,
) -> np.ndarray:
    """Build a looping background-audio mel timeline for the full episode duration."""
    wav, sr = torchaudio.load(str(bg_wav_path))
    if wav.ndim == 2:
        wav = wav.mean(dim=0, keepdim=True)
    else:
        wav = wav.reshape(1, -1)
    wav = wav.float()
    target_sr = 44100
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
        sr = target_sr

    bg_len = int(wav.numel())
    frame_samples = int(round(float(sr) / float(cfg.vid_fps)))
    total_samples = n_frames * frame_samples
    if bg_len > 0 and total_samples > 0:
        repeats = (total_samples + bg_len - 1) // bg_len
        loomed = wav.repeat(1, repeats)[:, :total_samples]
    else:
        loomed = torch.zeros(1, total_samples, dtype=torch.float32)

    mel_fn = T.MelSpectrogram(
        sample_rate=sr,
        n_fft=1024,
        hop_length=512,
        n_mels=int(cfg.audio_obs_dim),
        power=2.0,
    )
    with torch.no_grad():
        mel = mel_fn(loomed)
        mel_db = T.AmplitudeToDB(stype="power", top_db=80.0)(mel)[0].cpu().numpy()
    mel_db = np.clip((mel_db + 80.0) / 80.0, 0.0, 1.0).astype(np.float32)
    mel_times = np.arange(mel_db.shape[-1], dtype=np.float64) * 512.0 / float(sr)

    timeline = np.zeros((n_frames, cfg.audio_obs_dim), dtype=np.float32)
    for frame_idx in range(n_frames):
        start_t = frame_idx / max(float(cfg.vid_fps), 1e-6)
        end_t = (frame_idx + 1) / max(float(cfg.vid_fps), 1e-6)
        mask = (mel_times >= start_t) & (mel_times < end_t)
        if np.any(mask):
            timeline[frame_idx] = mel_db[:, mask].mean(axis=-1)
        else:
            nearest = int(np.argmin(np.abs(mel_times - 0.5 * (start_t + end_t))))
            timeline[frame_idx] = mel_db[:, nearest]
    return timeline


def audio_stack_at_time(
    timeline: np.ndarray,
    clip_time_sec: float,
    *,
    cfg: PlaceTaskConfig = TASK_CFG,
) -> np.ndarray:
    stack = np.zeros((cfg.frame_stack, cfg.audio_obs_dim), dtype=np.float32)
    if timeline.size == 0:
        return stack
    if float(clip_time_sec) < 0.0:
        return stack
    end_idx = min(int(round(float(clip_time_sec) * float(cfg.vid_fps))), len(timeline) - 1)
    start_idx = end_idx - cfg.frame_stack + 1
    for dst_idx in range(cfg.frame_stack):
        src_idx = start_idx + dst_idx
        if 0 <= src_idx < len(timeline):
            stack[dst_idx] = timeline[src_idx]
    return stack


def _local_rms_db(
    wav: torch.Tensor,
    sr: int,
    center_sec: float,
    window_sec: float,
) -> float:
    if wav.numel() == 0:
        return -120.0
    win = max(1, int(round(float(window_sec) * sr)))
    center = int(round(float(center_sec) * sr))
    start = max(0, center - win // 2)
    end = min(int(wav.numel()), start + win)
    start = max(0, end - win)
    if end <= start:
        return -120.0
    segment = wav[start:end]
    rms = float(torch.sqrt(torch.mean(segment * segment) + 1e-12).item())
    return float(20.0 * np.log10(rms + 1e-10))


def _window_rms_db(
    wav: torch.Tensor,
    sr: int,
    start_sec: float,
    end_sec: float,
) -> float:
    if wav.numel() == 0:
        return -120.0
    start = max(0, int(round(float(start_sec) * sr)))
    end = min(int(wav.numel()), int(round(float(end_sec) * sr)))
    if end <= start:
        return -120.0
    segment = wav[start:end]
    rms = float(torch.sqrt(torch.mean(segment * segment) + 1e-12).item())
    return float(20.0 * np.log10(rms + 1e-10))


def _score_range(value: float, quiet: float, loud: float) -> float:
    return float(np.clip((float(value) - float(quiet)) / max(float(loud) - float(quiet), 1e-6), 0.0, 1.0))


def _audio_flat_features(
    wav: torch.Tensor,
    sr: int,
    db: np.ndarray,
    hop: int,
    peaks: list[dict[str, float]],
    cfg: PlaceTaskConfig,
) -> dict[str, float]:
    """Audio-only continuous flatness cues. Lower scores are flatter."""
    if not peaks:
        return {
            "late_energy_ratio": 1.0,
            "late_energy_ratio_db": 0.0,
            "secondary_peak_prominence_db": 0.0,
            "secondary_peak_score": 1.0,
            "tail_linger_score": 1.0,
            "tail_decay_db": 0.0,
            "tail_decay_score": 1.0,
            "settle_time_sec": 1.0,
            "settle_time_score": 1.0,
            "flat_audio_score": 1.0,
        }

    ranked = sorted(peaks, key=lambda p: float(p.get("peak_db", -120.0)), reverse=True)
    primary = ranked[0]
    primary_t = float(primary.get("time_sec", 0.0))
    impact_db = float(primary.get("impact_db", primary.get("peak_db", -120.0)))

    late_db = _window_rms_db(wav, sr, primary_t + 0.22, primary_t + 0.80)
    late_ratio_db = float(late_db - impact_db)
    late_energy_score = _score_range(late_ratio_db, -50.0, -28.0)

    secondary_db = max(
        [float(p.get("peak_db", -120.0)) for p in ranked[1:]],
        default=-120.0,
    )
    secondary_prominence_db = float(secondary_db - float(primary.get("peak_db", impact_db)))
    secondary_peak_score = _score_range(secondary_prominence_db, -22.0, -4.0)
    tail_linger_score = _score_range(float(primary.get("tail_db", -120.0)), -45.0, -34.0)

    early_tail_db = _window_rms_db(wav, sr, primary_t + 0.10, primary_t + 0.30)
    late_tail_db = _window_rms_db(wav, sr, primary_t + 0.45, primary_t + 0.85)
    tail_decay_db = float(early_tail_db - late_tail_db)
    tail_decay_score = 1.0 - float(np.clip((tail_decay_db - 3.0) / 15.0, 0.0, 1.0))

    settle_time = 1.0
    if db.size:
        primary_idx = int(round(primary_t * sr / max(1, hop)))
        floor = float(np.percentile(db, 35))
        threshold = max(floor + 6.0, float(primary.get("peak_db", impact_db)) - 24.0)
        start_idx = min(max(primary_idx, 0), len(db) - 1)
        end_idx = min(len(db), start_idx + max(1, int(round(1.0 * sr / max(1, hop)))))
        active = np.flatnonzero(db[start_idx:end_idx] >= threshold)
        if active.size:
            settle_time = float(active[-1] * hop / sr)
        else:
            settle_time = 0.0
    settle_time_score = _score_range(settle_time, 0.05, 0.25)

    flat_audio_score = float(
        0.30 * tail_linger_score
        + 0.30 * late_energy_score
        + 0.15 * secondary_peak_score
        + 0.10 * tail_decay_score
        + 0.15 * settle_time_score
    )
    return {
        "late_energy_ratio": float(late_energy_score),
        "late_energy_ratio_db": float(late_ratio_db),
        "secondary_peak_prominence_db": float(secondary_prominence_db),
        "secondary_peak_score": float(secondary_peak_score),
        "tail_linger_score": float(tail_linger_score),
        "tail_decay_db": float(tail_decay_db),
        "tail_decay_score": float(tail_decay_score),
        "settle_time_sec": float(settle_time),
        "settle_time_score": float(settle_time_score),
        "flat_audio_score": float(np.clip(flat_audio_score, 0.0, 1.0)),
    }


def _audio_reward_from_stats(
    peaks: list[dict[str, float]],
    max_db: float,
    cfg: PlaceTaskConfig,
) -> dict[str, Any]:
    """Compute the paper's contact-audio reward from extracted events.

    Validity-gated impact/tail
    scores, a centered gentleness reward, a single-event stability reward,
    a tail penalty, and an invalid-audio penalty.  Generated and recorded
    waveforms use this same function.
    """
    event_count = len(peaks)
    peak_db = max([p["peak_db"] for p in peaks], default=max_db)
    impact_db = max([p.get("impact_db", p["peak_db"]) for p in peaks], default=max_db)
    tail_db = max([p.get("tail_db", -120.0) for p in peaks], default=-120.0)
    min_valid_impact_db = float(getattr(cfg, "audio_min_valid_impact_db", -21.0))
    paper = compute_paper_audio_reward(
        event_count=event_count,
        impact_db=impact_db,
        tail_db=tail_db,
        min_valid_impact_db=min_valid_impact_db,
        impact_low_db=float(cfg.audio_gentle_db),
        impact_high_db=float(cfg.audio_hard_db),
        tail_low_db=float(cfg.audio_tail_quiet_db),
        tail_high_db=float(cfg.audio_tail_loud_db),
        alpha=float(getattr(cfg, "gentle_loudness_weight", 0.80)),
        reward_clip_min=float(getattr(cfg, "reward_clip_min", -12.0)),
        reward_clip_max=float(getattr(cfg, "reward_clip_max", 20.0)),
    )
    audio_valid = bool(paper["audio_valid"])
    gate = float(paper["audio_validity_gate"])
    abnormally_quiet = bool(event_count > 0 and not audio_valid)
    impact_score = float(paper["impact_score"])
    tail_quiet_score = float(paper["tail_score"])
    gentleness_score = float(paper["gentleness_score"])
    count_score = gate if event_count == 1 else 0.0
    stability_score = float(paper["stability_score"])
    gentleness_reward = float(paper["r_gentle"])
    stability_reward = float(paper["r_stable"])
    tail_penalty = float(paper["p_tail"])
    invalid_penalty = float(paper["p_invalid"])
    raw_reward = float(paper.get("reward_unclipped", paper["reward"]))
    reward = float(paper["reward"])
    gentle_gate = float(np.clip((gentleness_score - 0.65) / 0.35, 0.0, 1.0))
    quality = 0.50 * stability_score + 0.50 * gentleness_score

    return {
        "reward": float(reward),
        "raw_reward": float(raw_reward),
        "event_count": int(event_count),
        "peak_db": float(peak_db),
        "impact_db": float(impact_db),
        "tail_db": float(tail_db),
        "max_db": float(max_db),
        "count_score": float(count_score),
        "flat_score": float(count_score),
        "stability_score": float(stability_score),
        "audio_valid": bool(audio_valid),
        "audio_validity_gate": float(gate),
        "loudness_score": float(impact_score),
        "tail_quiet_score": float(tail_quiet_score),
        "gentleness_score": float(gentleness_score),
        "gentle_score": float(gentleness_score),
        "gentle_gate": float(gentle_gate),
        "impact_abnormally_quiet": bool(abnormally_quiet),
        "stable": bool(event_count == 1 and not abnormally_quiet),
        "flat": bool(event_count == 1 and not abnormally_quiet),
        # Evaluation/stage-transition criterion from the paper: validity plus
        # both calibrated quiet-anchor inequalities. S_gentle remains the
        # continuous reward score, not the binary success definition.
        "gentle": bool(
            audio_valid
            and impact_db <= float(cfg.audio_gentle_db)
            and tail_db <= float(cfg.audio_tail_quiet_db)
        ),
        "hard": bool(event_count > 0 and impact_db >= float(cfg.audio_hard_db)),
        "quality": float(quality),
        "contact_reward": 0.0,
        "stability_reward": float(stability_reward),
        "flatness_reward": float(stability_reward),
        "gentleness_reward": float(gentleness_reward),
        "tail_penalty": float(tail_penalty),
        "invalid_audio_penalty": float(invalid_penalty),
        "extra_event_penalty": 0.0,
        "silence_penalty": float(invalid_penalty),
        "reward_clip_adjust": 0.0,
        "peaks": peaks,
    }


def apply_audio_terminal_reward(
    trajectory: list[dict[str, Any]],
    audio_summary: dict[str, Any],
    cfg: PlaceTaskConfig = TASK_CFG,
) -> tuple[list[dict[str, Any]], float]:
    """Attach the episode-level audio reward to the terminal transition."""
    if not trajectory:
        return trajectory, 0.0
    rebuilt: list[dict[str, Any]] = []
    final_reward = float(trajectory[-1]["reward"])
    for idx, item in enumerate(trajectory):
        copied = dict(item)
        copied["info"] = dict(item.get("info", {}))
        if idx == len(trajectory) - 1:
            metrics = dict(copied["info"].get("placement_metrics", {}))
            collision = dict(copied["info"].get("audio_collision", {}))
            gate_result = compose_gate_reward(metrics, audio_summary, collision, cfg)
            gate_dict = gate_result_to_dict(gate_result)
            paper_reward = bool(getattr(cfg, "use_paper_audio_reward", True))
            copied["reward"] = float(
                audio_summary.get("reward", gate_result.terminal_reward)
                if paper_reward
                else gate_result.terminal_reward
            )
            comp = (
                {
                    "r_gentle": float(audio_summary.get("gentleness_reward", 0.0)),
                    "r_stable": float(audio_summary.get("stability_reward", 0.0)),
                    "p_tail": -float(audio_summary.get("tail_penalty", 0.0)),
                    "p_invalid": -float(audio_summary.get("invalid_audio_penalty", 0.0)),
                }
                if paper_reward
                else dict(gate_result.components)
            )
            copied["info"]["reward_components"] = comp
            copied["info"]["reward_total"] = copied["reward"]
            audio_payload = dict(audio_summary)
            audio_payload.update(
                {
                    "gate_level": gate_result.gate_level,
                    "gate_name": gate_result.gate_name,
                    "gate_fail_reason": gate_result.gate_fail_reason,
                    "terminal_reward": copied["reward"],
                    "paper_audio_reward": paper_reward,
                    "flat": gate_result.flat,
                    "flat_source": gate_result.flat_source,
                    "stable": bool(audio_summary.get("stable", False)) if paper_reward else gate_result.mujoco_stable,
                    "gentle": bool(audio_summary.get("gentle", False)) if paper_reward else gate_result.gentle,
                    "mujoco_stable": gate_result.mujoco_stable,
                    "audio_event_count": gate_result.audio_event_count,
                    "effective_audio_event_count": gate_result.effective_audio_event_count,
                    "event_deduped": gate_result.event_deduped,
                    "soft_extra_events": gate_result.soft_extra_events,
                    "drop_height_mm": gate_result.drop_height_mm,
                    "release_t": gate_result.release_t,
                    "early_release": gate_result.early_release,
                    "late_release": gate_result.late_release,
                    "release_too_fast": gate_result.release_too_fast,
                    "release_tilt_deg": gate_result.release_tilt_deg,
                    "release_linvel": gate_result.release_linvel,
                    "release_angvel": gate_result.release_angvel,
                    "final_tilt_deg": gate_result.final_tilt_deg,
                    "final_linvel": gate_result.final_linvel,
                    "final_angvel": gate_result.final_angvel,
                    "xy_slip": gate_result.xy_slip,
                    "post_release_bounce_mm": gate_result.post_release_bounce_mm,
                    "release_contact_force": gate_result.release_contact_force,
                    "release_contact_count": gate_result.release_contact_count,
                    "release_contact_penetration": gate_result.release_contact_penetration,
                    "gate_components": dict(gate_result.components),
                }
            )
            audio_summary.update(audio_payload)
            copied["info"]["audio_reward"] = audio_payload
            copied["info"]["gate_reward"] = gate_dict
            copied["info"]["gate_level"] = int(gate_result.gate_level)
            copied["info"]["gate_name"] = gate_result.gate_name
            copied["info"]["gate_fail_reason"] = gate_result.gate_fail_reason
            metrics["success"] = bool(
                audio_summary.get("gentle", False) and audio_summary.get("stable", False)
                if paper_reward
                else gate_result.gate_level >= SUCCESS_GATE_LEVEL
            )
            metrics["stable"] = bool(
                audio_summary.get("stable", False) if paper_reward else gate_result.mujoco_stable
            )
            metrics["mujoco_stable"] = bool(gate_result.mujoco_stable)
            metrics["flat"] = bool(gate_result.flat)
            metrics["gentle"] = bool(
                audio_summary.get("gentle", False) if paper_reward else gate_result.gentle
            )
            metrics["gate_level"] = int(gate_result.gate_level)
            metrics["gate_name"] = gate_result.gate_name
            metrics["gate_fail_reason"] = gate_result.gate_fail_reason
            metrics["audio_event_count"] = int(gate_result.audio_event_count)
            metrics["effective_audio_event_count"] = int(gate_result.effective_audio_event_count)
            metrics["event_deduped"] = bool(gate_result.event_deduped)
            metrics["soft_extra_events"] = int(gate_result.soft_extra_events)
            metrics["impact_db"] = float(gate_result.impact_db)
            metrics["tail_db"] = float(gate_result.tail_db)
            metrics["drop_height_mm"] = float(gate_result.drop_height_mm)
            metrics["release_t"] = float(gate_result.release_t)
            metrics["early_release"] = bool(gate_result.early_release)
            metrics["late_release"] = bool(gate_result.late_release)
            metrics["release_too_fast"] = bool(gate_result.release_too_fast)
            metrics["release_linvel"] = float(gate_result.release_linvel)
            metrics["release_angvel"] = float(gate_result.release_angvel)
            metrics["release_contact_force"] = float(gate_result.release_contact_force)
            metrics["release_contact_count"] = int(gate_result.release_contact_count)
            metrics["release_contact_penetration"] = float(gate_result.release_contact_penetration)
            metrics["reward"] = float(copied["reward"])
            copied["info"]["placement_metrics"] = metrics
            final_reward = float(copied["reward"])
            if paper_reward:
                _apply_paper_retrospective_credits(rebuilt, gate_result, audio_summary, cfg)
            else:
                _apply_valid_release_credit_to_prefix(rebuilt, gate_result, cfg)
                _apply_audio_credit_to_prefix(rebuilt, gate_result, audio_summary, cfg)
                _apply_mujoco_flat_credit_to_prefix(rebuilt, gate_result, cfg)
        rebuilt.append(copied)
    return rebuilt, final_reward


def _clip_transition_reward(item: dict[str, Any], cfg: PlaceTaskConfig) -> None:
    lo = float(getattr(cfg, "reward_clip_min", -12.0))
    hi = float(getattr(cfg, "reward_clip_max", 20.0))
    item["reward"] = float(np.clip(float(item.get("reward", 0.0)), lo, hi))
    info = dict(item.get("info", {}))
    info["reward_total"] = float(item["reward"])
    item["info"] = info


def _apply_paper_retrospective_credits(
    rebuilt_prefix: list[dict[str, Any]],
    gate_result: Any,
    audio_summary: dict[str, Any],
    cfg: PlaceTaskConfig,
) -> None:
    """Apply audio-derived credit assignment without redefining R_audio."""
    if not rebuilt_prefix:
        return

    impact_score = float(np.clip(audio_summary.get("loudness_score", 0.0), 0.0, 1.0))
    event_count = int(audio_summary.get("event_count", 0) or 0)
    impact_bad = impact_score < 1.0 - 1e-9
    multi_scale = float(min(3, max(1, event_count - 1)) / 3.0) if event_count > 1 else 0.0

    sample_n = max(0, int(getattr(cfg, "audio_credit_sample_n", 12)))
    for item in rebuilt_prefix[-sample_n:]:
        gate_weight = _release_gate_credit_weight(item, floor=0.10, power=1.0)
        loud_credit = -1.2 * (1.0 - impact_score) * gate_weight if impact_bad else 0.0
        multi_credit = -0.8 * multi_scale * gate_weight if event_count > 1 else 0.0
        descent_credit = _descent_action_credit(
            item,
            0.15 if impact_bad else 0.0,
            release_threshold=float(getattr(cfg, "release_threshold", 0.40)),
            min_descent=0.0,
            max_time_s=float(getattr(cfg, "audio_credit_descent_max_time_s", 1.0)),
            late_fade_s=float(getattr(cfg, "audio_credit_descent_late_fade_s", 0.35)),
        )
        release_t = float(getattr(gate_result, "release_t", 0.0) or 0.0)
        early_time = float(getattr(cfg, "audio_credit_early_release_time_s", 0.20))
        early_ramp = max(float(getattr(cfg, "audio_credit_early_release_ramp_s", 0.20)), 1e-6)
        early_raw = (
            -float(getattr(cfg, "audio_credit_early_loud_penalty", 0.35))
            * float(np.clip((early_time - release_t) / early_ramp, 0.0, 1.0))
            if impact_bad and release_t < early_time
            else 0.0
        )
        early_credit = _open_release_action_credit(
            item,
            early_raw,
            release_threshold=float(getattr(cfg, "release_threshold", 0.40)),
        )
        shaped = loud_credit + multi_credit + descent_credit + early_credit
        if abs(shaped) <= 1e-9:
            continue
        item["reward"] = float(item.get("reward", 0.0)) + shaped
        info = dict(item.get("info", {}))
        comp = dict(info.get("reward_components", {}))
        comp["c_loud"] = float(loud_credit)
        comp["c_multi"] = float(multi_credit)
        comp["c_descent"] = float(descent_credit)
        comp["c_early_open"] = float(early_credit)
        info["reward_components"] = comp
        item["info"] = info
        _clip_transition_reward(item, cfg)

    if bool(getattr(gate_result, "valid_release", False)):
        sample_n = max(0, int(getattr(cfg, "valid_release_credit_sample_n", 8)))
        credit = float(getattr(cfg, "valid_release_credit_reward", 0.40))
        threshold = float(getattr(cfg, "release_threshold", 0.40))
        for item in rebuilt_prefix[-sample_n:]:
            shaped = credit * _open_release_gate_credit_weight(item, threshold=threshold)
            if shaped <= 1e-9:
                continue
            item["reward"] = float(item.get("reward", 0.0)) + shaped
            info = dict(item.get("info", {}))
            comp = dict(info.get("reward_components", {}))
            comp["c_valid_release"] = float(shaped)
            info["reward_components"] = comp
            item["info"] = info
            _clip_transition_reward(item, cfg)


def _apply_valid_release_credit_to_prefix(
    rebuilt_prefix: list[dict[str, Any]],
    gate_result: Any,
    cfg: PlaceTaskConfig,
):
    """Credit the actual valid release event without using height or audio quality.

    This only applies after the environment has confirmed a release before
    pre-release table contact. It teaches SAC that opening the gripper is the
    required task event, while ReCAudio still decides whether the release was
    gentle/flat.
    """
    if int(gate_result.gate_level) <= 0 or not rebuilt_prefix:
        return
    sample_n = int(getattr(cfg, "valid_release_credit_sample_n", 0))
    credit = float(getattr(cfg, "valid_release_credit_reward", 0.0))
    if sample_n <= 0 or credit <= 0.0:
        return
    release_time_weight = _release_time_credit_weight(gate_result, cfg)
    if release_time_weight <= 1e-9:
        return
    threshold = float(getattr(cfg, "release_threshold", 0.40))
    for item in rebuilt_prefix[-sample_n:]:
        weight = _open_release_gate_credit_weight(item, threshold=threshold)
        if weight <= 1e-9:
            continue
        shaped = credit * weight * release_time_weight
        item["reward"] = float(item.get("reward", 0.0)) + shaped
        info = dict(item.get("info", {}))
        comp = dict(info.get("reward_components", {}))
        comp["r_valid_release_credit"] = float(comp.get("r_valid_release_credit", 0.0)) + shaped
        info["reward_components"] = comp
        info["reward_total"] = float(item["reward"])
        info["valid_release_credit"] = float(shaped)
        info["valid_release_credit_weight"] = float(weight)
        info["valid_release_time_weight"] = float(release_time_weight)
        info["valid_release_gate_level"] = int(gate_result.gate_level)
        item["info"] = info


def _apply_audio_credit_to_prefix(
    rebuilt_prefix: list[dict[str, Any]],
    gate_result: Any,
    audio_summary: dict[str, Any],
    cfg: PlaceTaskConfig,
):
    sample_n = int(getattr(cfg, "audio_credit_sample_n", 0))
    if sample_n <= 0 or not rebuilt_prefix:
        return

    credit = _audio_credit_value(gate_result, audio_summary, cfg)
    descent_credit = _audio_descent_credit_value(gate_result, cfg)
    early_loud_credit = _early_loud_release_credit_value(gate_result, cfg)
    if abs(credit) <= 1e-9 and abs(descent_credit) <= 1e-9 and abs(early_loud_credit) <= 1e-9:
        return

    gate_weighted = bool(getattr(cfg, "audio_credit_release_gate_weighted", True))
    weight_floor = float(np.clip(getattr(cfg, "audio_credit_release_gate_floor", 0.10), 0.0, 1.0))
    weight_power = max(0.1, float(getattr(cfg, "audio_credit_release_gate_power", 1.0)))
    for item in rebuilt_prefix[-sample_n:]:
        weight = (
            _release_gate_credit_weight(item, floor=weight_floor, power=weight_power)
            if gate_weighted and credit < 0.0
            else 1.0
        )
        shaped_credit = float(credit) * float(weight)
        shaped_descent_credit = _descent_action_credit(
            item,
            descent_credit,
            release_threshold=float(getattr(cfg, "release_threshold", 0.40)),
            min_descent=float(getattr(cfg, "audio_credit_descent_action_min", 0.05)),
            max_time_s=float(getattr(cfg, "audio_credit_descent_max_time_s", 1.0)),
            late_fade_s=float(getattr(cfg, "audio_credit_descent_late_fade_s", 0.35)),
        )
        shaped_early_loud_credit = _open_release_action_credit(
            item,
            early_loud_credit,
            release_threshold=float(getattr(cfg, "release_threshold", 0.40)),
        )
        shaped_total = shaped_credit + shaped_descent_credit + shaped_early_loud_credit
        if abs(shaped_total) <= 1e-9:
            continue
        item["reward"] = float(item.get("reward", 0.0)) + shaped_total
        info = dict(item.get("info", {}))
        comp = dict(info.get("reward_components", {}))
        comp["r_audio_credit"] = float(comp.get("r_audio_credit", 0.0)) + shaped_total
        comp["r_audio_loud_release_credit"] = (
            float(comp.get("r_audio_loud_release_credit", 0.0)) + shaped_credit
        )
        comp["r_audio_loud_descent_credit"] = (
            float(comp.get("r_audio_loud_descent_credit", 0.0)) + shaped_descent_credit
        )
        comp["r_audio_early_loud_release_credit"] = (
            float(comp.get("r_audio_early_loud_release_credit", 0.0)) + shaped_early_loud_credit
        )
        info["reward_components"] = comp
        info["reward_total"] = float(item["reward"])
        info["audio_credit"] = shaped_total
        info["audio_credit_raw"] = float(credit)
        info["audio_descent_credit_raw"] = float(descent_credit)
        info["audio_early_loud_credit_raw"] = float(early_loud_credit)
        info["audio_credit_action_weight"] = float(weight)
        info["audio_descent_credit"] = float(shaped_descent_credit)
        info["audio_early_loud_release_credit"] = float(shaped_early_loud_credit)
        info["audio_credit_gate_level"] = int(gate_result.gate_level)
        info["audio_credit_fail_reason"] = gate_result.gate_fail_reason
        item["info"] = info


def _apply_mujoco_flat_credit_to_prefix(
    rebuilt_prefix: list[dict[str, Any]],
    gate_result: Any,
    cfg: PlaceTaskConfig,
):
    if str(getattr(gate_result, "flat_source", "")).strip().lower() != "mujoco":
        return
    sample_n = int(getattr(cfg, "mujoco_flat_credit_sample_n", 0))
    if sample_n <= 0 or not rebuilt_prefix:
        return

    release_tilt = abs(float(getattr(gate_result, "release_tilt_deg", 0.0) or 0.0))
    good = float(
        getattr(cfg, "gate_mujoco_flat_release_tilt_deg", getattr(cfg, "release_tilt_gate_deg", 8.0))
    )
    near = max(good + 1e-6, float(getattr(cfg, "mujoco_flat_credit_near_deg", 12.0)))
    bad = max(good + 1e-6, float(getattr(cfg, "gate_mujoco_flat_release_tilt_bad_deg", 28.0)))
    tilt_error = float(np.clip((release_tilt - good) / (bad - good), 0.0, 1.0))
    near_score = 1.0 - float(np.clip((release_tilt - good) / (near - good), 0.0, 1.0))

    gate_level = int(getattr(gate_result, "gate_level", 0))
    fail_reason = str(getattr(gate_result, "gate_fail_reason", "") or "")
    if gate_level >= SUCCESS_GATE_LEVEL:
        if release_tilt > good:
            raw_credit = -float(getattr(cfg, "mujoco_flat_credit_penalty", 0.0)) * tilt_error
        else:
            raw_credit = float(getattr(cfg, "mujoco_flat_credit_success_reward", 0.0)) * (1.0 - tilt_error)
    elif gate_level == 3 and fail_reason == "release_tilt_not_flat":
        if release_tilt <= near:
            raw_credit = float(getattr(cfg, "mujoco_flat_credit_near_reward", 0.0)) * near_score
        else:
            penalty_scale = float(getattr(cfg, "mujoco_flat_credit_near_penalty_scale", 1.0))
            raw_credit = -float(getattr(cfg, "mujoco_flat_credit_penalty", 0.0)) * penalty_scale * tilt_error
    else:
        return
    if abs(raw_credit) <= 1e-9:
        return

    window = rebuilt_prefix[-sample_n:]
    denom = max(1, len(window))
    pose_weight_scale = float(np.clip(getattr(cfg, "mujoco_flat_credit_pose_weight", 0.50), 0.0, 1.0))
    for idx, item in enumerate(window):
        recency_weight = float((idx + 1) / denom)
        pose_weight = _mujoco_flat_pose_weight(item, good_deg=good, bad_deg=bad)
        if raw_credit < 0.0:
            pose_multiplier = (1.0 - pose_weight_scale) + pose_weight_scale * pose_weight
        else:
            pose_multiplier = 1.0
        shaped = float(raw_credit) * recency_weight * pose_multiplier
        if abs(shaped) <= 1e-9:
            continue
        item["reward"] = float(item.get("reward", 0.0)) + shaped
        info = dict(item.get("info", {}))
        comp = dict(info.get("reward_components", {}))
        comp["r_mujoco_flat_credit"] = float(comp.get("r_mujoco_flat_credit", 0.0)) + shaped
        info["reward_components"] = comp
        info["reward_total"] = float(item["reward"])
        info["mujoco_flat_credit"] = float(shaped)
        info["mujoco_flat_credit_raw"] = float(raw_credit)
        info["mujoco_flat_credit_pose_weight"] = float(pose_weight)
        info["mujoco_flat_credit_release_tilt_deg"] = float(release_tilt)
        info["mujoco_flat_credit_gate_level"] = int(gate_level)
        item["info"] = info


def _mujoco_flat_pose_weight(item: dict[str, Any], *, good_deg: float, bad_deg: float) -> float:
    info = item.get("info", {})
    if isinstance(info, dict):
        pose_tilt = info.get("desired_tilt_deg")
        if pose_tilt is None:
            roll = info.get("desired_roll_deg")
            pitch = info.get("desired_pitch_deg")
            if roll is not None and pitch is not None:
                try:
                    pose_tilt = float(np.hypot(float(roll), float(pitch)))
                except (TypeError, ValueError):
                    pose_tilt = None
        if pose_tilt is not None:
            try:
                return float(np.clip((abs(float(pose_tilt)) - good_deg) / (bad_deg - good_deg), 0.0, 1.0))
            except (TypeError, ValueError):
                pass

    action = np.asarray(item.get("action", []), dtype=np.float32).reshape(-1)
    if action.size >= 3:
        return float(np.clip(np.linalg.norm(action[1:3]) / np.sqrt(2.0), 0.0, 1.0))
    return 1.0


def _release_time_credit_weight(gate_result: Any, cfg: PlaceTaskConfig) -> float:
    min_time = float(getattr(cfg, "valid_release_credit_min_time_s", 0.0))
    if min_time <= 0.0:
        return 1.0
    release_t = float(getattr(gate_result, "release_t", 0.0) or 0.0)
    ramp = max(float(getattr(cfg, "valid_release_credit_time_ramp_s", min_time)), 1e-6)
    return float(np.clip((release_t - min_time) / ramp, 0.0, 1.0))


def _release_gate_credit_weight(item: dict[str, Any], *, floor: float, power: float) -> float:
    action = np.asarray(item.get("action", []), dtype=np.float32).reshape(-1)
    if action.size == 0:
        return 1.0
    # Action dim 3 is release_gate in [-1, 1].  Convert it to a soft opening
    # weight so audio credit mostly affects states where the policy wanted to open.
    release_gate = float(action[-1])
    normalized = float(np.clip((release_gate + 1.0) * 0.5, 0.0, 1.0))
    weighted = float(np.power(normalized, power))
    return float(np.clip(max(floor, weighted), 0.0, 1.0))


def _open_release_gate_credit_weight(item: dict[str, Any], *, threshold: float) -> float:
    action = np.asarray(item.get("action", []), dtype=np.float32).reshape(-1)
    if action.size == 0:
        return 0.0
    release_gate = float(action[-1])
    return float(np.clip((release_gate - threshold) / max(1.0 - threshold, 1e-6), 0.0, 1.0))


def _open_release_action_credit(item: dict[str, Any], credit: float, *, release_threshold: float) -> float:
    if abs(float(credit)) <= 1e-9:
        return 0.0
    return float(credit) * _open_release_gate_credit_weight(item, threshold=release_threshold)


def _descent_action_credit(
    item: dict[str, Any],
    credit: float,
    *,
    release_threshold: float,
    min_descent: float,
    max_time_s: float,
    late_fade_s: float,
) -> float:
    if abs(float(credit)) <= 1e-9:
        return 0.0
    time_weight = _descent_credit_time_weight(item, max_time_s=max_time_s, late_fade_s=late_fade_s)
    if time_weight <= 1e-9:
        return 0.0
    action = np.asarray(item.get("action", []), dtype=np.float32).reshape(-1)
    if action.size < 4:
        return 0.0
    delta_z = float(action[0])
    release_gate = float(action[-1])
    if release_gate > release_threshold or delta_z >= -abs(min_descent):
        return 0.0
    descent_strength = float(np.clip((-delta_z - abs(min_descent)) / max(1.0 - abs(min_descent), 1e-6), 0.0, 1.0))
    close_strength = float(np.clip((release_threshold - release_gate) / max(release_threshold + 1.0, 1e-6), 0.0, 1.0))
    return float(credit) * descent_strength * close_strength * time_weight


def _descent_credit_time_weight(
    item: dict[str, Any],
    *,
    max_time_s: float,
    late_fade_s: float,
) -> float:
    if max_time_s <= 0.0:
        return 1.0
    info = item.get("info", {})
    if not isinstance(info, dict):
        return 1.0
    t = info.get("next_video_time_sec", info.get("obs_video_time_sec", None))
    if t is None:
        return 1.0
    try:
        time_s = float(t)
    except (TypeError, ValueError):
        return 1.0
    if time_s <= max_time_s:
        return 1.0
    fade = max(float(late_fade_s), 1e-6)
    return float(np.clip(1.0 - (time_s - max_time_s) / fade, 0.0, 1.0))


def _audio_credit_value(gate_result: Any, audio_summary: dict[str, Any], cfg: PlaceTaskConfig) -> float:
    gate_level = int(gate_result.gate_level)
    if gate_level >= SUCCESS_GATE_LEVEL:
        loudness_score = float(audio_summary.get("loudness_score", 0.0) or 0.0)
        if bool(getattr(cfg, "gate_g5_refine", False)):
            min_fraction = float(getattr(cfg, "audio_credit_success_min_fraction_refine", 0.25))
        else:
            min_fraction = float(getattr(cfg, "audio_credit_success_min_fraction", 0.75))
        scaled = min_fraction + (1.0 - min_fraction) * float(np.clip(loudness_score, 0.0, 1.0))
        return float(getattr(cfg, "audio_credit_success_reward", 0.0)) * scaled

    fail_reason = str(gate_result.gate_fail_reason or "")
    if gate_level == 2 and fail_reason.startswith("impact_"):
        loudness_score = float(audio_summary.get("loudness_score", 0.0) or 0.0)
        loudness_error = float(np.clip(1.0 - loudness_score, 0.0, 1.0))
        return -float(getattr(cfg, "audio_credit_loud_penalty", 0.0)) * loudness_error

    if gate_level == 3 and int(gate_result.audio_event_count) > 1:
        extra_events = min(3, max(1, int(gate_result.audio_event_count) - 1))
        event_error = float(extra_events / 3.0)
        return -float(getattr(cfg, "audio_credit_multi_event_penalty", 0.0)) * event_error

    return 0.0


def _audio_descent_credit_value(gate_result: Any, cfg: PlaceTaskConfig) -> float:
    gate_level = int(gate_result.gate_level)
    fail_reason = str(gate_result.gate_fail_reason or "")
    if gate_level == 2 and fail_reason.startswith("impact_"):
        return float(getattr(cfg, "audio_credit_loud_descent_reward", 0.0))
    return 0.0


def _early_loud_release_credit_value(gate_result: Any, cfg: PlaceTaskConfig) -> float:
    gate_level = int(gate_result.gate_level)
    fail_reason = str(gate_result.gate_fail_reason or "")
    if gate_level != 2 or not fail_reason.startswith("impact_"):
        return 0.0
    release_t = float(getattr(gate_result, "release_t", 0.0) or 0.0)
    early_time = float(getattr(cfg, "audio_credit_early_release_time_s", 0.0))
    penalty = float(getattr(cfg, "audio_credit_early_loud_penalty", 0.0))
    if early_time <= 0.0 or penalty <= 0.0 or release_t >= early_time:
        return 0.0
    ramp = max(float(getattr(cfg, "audio_credit_early_release_ramp_s", early_time)), 1e-6)
    weight = float(np.clip((early_time - release_t) / ramp, 0.0, 1.0))
    return -penalty * weight


def cleanup_audio_artifacts(*paths: str | Path | None):
    for path in paths:
        if path is None:
            continue
        Path(path).unlink(missing_ok=True)
