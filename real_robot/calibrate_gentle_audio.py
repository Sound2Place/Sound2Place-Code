"""Gentle-volume calibration tool (real USB microphone, device 5).

WHY: the policy's "gentle" judgement is purely audio-driven. The reward uses
S_gentle = 0.8*S_impact + 0.2*S_tail, while evaluation/stage transition require
valid audio, impact_db <= theta_imp^low, and tail_db <= theta_tail^low.
The sim thresholds (audio_gentle_db=-16.5, audio_hard_db=-12.5) were tuned on
ReCAudio's synthetic audio. Real training overrides them through real_config.py
because your USB mic has a lower absolute dBFS scale.

WHAT THIS DOES: record short clips of you placing an object (tagged gentle / hard),
analyse each with the SAME analyze_collision_audio used in training (so the
numbers match the gate exactly), then suggest audio_gentle_db / audio_hard_db
that separate your gentle vs hard placements. Saves WAVs + gentle_calibration.json.

RUN:  python calibrate_gentle_audio.py            # device 5, 4s window
      python calibrate_gentle_audio.py --seconds 5 --device 5
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import real_paths
from real_audio_compat import ensure_torchaudio_load

ensure_torchaudio_load()  # let analyze_collision_audio read WAVs via soundfile

from audio_recorder import AudioRecorder
from audio_reward import analyze_collision_audio
from real_config import RealRobotConfig, build_task_cfg


def _load_task_cfg(ckpt_path: str | None):
    """Use the checkpoint's own audio thresholds when available (source of
    truth), else fall back to the config defaults."""
    import torch
    rcfg = RealRobotConfig()
    ck_task = None
    if ckpt_path:
        try:
            head = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            ck_task = head.get("task_cfg")
            del head
        except Exception as exc:
            print(f"[warn] could not read thresholds from {ckpt_path}: {exc!r}; using defaults")
    return build_task_cfg(rcfg, ck_task)


def analyse_clip(wav_path: str, cfg) -> dict:
    """Run the training-identical analysis over the whole clip."""
    return analyze_collision_audio(wav_path, cfg, start_sec=0.0, end_sec=None)


def gentle_pass_db(cfg) -> float:
    """Quiet impact anchor used by the binary gentleness criterion."""
    return float(cfg.audio_gentle_db)


def report_sample(idx: int, label: str, stats: dict, cfg) -> None:
    ec = int(stats.get("event_count", 0))
    impact = float(stats.get("impact_db", -120.0))
    tail = float(stats.get("tail_db", -120.0))
    loud = float(stats.get("loudness_score", 0.0))
    tailq = float(stats.get("tail_quiet_score", 0.0))
    gentle_score = float(stats.get("gentle_score", stats.get("gentleness_score", 0.0)))
    gentle = bool(stats.get("gentle", False))
    print(
        f"  [{idx:02d} {label:6s}] events={ec} impact_db={impact:6.1f} tail_db={tail:6.1f} "
        f"| loudness={loud:.2f} tail_quiet={tailq:.2f} gentle_score={gentle_score:.2f} "
        f"-> gentle={'YES' if gentle else 'no '}"
    )


def record_one(mic: AudioRecorder, seconds: float) -> "tuple[np.ndarray, str]":
    """Record one clip: start, wait `seconds` (you place the object during it), stop."""
    mic.start_clip(pre_roll_sec=0.0)
    t0 = time.time()
    while time.time() - t0 < seconds:
        time.sleep(0.05)
    audio = mic.stop_clip()
    return audio


def suggest_thresholds(
    gentle_impacts: list[float],
    hard_impacts: list[float],
    stable_tails: list[float],
    rocking_tails: list[float],
    designated_impacts: list[float],
    cfg,
) -> dict:
    """Pick audio_gentle_db / audio_hard_db that separate the two groups.

    gentle_db ~ at/above the loudest gentle impact (so all gentle samples score
    loudness>=~1); hard_db ~ at/below the quietest hard impact (so hard samples
    score loudness~0). If the groups overlap, fall back to the midpoint and warn.
    """
    out = {
        "current_audio_gentle_db": float(cfg.audio_gentle_db),
        "current_audio_hard_db": float(cfg.audio_hard_db),
        "n_gentle": len(gentle_impacts),
        "n_hard": len(hard_impacts),
    }
    if len(designated_impacts) >= 5:
        out["suggested_audio_min_valid_impact_db"] = round(
            float(np.mean(designated_impacts[:5]) - 7.0), 2
        )
    else:
        out["validity_note"] = "record at least five designated contacts for tau_min"
    if gentle_impacts:
        out["suggested_audio_gentle_db"] = round(float(np.percentile(gentle_impacts, 75)), 2)
    if hard_impacts:
        out["suggested_audio_hard_db"] = round(float(np.percentile(hard_impacts, 25)), 2)
    if stable_tails:
        out["suggested_audio_tail_quiet_db"] = round(float(np.percentile(stable_tails, 75)), 2)
    if rocking_tails:
        out["suggested_audio_tail_loud_db"] = round(float(np.percentile(rocking_tails, 25)), 2)
    if not gentle_impacts or not hard_impacts:
        out["note"] = "need at least one gentle AND one hard sample with a detected event to suggest thresholds"
        return out

    g_arr = np.asarray(gentle_impacts, dtype=np.float64)
    h_arr = np.asarray(hard_impacts, dtype=np.float64)
    gentle_loudest = float(g_arr.max())   # loudest 'gentle' placement (dB)
    hard_quietest = float(h_arr.min())    # quietest 'hard' placement (dB)
    out.update({
        "gentle_impact_db_mean": float(g_arr.mean()),
        "gentle_impact_db_loudest": gentle_loudest,
        "hard_impact_db_mean": float(h_arr.mean()),
        "hard_impact_db_quietest": hard_quietest,
    })

    if gentle_loudest < hard_quietest:
        # clean separation: gentle threshold just above loudest gentle, hard just
        # below quietest hard, with a small margin.
        margin = 0.25 * (hard_quietest - gentle_loudest)
        suggested_gentle = gentle_loudest + margin
        suggested_hard = hard_quietest - margin
        out["separation"] = "clean"
    else:
        # overlap: gentle and hard placements produced similar peak levels.
        mid = 0.5 * (gentle_loudest + hard_quietest)
        suggested_gentle = mid - 2.0
        suggested_hard = mid + 2.0
        out["separation"] = "overlap (samples not well separated; collect more or place more distinctly)"

    # keep gentle < hard (loudness formula requires it)
    if suggested_hard <= suggested_gentle:
        suggested_hard = suggested_gentle + 4.0
    out["separation_check_audio_gentle_db"] = round(float(suggested_gentle), 2)
    out["separation_check_audio_hard_db"] = round(float(suggested_hard), 2)
    out["how_to_apply"] = (
        "Copy the four suggested anchors and tau_min into the corresponding "
        "RealRobotConfig real_*_dbfs fields for this object-surface condition."
    )
    return out


def main():
    ap = argparse.ArgumentParser(description="Calibrate gentle placement volume on the real mic")
    ap.add_argument("--device", type=int, default=5, help="audio input device index (default 5)")
    ap.add_argument("--seconds", type=float, default=4.0, help="record window per sample")
    ap.add_argument("--samplerate", type=int, default=44100)
    ap.add_argument("--ckpt", type=str, default=None,
                    help="checkpoint to read current thresholds from (default: project sac_early_stop.pt)")
    ap.add_argument("--out", type=str, default=None,
                    help="output dir (default real_robot/data_real/gentle_calib_<ts>)")
    args = ap.parse_args()

    ckpt = args.ckpt or str(real_paths.default_checkpoint_path())
    cfg = _load_task_cfg(ckpt)
    out_dir = Path(args.out) if args.out else (real_paths.HERE / "data_real" /
                                               f"gentle_calib_{time.strftime('%Y%m%d_%H%M%S')}")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Gentle-volume calibration  (uses the SAME analysis as training)")
    print(f"  device={args.device}  window={args.seconds}s  out={out_dir}")
    print(f"  current thresholds: audio_gentle_db={cfg.audio_gentle_db}  audio_hard_db={cfg.audio_hard_db}")
    print(f"  gentle gate passes when a single impact is <= ~{gentle_pass_db(cfg):.1f} dB (on the training scale)")
    print("=" * 70)
    print("For each sample: press Enter, then place the object during the recording window.")
    print("Labels: g=gentle impact, h=harsh impact, s=stable tail, r=rocking tail, q=finish.\n")

    samples: list[dict] = []
    gentle_impacts: list[float] = []
    hard_impacts: list[float] = []
    stable_tails: list[float] = []
    rocking_tails: list[float] = []
    designated_impacts: list[float] = []

    with AudioRecorder(device=args.device, samplerate=args.samplerate, channels=1) as mic:
        idx = 0
        while True:
            cmd = input(f"[sample {idx:02d}] label g/h/s/r/q: ").strip().lower()
            if cmd in ("q", "quit"):
                break
            if cmd not in ("g", "h", "s", "r"):
                print("  please type g, h, s, r, or q")
                continue
            label = {"g": "gentle", "h": "hard", "s": "stable", "r": "rocking"}[cmd]
            print(f"  recording {args.seconds}s... place the object now")
            audio = record_one(mic, args.seconds)
            wav_path = str(out_dir / f"{idx:02d}_{label}.wav")
            mic.save_audio(audio, wav_path)
            stats = analyse_clip(wav_path, cfg)
            report_sample(idx, label, stats, cfg)

            impact = float(stats.get("impact_db", -120.0))
            has_event = int(stats.get("event_count", 0)) > 0
            samples.append({
                "idx": idx, "label": label, "wav": wav_path,
                "event_count": int(stats.get("event_count", 0)),
                "impact_db": impact, "tail_db": float(stats.get("tail_db", -120.0)),
                "loudness_score": float(stats.get("loudness_score", 0.0)),
                "gentle_score": float(stats.get("gentle_score", stats.get("gentleness_score", 0.0))),
                "gentle": bool(stats.get("gentle", False)),
            })
            if has_event:
                designated_impacts.append(impact)
                if cmd == "g":
                    gentle_impacts.append(impact)
                elif cmd == "h":
                    hard_impacts.append(impact)
                elif cmd == "s":
                    stable_tails.append(float(stats.get("tail_db", -120.0)))
                elif cmd == "r":
                    rocking_tails.append(float(stats.get("tail_db", -120.0)))
            else:
                print("  (no impact event detected in this clip; not used for thresholds)")
            idx += 1

    suggestion = suggest_thresholds(
        gentle_impacts,
        hard_impacts,
        stable_tails,
        rocking_tails,
        designated_impacts,
        cfg,
    )
    result = {"samples": samples, "suggestion": suggestion}
    (out_dir / "gentle_calibration.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("SUGGESTION")
    for k, v in suggestion.items():
        print(f"  {k}: {v}")
    print(f"\nsaved -> {out_dir / 'gentle_calibration.json'}")
    print("=" * 70)


if __name__ == "__main__":
    main()
