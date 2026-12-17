"""Train the learned Event Loudness Calibrator (ELC) gain-MLP for ReCAudio.

Fits a lightweight 2-layer SiLU MLP mapping (drop_height_mm / height_ref,
pre_loudness_norm) -> bounded gain (dB) applied through a Gaussian envelope
around the primary contact event followed by a smooth soft-limiter.
"""

import argparse
import csv
import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.interpolate import PchipInterpolator


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_mono(path: Path) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(str(path), always_2d=True, dtype="float32")
    return audio.mean(axis=1).astype(np.float64), int(sr)


def max_rms_db(audio: np.ndarray, sr: int, window_sec: float = 0.20) -> tuple[float, float]:
    win = max(1, int(round(window_sec * sr)))
    if len(audio) < win:
        rms = float(np.sqrt(np.mean(audio ** 2) + 1e-12))
        return 20.0 * math.log10(rms + 1e-12), len(audio) / max(2 * sr, 1)
    cum = np.cumsum(audio ** 2)
    cum = np.insert(cum, 0, 0.0)
    rms = np.sqrt((cum[win:] - cum[:-win]) / win + 1e-12)
    best_idx = int(np.argmax(rms))
    return 20.0 * math.log10(float(rms[best_idx]) + 1e-12), (best_idx + win // 2) / sr


def local_sliding_rms_db(
    audio: np.ndarray,
    event_t: float,
    sr: int,
    *,
    window_sec: float = 0.20,
    search_radius_sec: float = 0.15,
    hop_sec: float = 0.005,
) -> tuple[float, float]:
    """Match demo_collision._sliding_window_loudness for train/inference parity."""
    if len(audio) == 0:
        return -120.0, max(0.0, float(event_t))
    win = max(1, int(round(window_sec * sr)))
    half = win // 2
    hop = max(1, int(round(hop_sec * sr)))
    center_start = max(0, int(round((event_t - search_radius_sec) * sr)))
    center_end = min(len(audio) - 1, int(round((event_t + search_radius_sec) * sr)))
    best_rms = 0.0
    best_center = max(0, min(len(audio) - 1, int(round(event_t * sr))))
    for center in range(center_start, center_end + 1, hop):
        start = max(0, center - half)
        end = min(len(audio), start + win)
        if end - start <= 0:
            continue
        rms = float(np.sqrt(np.mean(audio[start:end] ** 2) + 1e-12))
        if rms > best_rms:
            best_rms = rms
            best_center = center
    return 20.0 * math.log10(best_rms + 1e-10), best_center / sr


def height_from_name(name: str) -> float | None:
    match = re.search(r"_h([0-9.]+)mm", name)
    return float(match.group(1)) if match else None


def event_time_from_info(info: dict) -> float:
    src = info.get("collision", info)
    events = src.get("collision_events") or []
    if events:
        event = min(events, key=lambda e: float(e.get("start_t", float("inf"))))
        return float(event.get("start_t", src.get("contact_t", 0.0)))
    return float(src.get("contact_t", 0.0))


def binned_median(rows: list[dict], bin_mm: float = 2.0, key: str = "db") -> list[dict]:
    bins: dict[float, list[float]] = {}
    for row in rows:
        h = round(float(row["height_mm"]) / bin_mm) * bin_mm
        bins.setdefault(h, []).append(float(row[key]))
    return [
        {"bin_height_mm": h, "median_db": float(np.median(vals)), "count": len(vals)}
        for h, vals in sorted(bins.items())
    ]


class RealLoudnessCurve:
    def __init__(self, real_rows: list[dict]):
        bins = binned_median(real_rows)
        if len(bins) < 2:
            raise ValueError("Need at least two distinct height bins in real_dir to fit target curve.")
        self.x = np.asarray([b["bin_height_mm"] for b in bins], dtype=np.float64)
        self.y = np.asarray([b["median_db"] for b in bins], dtype=np.float64)
        self.interp = PchipInterpolator(self.x, self.y, extrapolate=False)

    def __call__(self, height_mm: float) -> float:
        h = float(height_mm)
        if h <= self.x[0]:
            return float(self.y[0])
        if h >= self.x[-1]:
            return float(self.y[-1])
        return float(self.interp(h))


class GainMLP(nn.Module):
    def __init__(
        self,
        max_gain_db: float,
        min_gain_db: float,
        input_dim: int,
        output_activation: str = "sigmoid",
    ):
        super().__init__()
        self.max_gain_db = float(max_gain_db)
        self.min_gain_db = float(min_gain_db)
        self.output_activation = str(output_activation)
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if self.output_activation == "tanh":
            bound = max(abs(self.max_gain_db), abs(self.min_gain_db))
            return bound * torch.tanh(self.net(features))
        span = self.max_gain_db - self.min_gain_db
        return self.min_gain_db + span * torch.sigmoid(self.net(features))


def event_window(audio: np.ndarray, sr: int, center_sec: float, window_sec: float = 0.20) -> np.ndarray:
    win = max(1, int(round(window_sec * sr)))
    center = int(round(float(center_sec) * sr))
    start = center - win // 2
    end = start + win
    pad_left = max(0, -start)
    pad_right = max(0, end - len(audio))
    start = max(0, start)
    end = min(len(audio), end)
    chunk = audio[start:end]
    if pad_left or pad_right:
        chunk = np.pad(chunk, (pad_left, pad_right))
    if len(chunk) != win:
        chunk = np.pad(chunk[:win], (0, max(0, win - len(chunk[:win]))))
    return chunk.astype(np.float32)


def rms_db_np(audio: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.asarray(audio, dtype=np.float64) ** 2) + 1e-12))
    return 20.0 * math.log10(rms + 1e-12)


def gaussian_gain_envelope(length: int, sr: int, center_sec: float, sigma_sec: float) -> np.ndarray:
    t = np.arange(length, dtype=np.float64) / float(sr)
    return np.exp(-0.5 * ((t - float(center_sec)) / max(float(sigma_sec), 1e-6)) ** 2)


def soft_limiter(audio: np.ndarray, drive: float = 0.8) -> np.ndarray:
    drive = max(float(drive), 1e-6)
    return np.tanh(drive * audio) / math.tanh(drive)


def postprocess_audio(audio: np.ndarray, sr: int, event_t: float, gain_db: float, sigma_sec: float,
                      limiter_drive: float) -> np.ndarray:
    env = gaussian_gain_envelope(len(audio), sr, event_t, sigma_sec)
    gain = np.power(10.0, (float(gain_db) * env) / 20.0)
    out = audio * gain
    out = soft_limiter(out, drive=limiter_drive)
    out = np.clip(out, -0.999, 0.999)
    return out.astype(np.float32)


def _find_audio_file(directory: Path) -> Path | None:
    for name in ("audio.wav", "audio.flac"):
        cand = directory / name
        if cand.exists():
            return cand
    return None


def collect_real_recordings(real_dir: Path, max_height_mm: float) -> list[dict]:
    rows = []
    if not real_dir.exists():
        raise FileNotFoundError(f"Real recordings directory not found: {real_dir}")
    for sample_dir in sorted(real_dir.iterdir()):
        if not sample_dir.is_dir():
            continue
        audio_path = _find_audio_file(sample_dir)
        if audio_path is None:
            continue
        meta = load_json(sample_dir / "meta.json") if (sample_dir / "meta.json").exists() else {}
        info = load_json(sample_dir / "collision_info.json") if (sample_dir / "collision_info.json").exists() else {}
        height = float(meta.get("drop_height_mm", info.get("drop_height_mm", 0.0)))
        if height >= max_height_mm:
            continue
        audio, sr = load_mono(audio_path)
        db, center = max_rms_db(audio, sr)
        rows.append({"name": sample_dir.name, "height_mm": height, "db": db, "center_sec": center})
    return rows


def _find_info_for_generated(audio_path: Path, sim_dir: Path | None) -> Path | None:
    sidecar = audio_path.with_suffix(".json")
    if sidecar.exists():
        return sidecar
    if sim_dir is None or not sim_dir.exists():
        return None
    stem = audio_path.stem
    for candidate_id in (stem, re.sub(r"(_raw|_gen|_audio)$", "", stem)):
        for fname in ("info.json", "collision_info.json"):
            cand = sim_dir / candidate_id / fname
            if cand.exists():
                return cand
    return None


def collect_generated(gen_dir: Path, sim_dir: Path | None, max_height_mm: float) -> list[dict]:
    if not gen_dir.exists():
        raise FileNotFoundError(f"Generated audio directory not found: {gen_dir}")
    audio_files = sorted(list(gen_dir.glob("*.flac")) + list(gen_dir.glob("*.wav")))
    rows = []
    for path in audio_files:
        info_path = _find_info_for_generated(path, sim_dir)
        if info_path is None:
            continue
        info = load_json(info_path)
        src = info.get("collision", info)
        height = src.get("drop_height_mm", height_from_name(path.name))
        if height is None or float(height) >= max_height_mm:
            continue
        event_t = event_time_from_info(info)
        audio, sr = load_mono(path)
        pre_db, center = local_sliding_rms_db(audio, event_t, sr)
        rows.append({
            "name": path.stem,
            "height_mm": float(height),
            "event_t": event_t,
            "pre_db": pre_db,
            "pre_center_sec": center,
            "path": str(path),
        })
    return rows


def _torch_sliding_max_rms_db(
    audio_chunks: torch.Tensor,
    win_samples: int,
    hop_samples: int,
) -> torch.Tensor:
    """Differentiable 200ms sliding-window max RMS matching inference & evaluation."""
    if audio_chunks.shape[-1] <= win_samples:
        rms = torch.sqrt(audio_chunks.square().mean(dim=-1) + 1e-12)
        return 20.0 * torch.log10(rms + 1e-10)
    sq = audio_chunks.square().unsqueeze(1)  # (B, 1, L)
    rms = F.avg_pool1d(sq, kernel_size=win_samples, stride=hop_samples).sqrt().squeeze(1)
    peak_rms = rms.amax(dim=-1)
    return 20.0 * torch.log10(peak_rms + 1e-10)


def train_gain_model(
    train_rows: list[dict],
    *,
    height_ref_mm: float,
    max_gain_db: float,
    min_gain_db: float,
    output_activation: str,
    iterations: int,
    lr: float,
    sigma_sec: float,
    limiter_drive: float,
    use_pre_loudness: bool,
    overshoot_weight: float,
    calibration_loss_weight: float,
    gain_fit_weight: float,
    batch_size: int,
    weight_decay: float,
    warmup_steps: int,
    pre_db_jitter_db: float,
    seed: int,
) -> GainMLP:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    features = []
    for r in train_rows:
        row = [r["height_mm"] / max(height_ref_mm, 1e-6)]
        if use_pre_loudness:
            row.append((r["pre_db"] + 30.0) / 24.0)
        features.append(row)
    x = torch.tensor(features, dtype=torch.float32, device=device)
    y = torch.tensor([r["target_gain_db"] for r in train_rows], dtype=torch.float32, device=device)

    # Extract a 0.50s neighborhood [event_t - 0.25s, event_t + 0.25s] so the
    # 0.20s sliding window searches exactly [event_t - 0.15s, event_t + 0.15s].
    chunks = []
    envs = []
    targets = []
    sr_ref = 44100
    for row in train_rows:
        audio, sr = load_mono(Path(row["path"]))
        sr_ref = sr
        chunk = event_window(audio, sr, row["event_t"], window_sec=0.50)
        env = gaussian_gain_envelope(len(chunk), sr, len(chunk) / (2 * sr), sigma_sec)
        row["pre_event_db"] = rms_db_np(event_window(audio, sr, row["event_t"], window_sec=0.20))
        chunks.append(chunk)
        envs.append(env.astype(np.float32))
        targets.append(float(row["target_db"]))

    chunk_tensor = torch.tensor(np.stack(chunks), dtype=torch.float32, device=device)
    env_tensor = torch.tensor(np.stack(envs), dtype=torch.float32, device=device)
    target_db_tensor = torch.tensor(targets, dtype=torch.float32, device=device)
    win_samples = max(1, int(round(0.20 * sr_ref)))
    hop_samples = max(1, int(round(0.005 * sr_ref)))

    model = GainMLP(
        max_gain_db=max_gain_db,
        min_gain_db=min_gain_db,
        input_dim=x.shape[1],
        output_activation=output_activation,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=weight_decay)

    full_batch = int(batch_size) <= 0 or int(batch_size) >= len(train_rows)
    eff_bs = len(train_rows) if full_batch else max(1, int(batch_size))
    generator = torch.Generator(device=device).manual_seed(int(seed))
    drive = max(float(limiter_drive), 1e-6)
    drive_denom = math.tanh(drive)

    for step in range(int(iterations)):
        if full_batch:
            xb, yb, cb, eb, tb = x, y, chunk_tensor, env_tensor, target_db_tensor
        else:
            indices = torch.randint(0, len(train_rows), (eff_bs,), generator=generator, device=device)
            xb, yb = x[indices], y[indices]
            cb, eb, tb = chunk_tensor[indices], env_tensor[indices], target_db_tensor[indices]

        if warmup_steps > 0 and step < warmup_steps:
            warmup_scale = float(step + 1) / float(warmup_steps)
            for group in opt.param_groups:
                group["lr"] = float(lr) * warmup_scale

        # Physically exact waveform-level gain augmentation: scaling the input
        # waveform by +u dB shifts pre_db by +u dB and target_gain by -u dB,
        # teaching the MLP a smooth feedback surface across unseen loudness offsets.
        if use_pre_loudness and pre_db_jitter_db > 0.0:
            jitter = (torch.rand(xb.shape[0], device=device, generator=generator) * 2.0 - 1.0) * float(pre_db_jitter_db)
            xb_in = xb.clone()
            xb_in[:, 1] = xb_in[:, 1] + jitter / 24.0
            cb_in = cb * torch.pow(10.0, jitter[:, None] / 20.0)
            yb_in = torch.clamp(yb - jitter, min_gain_db, max_gain_db)
        else:
            xb_in, cb_in, yb_in = xb, cb, yb

        pred = model(xb_in).squeeze(1)
        gain_loss = F.huber_loss(pred, yb_in, delta=1.0)
        gain = torch.pow(10.0, pred[:, None] * eb / 20.0)
        post = cb_in * gain
        post = torch.tanh(drive * post) / drive_denom
        post = torch.clamp(post, -0.999, 0.999)
        post_db = _torch_sliding_max_rms_db(post, win_samples, hop_samples)
        loud_loss = F.huber_loss(post_db, tb, delta=1.0)
        overshoot_loss = F.relu(post_db - tb).square().mean()
        loss = (
            float(calibration_loss_weight) * loud_loss
            + float(overshoot_weight) * overshoot_loss
            + float(gain_fit_weight) * gain_loss
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return model.cpu().eval()


def write_rows(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})


def plot_comparison(real_rows: list[dict], gen_rows: list[dict], out_path: Path) -> None:
    real_bins = binned_median(real_rows)
    post_bins = binned_median(gen_rows, key="post_db")
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.scatter([r["height_mm"] for r in real_rows], [r["db"] for r in real_rows],
               s=8, alpha=0.30, color="darkorange", label="Real recordings")
    ax.scatter([r["height_mm"] for r in gen_rows], [r["post_db"] for r in gen_rows],
               s=8, alpha=0.35, color="steelblue", label="Generated after ELC")
    ax.plot([b["bin_height_mm"] for b in real_bins], [b["median_db"] for b in real_bins],
            color="darkorange", linewidth=2.5, label="Real median trend")
    ax.plot([b["bin_height_mm"] for b in post_bins], [b["median_db"] for b in post_bins],
            color="steelblue", linewidth=2.5, label="ELC median trend")
    ax.set_xlabel("Drop height (mm)")
    ax.set_ylabel("Event RMS 200ms (dB)")
    ax.set_title("ReCAudio Event Loudness Calibration (ELC)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def trend_stats(real_rows: list[dict], gen_rows: list[dict], key: str) -> tuple[float, float, float]:
    real_map = {b["bin_height_mm"]: b["median_db"] for b in binned_median(real_rows)}
    gen_map = {b["bin_height_mm"]: b["median_db"] for b in binned_median(gen_rows, key=key)}
    common = sorted(set(real_map) & set(gen_map))
    if not common:
        return 0.0, 0.0, 0.0
    diffs = np.asarray([gen_map[h] - real_map[h] for h in common], dtype=np.float64)
    return float(np.mean(np.abs(diffs))), float(np.mean(diffs)), float(np.max(np.abs(diffs)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the ReCAudio Event Loudness Calibrator (ELC)")
    parser.add_argument("--real_dir", type=Path, required=True,
                        help="Directory of real drop recordings (<sample>/audio.wav + meta.json/collision_info.json)")
    parser.add_argument("--gen_dir", type=Path, required=True,
                        help="Directory of uncalibrated ReCAudio outputs (*.wav or *.flac)")
    parser.add_argument("--sim_dir", type=Path, default=None,
                        help="Optional directory of simulation collision info (<sample>/info.json) if JSONs are not next to gen_dir audio")
    parser.add_argument("--out_dir", type=Path, default=Path("./output/elc"),
                        help="Directory for calibrated audio, plots, and metrics")
    parser.add_argument("--out_ckpt", type=Path, default=None,
                        help="Output checkpoint path (defaults to <out_dir>/recaudio_elc.pt)")
    parser.add_argument("--max_height_mm", type=float, default=85.0)
    parser.add_argument("--sigma_sec", type=float, default=0.20)
    parser.add_argument("--max_gain_db", type=float, default=6.0)
    parser.add_argument("--min_gain_db", type=float, default=-5.0)
    parser.add_argument("--output_activation", choices=["sigmoid", "tanh"], default="sigmoid")
    parser.add_argument("--limiter_drive", type=float, default=0.8)
    parser.add_argument("--use_pre_loudness", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overshoot_weight", type=float, default=0.15)
    parser.add_argument("--calibration_loss_weight", type=float, default=1.0)
    parser.add_argument("--gain_fit_weight", type=float, default=0.15)
    parser.add_argument("--iterations", "--epochs", dest="iterations", type=int, default=1500)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--batch_size", type=int, default=0,
                        help="Mini-batch size (0 = full-batch optimization over all training clips)")
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--warmup_steps", type=int, default=50)
    parser.add_argument("--pre_db_jitter_db", type=float, default=3.0,
                        help="Random waveform gain augmentation (dB) during ELC training for smooth cross-domain transfer")
    parser.add_argument("--seed", type=int, default=14159265)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    audio_out = args.out_dir / "audio"
    metrics_out = args.out_dir / "metrics"
    audio_out.mkdir(parents=True, exist_ok=True)
    metrics_out.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.out_ckpt if args.out_ckpt is not None else (args.out_dir / "recaudio_elc.pt")
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    real_rows = collect_real_recordings(args.real_dir.expanduser(), args.max_height_mm)
    gen_rows = collect_generated(
        args.gen_dir.expanduser(),
        args.sim_dir.expanduser() if args.sim_dir is not None else None,
        args.max_height_mm,
    )
    if not real_rows or not gen_rows:
        raise RuntimeError(f"Insufficient samples: real={len(real_rows)}, generated={len(gen_rows)}")

    curve = RealLoudnessCurve(real_rows)
    for row in gen_rows:
        target = curve(row["height_mm"])
        row["target_db"] = target
        row["target_gain_db"] = float(np.clip(target - row["pre_db"], args.min_gain_db, args.max_gain_db))

    model = train_gain_model(
        gen_rows,
        height_ref_mm=args.max_height_mm,
        max_gain_db=args.max_gain_db,
        min_gain_db=args.min_gain_db,
        output_activation=args.output_activation,
        iterations=args.iterations,
        lr=args.lr,
        sigma_sec=args.sigma_sec,
        limiter_drive=args.limiter_drive,
        use_pre_loudness=args.use_pre_loudness,
        overshoot_weight=args.overshoot_weight,
        calibration_loss_weight=args.calibration_loss_weight,
        gain_fit_weight=args.gain_fit_weight,
        batch_size=args.batch_size,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        pre_db_jitter_db=args.pre_db_jitter_db,
        seed=args.seed,
    )

    torch.save({
        "model_state_dict": model.state_dict(),
        "sigma_sec": args.sigma_sec,
        "max_gain_db": args.max_gain_db,
        "min_gain_db": args.min_gain_db,
        "height_ref_mm": args.max_height_mm,
        "use_pre_loudness": args.use_pre_loudness,
        "limiter_drive": args.limiter_drive,
        "output_activation": args.output_activation,
        "calibration_loss_weight": args.calibration_loss_weight,
        "iterations": args.iterations,
        "batch_size": args.batch_size,
        "weight_decay": args.weight_decay,
        "warmup_steps": args.warmup_steps,
        "seed": args.seed,
    }, ckpt_path)

    for row in gen_rows:
        with torch.no_grad():
            features = [row["height_mm"] / max(args.max_height_mm, 1e-6)]
            if args.use_pre_loudness:
                features.append((row["pre_db"] + 30.0) / 24.0)
            x = torch.tensor([features], dtype=torch.float32)
            gain_db = float(model(x).item())
        audio, sr = load_mono(Path(row["path"]))
        post = postprocess_audio(audio, sr, row["event_t"], gain_db, args.sigma_sec, args.limiter_drive)
        out_path = audio_out / f"{row['name']}.flac"
        sf.write(str(out_path), post, sr)
        post_db, post_center = local_sliding_rms_db(post.astype(np.float64), row["event_t"], sr)
        post_event_db = rms_db_np(event_window(post.astype(np.float64), sr, row["event_t"]))
        row["gain_db"] = gain_db
        row["post_db"] = post_db
        row["post_event_db"] = post_event_db
        row["post_center_sec"] = post_center
        row["post_path"] = str(out_path)

    write_rows(metrics_out / "real_recordings_200ms.csv", real_rows,
               ["name", "height_mm", "db", "center_sec"])
    write_rows(metrics_out / "elc_calibrated_200ms.csv", gen_rows,
               ["name", "height_mm", "event_t", "pre_db", "pre_event_db", "target_db",
                "target_gain_db", "gain_db", "post_db", "post_event_db", "pre_center_sec",
                "post_center_sec", "path", "post_path"])
    plot_comparison(real_rows, gen_rows, metrics_out / "elc_calibration_curve.png")

    pre_mae, pre_mean, pre_max = trend_stats(real_rows, gen_rows, "pre_db")
    post_mae, post_mean, post_max = trend_stats(real_rows, gen_rows, "post_db")
    gains = np.asarray([r["gain_db"] for r in gen_rows], dtype=np.float64)
    summary = metrics_out / "summary.md"
    summary.write_text(
        "# ReCAudio ELC Training Summary\n\n"
        f"- generated samples: {len(gen_rows)}\n"
        f"- real samples: {len(real_rows)}\n"
        f"- gain_db mean/min/max: {gains.mean():.3f} / {gains.min():.3f} / {gains.max():.3f}\n"
        f"- before median-trend MAE: {pre_mae:.3f} dB (mean diff {pre_mean:.3f} dB, max {pre_max:.3f} dB)\n"
        f"- after median-trend MAE: {post_mae:.3f} dB (mean diff {post_mean:.3f} dB, max {post_max:.3f} dB)\n"
        f"- checkpoint: `{ckpt_path}`\n",
        encoding="utf-8",
    )
    print(summary.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
