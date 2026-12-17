"""Extract audio latents, optional CLIP/SynchFormer visual features, and collision
metadata from drop recordings into a memmap TensorDict for ReCAudio training.

Expected layout for each sample directory under --data_dirs:
  <sample_id>/
    audio.wav
    collision_info.json
    meta.json           (optional)
    video.mp4           (optional; encoded with CLIP+SynchFormer when --use_video_features is set)

Usage (from ReCAudio/):
  torchrun --standalone --nproc_per_node=1 training/extract_collision_latents.py \
      --data_dirs /path/to/recordings \
      --pre_contact_offsets 0.7 1.0 1.3 \
      --output_dir ./data/latents
"""

import json
import logging
import os
import sys
from argparse import ArgumentParser, BooleanOptionalAction
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import tensordict as td
import torch
import torch.distributed as distributed
import torchaudio
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from demo_collision import resolve_weight_path
from mmaudio.eval_utils import load_video
from mmaudio.model.sequence_config import CONFIG_44K, CONFIG_44K_3S
from mmaudio.model.utils.features_utils import FeaturesUtils
from mmaudio.utils.dist_utils import local_rank, world_size

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

SAMPLING_RATE = 44100
CLIP_DIM = 1024
SYNC_DIM = 768
MAX_COLLISION_EVENTS = 16
# Per-event fields: [start_t, end_t, peak_force, impulse, contact_vel, rms_peak, rms_norm]
COLLISION_EVENT_DIM = 7

log = logging.getLogger()
log.setLevel(logging.INFO)


def _make_caption(drop_h: float,
                  object_desc: str = "an object",
                  surface_desc: str = "a surface") -> str:
    h_int = round(float(drop_h))
    if h_int <= 5:
        action, sound = "gently placed", "a very soft, barely audible contact sound"
    elif h_int <= 15:
        action, sound = "gently placed", "a soft and gentle contact sound"
    elif h_int <= 35:
        action, sound = "lightly dropped", "a soft contact sound"
    elif h_int <= 60:
        action, sound = "dropped", "a clear impact sound"
    elif h_int <= 100:
        action, sound = "dropped", "a moderately loud impact sound"
    else:
        action, sound = "dropped", "a loud impact sound"
    return (
        f"Silence, then {object_desc} is {action} onto {surface_desc} from {h_int}mm above, "
        f"producing {sound} upon contact."
    )


def _primary_contact_time(info: dict) -> float | None:
    events = info.get("collision_events") or []
    valid_starts = [
        float(ev["start_t"]) for ev in events
        if isinstance(ev, dict) and ev.get("start_t") is not None
    ]
    if valid_starts:
        return min(valid_starts)
    for key in ("contact_t", "contact_time"):
        if info.get(key) is not None:
            return float(info[key])
    return None


class CollisionRecordingDataset(Dataset):
    """Loads (audio, collision_info, optional video) tuples for latent extraction."""

    def __init__(self,
                 data_dirs: list[Path],
                 num_audio_samples: int,
                 duration_sec: float,
                 use_video_features: bool,
                 crop_around_contact: bool = True,
                 pre_contact_offsets: list[float] | None = None,
                 object_desc: str = "an object",
                 surface_desc: str = "a surface"):
        self.num_audio_samples = num_audio_samples
        self.duration_sec = float(duration_sec)
        self.use_video_features = bool(use_video_features)
        self.crop_around_contact = bool(crop_around_contact)
        offsets = [float(o) for o in (pre_contact_offsets or [1.0])]
        self.samples = []
        for data_dir in data_dirs:
            if not data_dir.exists():
                continue
            for d in sorted(data_dir.iterdir()):
                if not d.is_dir():
                    continue
                audio_path = d / "audio.wav"
                collision_path = d / "collision_info.json"
                if not (audio_path.exists() and collision_path.exists()):
                    continue
                with collision_path.open("r", encoding="utf-8") as f:
                    collision_info = json.load(f)
                meta = {}
                meta_path = d / "meta.json"
                if meta_path.exists():
                    with meta_path.open("r", encoding="utf-8") as f:
                        meta = json.load(f)
                video_path = d / "video.mp4"
                drop_h = collision_info.get("drop_height_mm", meta.get("drop_height_mm", 0.0))
                caption = str(meta.get("caption", _make_caption(drop_h, object_desc, surface_desc)))
                active_offsets = offsets if self.crop_around_contact else [None]
                for offset in active_offsets:
                    sample_id = (
                        d.name if len(active_offsets) == 1
                        else f"{d.name}_off{int(round(offset * 1000)):04d}"
                    )
                    self.samples.append({
                        "id": sample_id,
                        "audio_path": str(audio_path),
                        "video_path": str(video_path) if video_path.exists() else "",
                        "collision_info": collision_info,
                        "caption": caption,
                        "pre_contact_offset": offset,
                    })
        if local_rank == 0:
            log.info("Found %d collision recording samples", len(self.samples))
        self.resampler: dict[int, torchaudio.transforms.Resample] = {}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        try:
            return self._load(sample)
        except Exception as e:
            log.error("Error loading %s: %s", sample["id"], e)
            return None

    def _load(self, sample):
        audio_chunk, sample_rate = torchaudio.load(sample["audio_path"])
        audio_chunk = audio_chunk.mean(dim=0)
        if sample_rate != SAMPLING_RATE:
            if sample_rate not in self.resampler:
                self.resampler[sample_rate] = torchaudio.transforms.Resample(
                    sample_rate, SAMPLING_RATE,
                    lowpass_filter_width=64,
                    rolloff=0.9475937167399596,
                    resampling_method="sinc_interp_kaiser",
                    beta=14.769656459379492,
                )
            audio_chunk = self.resampler[sample_rate](audio_chunk)

        info = sample["collision_info"]
        audio_len_sec = audio_chunk.shape[0] / float(SAMPLING_RATE)
        crop_start = 0.0
        if self.crop_around_contact and sample["pre_contact_offset"] is not None:
            contact_t = _primary_contact_time(info)
            if contact_t is not None and audio_len_sec > self.duration_sec + 1e-3:
                max_start = max(0.0, audio_len_sec - self.duration_sec)
                crop_start = min(max(0.0, contact_t - float(sample["pre_contact_offset"])), max_start)

        start_idx = int(round(crop_start * SAMPLING_RATE))
        audio_chunk = audio_chunk[start_idx:start_idx + self.num_audio_samples]
        if audio_chunk.shape[0] < self.num_audio_samples:
            audio_chunk = torch.nn.functional.pad(
                audio_chunk, (0, self.num_audio_samples - audio_chunk.shape[0]))
        audio_chunk = audio_chunk[:self.num_audio_samples]

        raw_events = info.get("collision_events", [])
        shifted_events = []
        for ev in raw_events:
            st = float(ev.get("start_t", 0.0)) - crop_start
            en = float(ev.get("end_t", ev.get("start_t", 0.0))) - crop_start
            if en < 0.0 or st > self.duration_sec:
                continue
            st_c = max(0.0, min(self.duration_sec, st))
            en_c = max(st_c + 0.04, min(self.duration_sec, en))
            shifted_events.append((st_c, en_c, ev))
        shifted_events.sort(key=lambda item: item[0])

        collision_events_tensor = torch.zeros(MAX_COLLISION_EVENTS, COLLISION_EVENT_DIM)
        for i, (st_c, en_c, ev) in enumerate(shifted_events[:MAX_COLLISION_EVENTS]):
            collision_events_tensor[i, 0] = st_c
            collision_events_tensor[i, 1] = en_c
            collision_events_tensor[i, 2] = float(ev.get("peak_force", 0.0))
            collision_events_tensor[i, 3] = float(ev.get("impulse", 0.0))
            collision_events_tensor[i, 4] = float(ev.get("contact_vel", 0.0))
            collision_events_tensor[i, 5] = float(ev.get("rms_peak", 0.0))
            collision_events_tensor[i, 6] = float(ev.get("rms_norm", 0.0))

        collision_global = torch.tensor([
            float(info.get("drop_height_mm", 0.0)),
            float(info.get("effective_mass", 0.0)),
            float(min(len(shifted_events), MAX_COLLISION_EVENTS)),
        ])

        clip_frames = None
        sync_frames = None
        if self.use_video_features and sample["video_path"]:
            video_info = load_video(
                Path(sample["video_path"]),
                self.duration_sec,
                load_all_frames=False,
                start_sec=crop_start,
            )
            clip_frames = video_info.clip_frames
            sync_frames = video_info.sync_frames

        return {
            "id": sample["id"],
            "caption": sample["caption"],
            "audio": audio_chunk,
            "collision_events": collision_events_tensor,
            "collision_global": collision_global,
            "has_video": clip_frames is not None,
            "clip_frames": clip_frames,
            "sync_frames": sync_frames,
        }


def error_avoidance_collate(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    return {
        "id": [b["id"] for b in batch],
        "caption": [b["caption"] for b in batch],
        "audio": torch.stack([b["audio"] for b in batch]),
        "collision_events": torch.stack([b["collision_events"] for b in batch]),
        "collision_global": torch.stack([b["collision_global"] for b in batch]),
        "has_video": [b["has_video"] for b in batch],
        "clip_frames": [b["clip_frames"] for b in batch],
        "sync_frames": [b["sync_frames"] for b in batch],
    }


@torch.inference_mode()
def extract():
    distributed.init_process_group(backend="nccl", timeout=timedelta(hours=2))
    log.info("Initialized: local_rank=%d, world_size=%d", local_rank, world_size)

    parser = ArgumentParser(description="Extract ReCAudio training latents into a TensorDict memmap")
    parser.add_argument("--data_dirs", nargs="+", type=Path, required=True,
                        help="One or more directories containing <sample_id>/ recording folders")
    parser.add_argument("--output_dir", type=Path, default=Path("./data/latents"),
                        help="Output directory for memmap and TSV manifest")
    parser.add_argument("--duration", type=float, choices=[3.0, 8.0], default=3.0,
                        help="Audio/video duration in seconds (paper uses 3.0)")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--use_video_features", action="store_true", default=False,
                        help="Encode CLIP and SynchFormer features whenever video.mp4 is present (disabled by default)")
    parser.add_argument("--no_video_features", dest="use_video_features", action="store_false",
                        help="Fill clip_features/sync_features with zeros (default)")
    parser.add_argument("--crop_around_contact", action=BooleanOptionalAction, default=True,
                        help="Crop long recordings around the primary contact timestamp into duration-second windows")
    parser.add_argument("--pre_contact_offsets", nargs="+", type=float, default=[1.0],
                        help="Seconds before primary contact for contact-centered cropping (e.g. 0.7 1.0 1.3 for training augmentation)")
    parser.add_argument("--object_desc", type=str, default="an object",
                        help="Default object phrase when meta.json has no caption")
    parser.add_argument("--surface_desc", type=str, default="a surface",
                        help="Default surface phrase when meta.json has no caption")
    parser.add_argument("--vae_ckpt", type=Path, default=None,
                        help="Optional path to v1-44.pth (defaults to weights/ or ext_weights/)")
    parser.add_argument("--synchformer_ckpt", type=Path, default=None,
                        help="Optional path to synchformer_state_dict.pth (defaults to weights/ or ext_weights/)")
    args = parser.parse_args()

    seq_cfg = CONFIG_44K_3S if args.duration == 3.0 else CONFIG_44K
    num_audio_samples = seq_cfg.num_audio_frames
    clip_seq_len = seq_cfg.clip_seq_len
    sync_seq_len = seq_cfg.sync_seq_len

    output_dir = args.output_dir.expanduser()
    latent_dir = output_dir / "video-latents"
    memmap_dir = output_dir / "memmap"

    torch.cuda.set_device(local_rank)
    vae_path = resolve_weight_path("v1-44.pth", args.vae_ckpt)
    synchformer_ckpt = resolve_weight_path("synchformer_state_dict.pth", args.synchformer_ckpt)

    feature_extractor = FeaturesUtils(
        tod_vae_ckpt=vae_path,
        enable_conditions=True,
        bigvgan_vocoder_ckpt=None,
        synchformer_ckpt=synchformer_ckpt,
        mode="44k",
        need_vae_encoder=True,
    ).eval().cuda()

    dataset = CollisionRecordingDataset(
        [Path(d).expanduser() for d in args.data_dirs],
        num_audio_samples,
        args.duration,
        use_video_features=args.use_video_features,
        crop_around_contact=args.crop_around_contact,
        pre_contact_offsets=args.pre_contact_offsets,
        object_desc=args.object_desc,
        surface_desc=args.surface_desc,
    )
    sampler = DistributedSampler(dataset, rank=local_rank, shuffle=False)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        sampler=sampler,
        drop_last=False,
        collate_fn=error_avoidance_collate,
    )

    latent_dir.mkdir(parents=True, exist_ok=True)
    log.info("Number of samples: %d | batches: %d", len(dataset), len(loader))

    for curr_iter, data in enumerate(tqdm(loader)):
        if data is None:
            continue
        bs = len(data["id"])
        output = {"id": data["id"], "caption": data["caption"]}

        audio = data["audio"].cuda()
        dist = feature_extractor.encode_audio(audio)
        output["mean"] = dist.mean.detach().cpu().transpose(1, 2)
        output["std"] = dist.std.detach().cpu().transpose(1, 2)

        clip_feats = torch.zeros(bs, clip_seq_len, CLIP_DIM)
        sync_feats = torch.zeros(bs, sync_seq_len, SYNC_DIM)
        if args.use_video_features:
            for bi in range(bs):
                if data["has_video"][bi]:
                    cf = data["clip_frames"][bi].unsqueeze(0).cuda()
                    sf_t = data["sync_frames"][bi].unsqueeze(0).cuda()
                    c_out = feature_extractor.encode_video_with_clip(cf, batch_size=40).detach().cpu()[0]
                    s_out = feature_extractor.encode_video_with_sync(sf_t, batch_size=40).detach().cpu()[0]
                    clip_feats[bi, :min(clip_seq_len, c_out.shape[0])] = c_out[:clip_seq_len]
                    sync_feats[bi, :min(sync_seq_len, s_out.shape[0])] = s_out[:sync_seq_len]
        output["clip_features"] = clip_feats
        output["sync_features"] = sync_feats

        text_features = feature_extractor.encode_text(data["caption"])
        output["text_features"] = text_features.detach().cpu()
        output["collision_events"] = data["collision_events"]
        output["collision_global"] = data["collision_global"]

        torch.save(output, latent_dir / f"r{local_rank}_{curr_iter}.pth")

    distributed.barrier()

    if local_rank == 0:
        print("Extraction done. Combining shards into memmap...")
        used_id = set()
        list_of_ids_and_labels = []
        output_data = {
            "mean": [],
            "std": [],
            "clip_features": [],
            "sync_features": [],
            "text_features": [],
            "collision_events": [],
            "collision_global": [],
        }
        for shard_name in tqdm(sorted(os.listdir(latent_dir))):
            shard = torch.load(latent_dir / shard_name, weights_only=True)
            for bi in range(len(shard["id"])):
                this_id = shard["id"][bi]
                if this_id in used_id:
                    continue
                used_id.add(this_id)
                list_of_ids_and_labels.append({"id": this_id, "label": shard["caption"][bi]})
                for k in output_data:
                    output_data[k].append(shard[k][bi])

        memmap_dir.mkdir(parents=True, exist_ok=True)
        output_df = pd.DataFrame(list_of_ids_and_labels)
        output_df.to_csv(memmap_dir / "video-col.tsv", sep="\t", index=False)
        stacked = {k: torch.stack(v) for k, v in output_data.items()}
        td.TensorDict(stacked).memmap_(memmap_dir / "video")
        print(f"Saved {len(output_df)} samples to {memmap_dir / 'video'}")


if __name__ == "__main__":
    extract()
    distributed.destroy_process_group()
