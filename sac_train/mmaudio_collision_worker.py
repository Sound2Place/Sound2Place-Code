from __future__ import annotations

import json
import os
import sys
import traceback
from argparse import ArgumentParser
from pathlib import Path


def _write(payload: dict):
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def _infer_collision_dim(model_name: str) -> int:
    if model_name.endswith("_h2"):
        return 2
    return 6


@__import__("torch").inference_mode()
def main():
    parser = ArgumentParser()
    parser.add_argument("--mmaudio_dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model", type=str, default="collision_large_44k_v2_3s_h2")
    parser.add_argument("--collision_dim", type=int, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cfg_strength", type=float, default=4.5)
    parser.add_argument("--num_steps", type=int, default=25)
    parser.add_argument("--full_precision", action="store_true")
    parser.add_argument("--use_real_video_features", action="store_true")
    parser.add_argument("--no_loudness_condition", action="store_true")
    parser.add_argument("--elc_checkpoint", type=Path, default=None)
    parser.add_argument("--disable_post_loudness", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

    mmaudio_dir = args.mmaudio_dir.expanduser().resolve()
    sys.path.insert(0, str(mmaudio_dir))
    os.chdir(mmaudio_dir)

    import numpy as np
    import torch
    import torchaudio

    from demo_collision import (
        elc_calibrate,
        load_elc_checkpoint,
        resolve_weight_path,
    )
    from mmaudio.data.collision_control import build_collision_controls_from_info_json
    from mmaudio.eval_utils import load_video
    from mmaudio.model.flow_matching import FlowMatching
    from mmaudio.model.networks import get_my_mmaudio
    from mmaudio.model.sequence_config import CONFIG_44K, CONFIG_44K_3S
    from mmaudio.model.utils.features_utils import FeaturesUtils

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32 if args.full_precision else torch.bfloat16
    collision_dim = args.collision_dim or _infer_collision_dim(args.model)
    no_loudness_condition = bool(args.no_loudness_condition or args.model.endswith("_h2"))
    seq_cfg = CONFIG_44K_3S if "3s" in args.model else CONFIG_44K

    args.output.mkdir(parents=True, exist_ok=True)
    net = get_my_mmaudio(args.model).to(device, dtype).eval()
    ckpt = torch.load(args.checkpoint.expanduser(), map_location=device, weights_only=True)
    if isinstance(ckpt, dict) and "weights" in ckpt:
        ckpt = ckpt["weights"]
    net.load_weights(ckpt)

    rng = torch.Generator(device=device)
    rng.manual_seed(args.seed)
    fm = FlowMatching(min_sigma=0, inference_mode="euler", num_steps=args.num_steps)
    vae_ckpt = resolve_weight_path("v1-44.pth")
    synchformer_ckpt = resolve_weight_path("synchformer_state_dict.pth")
    feature_utils = FeaturesUtils(
        tod_vae_ckpt=vae_ckpt,
        synchformer_ckpt=synchformer_ckpt,
        enable_conditions=True,
        mode="44k",
        bigvgan_vocoder_ckpt=None,
        need_vae_encoder=False,
    ).to(device, dtype).eval()

    elc_model = None
    elc_payload = None
    if args.elc_checkpoint is not None and args.elc_checkpoint.expanduser().exists():
        elc_model, elc_payload = load_elc_checkpoint(args.elc_checkpoint.expanduser(), device="cpu")
    if not args.disable_post_loudness and (elc_model is None or elc_payload is None):
        raise FileNotFoundError(
            f"Learned ELC checkpoint not found: {args.elc_checkpoint}. "
            "The paper reward path requires the learned ELC checkpoint."
        )

    _write(
        {
            "ready": True,
            "device": device,
            "model": args.model,
            "collision_dim": collision_dim,
            "checkpoint": str(args.checkpoint),
            "elc_checkpoint": str(args.elc_checkpoint) if elc_model is not None else None,
        }
    )

    for line in sys.stdin:
        try:
            request = json.loads(line)
            if request.get("cmd") == "quit":
                _write({"ok": True, "quit": True})
                break

            video_path = Path(request["video_path"]).expanduser()
            collision_json = Path(request["collision_json"]).expanduser()
            duration = float(request.get("duration", seq_cfg.duration))
            prompt = request.get("prompt", "")
            negative_prompt = request.get("negative_prompt", "")
            output_stem = request.get("output_stem") or video_path.stem

            video_info = load_video(video_path, duration)
            duration = video_info.duration_sec
            seq_cfg.duration = duration
            net.update_seq_lengths(seq_cfg.latent_seq_len, seq_cfg.clip_seq_len, seq_cfg.sync_seq_len)

            clip_frames = video_info.clip_frames.unsqueeze(0)
            sync_frames = video_info.sync_frames.unsqueeze(0)
            if args.use_real_video_features or bool(request.get("use_real_video_features", False)):
                clip_frames = clip_frames.to(device, dtype, non_blocking=True)
                sync_frames = sync_frames.to(device, dtype, non_blocking=True)
                clip_features = feature_utils.encode_video_with_clip(clip_frames, batch_size=40)
                sync_features = feature_utils.encode_video_with_sync(sync_frames, batch_size=40)
            else:
                clip_features = net.empty_clip_feat.expand(net.clip_seq_len, -1).unsqueeze(0).expand(1, -1, -1)
                sync_features = net.empty_sync_feat.expand(net.sync_seq_len, -1).unsqueeze(0).expand(1, -1, -1)

            text_features = feature_utils.encode_text([prompt]) if prompt else net.get_empty_string_sequence(1)
            negative_text_features = (
                feature_utils.encode_text([negative_prompt]) if negative_prompt else None
            )

            with collision_json.open("r", encoding="utf-8") as f:
                collision_info = json.load(f)

            collision_controls = build_collision_controls_from_info_json(
                collision_info,
                latent_seq_len=seq_cfg.latent_seq_len,
                duration_sec=duration,
                collision_dim=collision_dim,
            )
            collision_f = collision_controls["collision_f"].unsqueeze(0).to(device, dtype)
            loudness_target = None
            empty_loudness = None
            if not no_loudness_condition and "loudness_target_scalar" in collision_controls:
                loudness_target = collision_controls["loudness_target_scalar"].view(1).to(device, torch.float32)
                empty_loudness = net.empty_loudness_feat.expand(1).to(device, torch.float32)

            preprocessed = net.preprocess_conditions(
                clip_features,
                sync_features,
                text_features,
                collision_f=collision_f,
            )
            empty = net.get_empty_conditions(
                1,
                negative_text_features=negative_text_features,
                collision_f=collision_f,
            )
            rng.manual_seed(int(request.get("seed", args.seed)))
            x0 = torch.randn(
                1,
                net.latent_seq_len,
                net.latent_dim,
                device=device,
                dtype=dtype,
                generator=rng,
            )

            def ode(t, x):
                return net.ode_wrapper(
                    t,
                    x,
                    preprocessed,
                    empty,
                    float(request.get("cfg_strength", args.cfg_strength)),
                    loudness_target=loudness_target,
                    empty_loudness=empty_loudness,
                )

            x1 = fm.to_data(ode, x0)
            x1 = net.unnormalize(x1)
            spec = feature_utils.decode(x1)
            audio = feature_utils.vocode(spec).float().cpu()[0]

            post_stats = []
            if not args.disable_post_loudness:
                if elc_model is not None and elc_payload is not None:
                    calibrated_np, post_stats = elc_calibrate(
                        audio.numpy(), collision_info, seq_cfg.sampling_rate,
                        elc_model, elc_payload, device="cpu",
                    )
                    audio = torch.from_numpy(np.asarray(calibrated_np, dtype=np.float32)).float()
                else:
                    raise RuntimeError("Paper inference requires the learned ELC checkpoint")

            save_path = args.output / f"{output_stem}.flac"
            torchaudio.save(save_path, audio, seq_cfg.sampling_rate)
            _write(
                {
                    "ok": True,
                    "path": str(save_path),
                    "sampling_rate": int(seq_cfg.sampling_rate),
                    "duration": float(duration),
                    "post_stats": post_stats,
                }
            )
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            _write({"ok": False, "error": str(exc)})


if __name__ == "__main__":
    main()
