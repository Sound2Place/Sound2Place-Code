# ReCAudio

Physics-consistent contact audio generator (ReCAudio) and Event Loudness Calibrator (ELC) built on top of MMAudio Large 44.1-kHz v2.

## Installation

```bash
python -m pip install -e .
```

## Required Weights

Download the base MMAudio 44.1-kHz v2 checkpoints (`mmaudio_large_44k_v2.pth`, `v1-44.pth`, and `synchformer_state_dict.pth`) and pass their paths via CLI arguments (or place them in the default weight search paths).

44.1-kHz inference also uses HuggingFace Hub models `apple/DFN5B-CLIP-ViT-H-14-384` and `nvidia/bigvgan_v2_44khz_128band_512x` (downloaded automatically on first run unless `HF_HUB_OFFLINE=1` or `MMAUDIO_BIGVGAN_V2_DIR` is set).

## Quick Commands

- **Latent extraction**: `torchrun --standalone --nproc_per_node=1 training/extract_collision_latents.py --data_dirs <RECORDINGS_DIR> --pre_contact_offsets 0.7 1.0 1.3 --vae_ckpt <VAE_CKPT> --synchformer_ckpt <SYNCHFORMER_CKPT> --output_dir <LATENTS_DIR>`
- **ReCAudio training**: `torchrun --standalone --nproc_per_node=1 train.py --config-name recaudio weights=<BASE_MMAUDIO_CKPT> vae_44k_ckpt=<VAE_CKPT> synchformer_ckpt=<SYNCHFORMER_CKPT>`
- **ELC training**: `python train_gaussian_event_gain.py --real_dir <REAL_RECORDINGS_DIR> --sim_dir <SIM_COLLISION_INFOS_DIR> --gen_dir <UNCALIBRATED_OUTPUTS_DIR> --out_dir <ELC_OUT_DIR> --out_ckpt <ELC_CKPT>`
- **Inference**: see root `README.md` (`demo_collision.py`).
