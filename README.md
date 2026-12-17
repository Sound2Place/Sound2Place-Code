# Sound2Place

Codebase for acoustic-guided gentle and stable robotic placement, covering:

- **ReCAudio**: contact-conditioned audio generation and event loudness calibration.
- **G2S-SAC**: two-stage gentle-to-stable policy learning in MuJoCo from contact audio rewards.
- **Real-Robot Adaptation**: microphone-feedback bounded residual adaptation and evaluation on physical hardware.

Pretrained weights, datasets, 3D simulation assets, and hardware calibration poses are not included; please prepare your own files before running training or evaluation.

## Installation

Recommended environment: Python 3.10–3.12, PyTorch >= 2.5.1 (CUDA), MuJoCo >= 3.2, and `ffmpeg`.

```bash
conda create -n sound2place python=3.10 -y
conda activate sound2place

# Install PyTorch matching your CUDA version first, then:
python -m pip install -r requirements_sac.txt
python -m pip install -e ReCAudio
```

For real-robot experiments, also install:

```powershell
python -m pip install -r real_robot/requirements-real.txt
```

## Prerequisites

- **Simulation Assets**: Prepare your manipulator, target object, and tabletop meshes/XMLs matching `scene_place.xml` (see [asset/README.md](asset/README.md)).
- **Base Weights**: Download the MMAudio 44.1-kHz v2 checkpoints (`mmaudio_large_44k_v2.pth`, `v1-44.pth`, and `synchformer_state_dict.pth`) from [MMAudio](https://github.com/hkchengrex/MMAudio). Inference also uses `apple/DFN5B-CLIP-ViT-H-14-384` and `nvidia/bigvgan_v2_44khz_128band_512x` from HuggingFace Hub (set `HF_HUB_OFFLINE=1` and optionally `MMAUDIO_BIGVGAN_V2_DIR` in offline environments).
- **Contact Audio Dataset**: Organize each recording into a sample folder containing `audio.wav` (resampled to 44.1 kHz automatically), `collision_info.json` (see [examples/collision_info.json](examples/collision_info.json)), and optionally `meta.json` and `video.mp4` (used when `--use_video_features` is enabled).

## 1. Contact Audio Generation (ReCAudio)

### Extract Latents

Extract contact-centered 3-second latents for your training and validation splits (multiple `--pre_contact_offsets` apply temporal-shift augmentation during training):

```bash
cd ReCAudio

torchrun --standalone --nproc_per_node=1 training/extract_collision_latents.py \
  --data_dirs <TRAIN_RECORDINGS_DIR> \
  --pre_contact_offsets 0.7 1.0 1.3 \
  --vae_ckpt <VAE_CKPT> \
  --synchformer_ckpt <SYNCHFORMER_CKPT> \
  --output_dir <TRAIN_LATENTS_DIR>

torchrun --standalone --nproc_per_node=1 training/extract_collision_latents.py \
  --data_dirs <VAL_RECORDINGS_DIR> \
  --pre_contact_offsets 1.0 \
  --vae_ckpt <VAE_CKPT> \
  --synchformer_ckpt <SYNCHFORMER_CKPT> \
  --output_dir <VAL_LATENTS_DIR>
```

Add `--use_video_features` if you want to include CLIP/SynchFormer visual features in addition to contact conditioning.

### Train ReCAudio

Fine-tune ReCAudio from the base MMAudio checkpoint (adjust `--nproc_per_node` for 1, 2, or 4 GPUs):

```bash
torchrun --standalone --nproc_per_node=1 train.py \
  --config-name recaudio \
  weights=<BASE_MMAUDIO_CKPT> \
  vae_44k_ckpt=<VAE_CKPT> \
  synchformer_ckpt=<SYNCHFORMER_CKPT> \
  data.train.tsv=<TRAIN_TSV> \
  data.train.memmap_dir=<TRAIN_MEMMAP_DIR> \
  data.val.tsv=<VAL_TSV> \
  data.val.memmap_dir=<VAL_MEMMAP_DIR>
```

### Train Event Loudness Calibration (ELC)

Generate uncalibrated waveforms on your calibration split with `demo_collision.py --no_post_loudness_calibration`, saving each output as `<name>.wav` together with its collision JSON as `<name>.json` (or pass `--sim_dir` containing `<name>/info.json`). Then fit the ELC gain module:

```bash
python train_gaussian_event_gain.py \
  --real_dir <REAL_RECORDINGS_DIR> \
  --gen_dir <UNCALIBRATED_OUTPUTS_DIR> \
  --sim_dir <SIM_COLLISION_INFOS_DIR> \
  --out_dir <ELC_OUT_DIR> \
  --out_ckpt <ELC_CKPT>
```

### Inference

```bash
python demo_collision.py \
  --video <INPUT_VIDEO> \
  --collision_json <COLLISION_JSON> \
  --checkpoint <RECAUDIO_CKPT> \
  --elc_checkpoint <ELC_CKPT> \
  --vae_ckpt <VAE_CKPT> \
  --synchformer_ckpt <SYNCHFORMER_CKPT> \
  --model collision_large_44k_v2_3s_h2 \
  --duration 3.0 --num_steps 25 --cfg_strength 4.5 --seed 42 \
  --output <OUTPUT_WAV> --skip_video_composite
```

## 2. Simulation Policy Training & Evaluation (G2S-SAC)

### Training

Train the two-stage gentle-to-stable policy in MuJoCo (GPU assignment adapts automatically via `--recaudio-devices auto --mujoco-devices auto`):

```bash
cd sac_train

bash run_train.sh \
  --episodes 1000 --warmup-episodes 0 \
  --parallel-mujoco --num-envs 4 --max-num-envs 4 \
  --recaudio-checkpoint <RECAUDIO_CKPT> \
  --recaudio-elc-checkpoint <ELC_CKPT> \
  --seed 42
```

### Evaluation

```bash
python evaluate_sac.py \
  --ckpt <SAC_CKPT> \
  --episodes 300 \
  --summary-json <SUMMARY_JSON>
```

## 3. Real-Robot Adaptation & Evaluation

See [real_robot/README.md](real_robot/README.md) for hardware setup and safety checks.

1. Copy [positions.example.json](real_robot/positions.example.json) to `positions.json` in the same folder and fill in your robot IP and calibrated TCP poses.
2. Calibrate the microphone loudness thresholds for your target object and tabletop:

```powershell
python real_robot/calibrate_gentle_audio.py
```

3. Verify safe height limits (`--min-place-z`) and keep an operator at the emergency stop during all hardware trials:

```powershell
python real_robot/real_train.py --episodes 120 --phase gentle --gentle-episodes 20 --min-place-z <SAFE_Z_MM>
python real_robot/real_eval.py --episodes 90 --ckpt <SAC_CKPT> --min-place-z <SAFE_Z_MM>
```

## Tests

Run the consistency test suite from the repository root:

```bash
python -m pytest -q
```

## License

This project is released under the [MIT License](LICENSE).

ReCAudio is derived from [MMAudio](https://github.com/hkchengrex/MMAudio) (MIT License; see [ReCAudio license](ReCAudio/LICENSE)). Third-party components retain their original licenses:

- BigVGAN v2 components: MIT / Apache-2.0 / BSD-3-Clause (see [included licenses](ReCAudio/mmaudio/ext/bigvgan_v2/incl_licenses)).
- EDM2 utilities: CC BY-NC-SA 4.0 (non-commercial).
- Pretrained MMAudio weights are distributed by their authors under CC BY-NC 4.0 (non-commercial).

## Acknowledgements

- ReCAudio is adapted from [MMAudio](https://github.com/hkchengrex/MMAudio).
- Simulation uses [MuJoCo](https://mujoco.org/).
