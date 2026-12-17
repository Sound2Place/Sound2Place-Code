# Sound2Place Real-Robot Adaptation

This directory contains the physical Dobot execution and microphone-feedback adaptation path. It reuses the simulation `sac_train` networks, replay buffer, shared CEM refiners (`sac_train/cem.py`), and fixed paper contact-audio reward without importing MuJoCo or ReCAudio.

## Components

- `real_train.py`: real rollout, WAV analysis, replay fill-back, and bounded-residual SAC updates.
- `real_eval.py`: deterministic real-robot evaluation.
- `real_env.py`: ServoP safety environment with grasp, placement, release, and recording.
- `real_agent.py`: MuJoCo-free SAC agent compatible with simulation checkpoints and stage-dependent residual bounds.
- `real_config.py` and `positions.example.json`: hardware limits and pose template.
- `hardware/`: Dobot, camera, and microphone drivers.
- `calibrate_gentle_audio.py`: microphone threshold calibration.

## Setup & Safety

1. Copy `positions.example.json` to `positions.json` and replace `YOUR_ROBOT_IP` and placeholder poses with your own calibrated Dobot workspace values.
2. Verify camera index (`--camera-device`), microphone index (`--audio-device`), tilt signs, and minimum safe placement height (`--min-place-z`) before enabling motion.
3. Start with a dry deterministic check (`--episodes 1 --deterministic --height-source scripted`) and keep an operator at the emergency stop at all times.

## Usage

```powershell
python -m pip install -r real_robot/requirements-real.txt
python real_robot/calibrate_gentle_audio.py
python real_robot/real_train.py --episodes 2 --deterministic --height-source scripted --min-place-z <SAFE_Z_MM>
python real_robot/real_train.py --episodes 120 --phase gentle --gentle-episodes 20 --min-place-z <SAFE_Z_MM>
python real_robot/real_eval.py --episodes 90 --ckpt <SAC_CKPT> --min-place-z <SAFE_Z_MM>
```

Collect at least five designated calibration contacts plus gentle, harsh, stable, and rocking examples, and copy the reported thresholds into `RealRobotConfig` for each object-surface condition. Real recordings and checkpoints are not bundled in this repository.
