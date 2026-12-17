"""torchaudio.load compatibility shim.

torchaudio >= 2.1x dropped its built-in audio backends and now delegates
torchaudio.load() to the separate `torchcodec` package (which additionally
needs FFmpeg shared libraries). On the robot host that chain is often absent,
while `soundfile` (already required for mic recording) reads the 16-bit PCM
WAV files we produce just fine.

Importing this module patches torchaudio.load to fall back to a soundfile
loader IFF the torchcodec path is unavailable. It is idempotent and a no-op
when torchaudio.load already works. sac_train/audio_reward.py is left untouched.
"""

from __future__ import annotations

_PATCHED = False


def ensure_torchaudio_load() -> str:
    """Guarantee torchaudio.load works. Returns which backend is in effect."""
    global _PATCHED
    import torchaudio

    # If torchcodec is importable, torchaudio.load works natively -> nothing to do.
    try:
        import torchcodec  # noqa: F401
        return "torchcodec"
    except Exception:
        pass

    if _PATCHED:
        return "soundfile (patched)"

    import numpy as np
    import soundfile as sf
    import torch

    _orig_load = torchaudio.load

    def _sf_load(filepath, *args, **kwargs):
        # Returns (waveform[channels, frames] float32, sample_rate), matching
        # torchaudio.load's contract for the no-arg call sites we use.
        data, sr = sf.read(str(filepath), dtype="float32", always_2d=True)  # (frames, ch)
        wav = torch.from_numpy(np.ascontiguousarray(data.T))                # (ch, frames)
        return wav, int(sr)

    torchaudio.load = _sf_load
    _PATCHED = True
    return "soundfile (patched)"


__all__ = ["ensure_torchaudio_load"]


