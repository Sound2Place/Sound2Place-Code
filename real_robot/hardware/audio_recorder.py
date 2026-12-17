import os
import threading
import time
from typing import Optional

import numpy as np
import sounddevice as sd
import soundfile as sf


class AudioRecorder:

    def __init__(
        self,
        device: Optional[int] = None,
        samplerate: int = 44100,
        channels: int = 1,
        dtype: str = "float32",
    ):
        self.device = device
        self.samplerate = samplerate
        self.channels = channels
        self.dtype = dtype

        self._stream: Optional[sd.InputStream] = None
        self._lock = threading.Lock()

        self._rolling_buf: list[np.ndarray] = []
        self._rolling_max_sec = 5.0

        self._clip_buf: list[np.ndarray] = []
        self._recording_clip = False
        self._clip_start_time: float = 0.0

    def open(self):
        sd.query_devices(self.device, "input")
        self._stream = sd.InputStream(
            device=self.device,
            samplerate=self.samplerate,
            channels=self.channels,
            dtype=self.dtype,
            callback=self._audio_callback,
            blocksize=1024,
        )
        self._stream.start()

    def close(self):
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *_):
        self.close()

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info, status):
        chunk = indata.copy()
        with self._lock:
            self._rolling_buf.append(chunk)
            total_frames = sum(c.shape[0] for c in self._rolling_buf)
            max_frames = int(self._rolling_max_sec * self.samplerate)
            while total_frames > max_frames and self._rolling_buf:
                removed = self._rolling_buf.pop(0)
                total_frames -= removed.shape[0]

            if self._recording_clip:
                self._clip_buf.append(chunk)

    def start_clip(self, pre_roll_sec: float = 0.5):
        with self._lock:
            pre_frames = int(pre_roll_sec * self.samplerate)
            all_rolling = (
                np.concatenate(self._rolling_buf, axis=0)
                if self._rolling_buf
                else np.empty((0, self.channels), dtype=self.dtype)
            )
            if pre_frames > 0:
                pre_data = all_rolling[-pre_frames:] if len(all_rolling) >= pre_frames else all_rolling
            else:
                pre_data = np.empty((0, self.channels), dtype=self.dtype)

            self._clip_buf = [pre_data] if len(pre_data) > 0 else []
            self._recording_clip = True
            self._clip_start_time = time.time()

    def stop_clip(self) -> np.ndarray:
        with self._lock:
            self._recording_clip = False
            if self._clip_buf:
                audio = np.concatenate(self._clip_buf, axis=0)
            else:
                audio = np.empty((0, self.channels), dtype=self.dtype)
            self._clip_buf = []
        return audio

    def stop_and_save(self, path: str) -> np.ndarray:
        audio = self.stop_clip()
        self.save_audio(audio, path)
        return audio

    def save_audio(self, audio: np.ndarray, path: str):
        if audio.shape[0] == 0:
            return
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        sf.write(path, audio, self.samplerate, subtype="PCM_16")

    @staticmethod
    def list_devices():
        print(sd.query_devices())
