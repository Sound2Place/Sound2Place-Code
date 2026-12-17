import os
import threading
import time
from typing import Optional

import cv2
import numpy as np


class CameraRecorder:

    def __init__(
        self,
        device: int = 0,
        fps: float = 60.0,
        resolution: tuple[int, int] | None = None,
    ):
        self.device = device
        self.fps = fps
        self.resolution = resolution

        self._cap: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None

        self._clip_frames: list[np.ndarray] = []
        self._clip_times: list[float] = []
        self._recording_clip = False

    def open(self):
        cap = cv2.VideoCapture(self.device, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.device)
        if not cap.isOpened():
            raise RuntimeError()
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if self.resolution is not None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[1])

        self._cap = cap
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def close(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=3.0)
        if self._cap:
            self._cap.release()
            self._cap = None

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *_):
        self.close()

    def _capture_loop(self):
        interval = 1.0 / self.fps
        next_time = time.perf_counter()
        while self._running:
            ret, frame = self._cap.read()
            now = time.perf_counter()
            if ret:
                with self._lock:
                    self._latest_frame = frame
                    if self._recording_clip:
                        self._clip_frames.append(frame.copy())
                        self._clip_times.append(now)
            next_time += interval
            now = time.perf_counter()
            if now > next_time + interval:
                next_time = now
            sleep_for = next_time - now
            if sleep_for > 0:
                time.sleep(sleep_for)

    def grab_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            if self._latest_frame is None:
                return None
            return self._latest_frame.copy()

    def save_frame(self, path: str) -> bool:
        frame = self.grab_frame()
        if frame is None:
            return False
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        return bool(cv2.imwrite(path, frame))

    def start_clip(self):
        with self._lock:
            self._clip_frames = []
            self._clip_times = []
            self._recording_clip = True

    def stop_clip(self) -> tuple[list[np.ndarray], list[float]]:
        with self._lock:
            self._recording_clip = False
            frames = list(self._clip_frames)
            times = list(self._clip_times)
        return frames, times

    def save_clip(
        self,
        frames: list[np.ndarray],
        path: str,
        fps: Optional[float] = None,
        times: Optional[list[float]] = None,
    ):
        if not frames:
            return

        if fps is not None:
            out_fps = fps
        elif times is not None and len(times) >= 2 and (times[-1] - times[0]) > 0:
            out_fps = (len(frames) - 1) / (times[-1] - times[0])
        else:
            out_fps = self.fps

        h, w = frames[0].shape[:2]
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(path, fourcc, out_fps, (w, h))
        for frame in frames:
            writer.write(frame)
        writer.release()
