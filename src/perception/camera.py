"""Webcam reader that keeps only the most recent frame.

A background thread reads frames continuously with cv2.VideoCapture and stores
only the latest one in memory. Older frames are overwritten; nothing is written
to disk (proposal Sec. 6: no video or images are stored).
"""

from __future__ import annotations

import os
import sys
import threading
import time

# Must be set before cv2 is imported: with MSMF hardware transforms on, opening
# the camera takes ~9 s; with them off it takes ~1 s. Frame rate is unchanged.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2  # noqa: E402
import numpy as np


class Camera:
    def __init__(self, index: int = 0, width: int = 1280, height: int = 720, fps: int = 30):
        self.index = index
        self.width = width
        self.height = height
        self.fps = fps

        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._running = False

        self._frame: np.ndarray | None = None
        self._frame_id = 0          # increments on every new frame
        self._frame_time = 0.0      # time.monotonic() when the frame was read

    @classmethod
    def from_config(cls, cfg: dict) -> "Camera":
        """Build from the `camera:` section of config/default.yaml."""
        c = cfg["camera"]
        return cls(index=c["index"], width=c["width"], height=c["height"], fps=c["fps"])

    def start(self) -> "Camera":
        if self._running:
            return self

        # On Windows use Media Foundation (MSMF): with DirectShow the test webcam
        # stays in uncompressed YUY2 at 720p and delivers only ~10 fps; MSMF gives 30 fps.
        backend = cv2.CAP_MSMF if sys.platform == "win32" else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.index, backend)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open camera index {self.index}")

        # Request MJPG before the resolution: uncompressed formats at 720p are
        # limited to ~10 fps on many webcams. Some backends ignore this.
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep the driver buffer small (ignored by some backends)

        self._cap = cap
        self._running = True
        self._thread = threading.Thread(target=self._reader, name="camera-reader", daemon=True)
        self._thread.start()
        return self

    def _reader(self) -> None:
        while self._running:
            ok, frame = self._cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self._lock:
                self._frame = frame
                self._frame_id += 1
                self._frame_time = time.monotonic()

    def get_latest_frame(self) -> tuple[np.ndarray | None, int, float]:
        """Return (frame, frame_id, timestamp). frame is None until the first read.

        The returned frame is a reference to the latest frame; the reader thread
        replaces it with a new array rather than modifying it, so it is safe to read.
        """
        with self._lock:
            return self._frame, self._frame_id, self._frame_time

    def actual_settings(self) -> dict:
        """What the driver actually applied (it may ignore the requested values)."""
        if self._cap is None:
            return {}
        return {
            "width": int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": self._cap.get(cv2.CAP_PROP_FPS),
        }

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        with self._lock:
            self._frame = None

    def __enter__(self) -> "Camera":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()
