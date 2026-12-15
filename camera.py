import platform
import threading
import time
from typing import Optional, Tuple
import cv2
import numpy as np


class CameraStream:
    """Thread-safe camera wrapper supporting Windows webcams, Linux V4L2, and Pi 5 Picamera2."""

    def __init__(self, width: int, height: int, fps: int,
                 use_picamera2: bool, usb_index: int = 0, exposure_us: int = 4000):
        self.width = width
        self.height = height
        self.fps = fps
        self.use_picamera2 = use_picamera2
        self.usb_index = usb_index
        self.exposure_us = exposure_us

        self._frame: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._picam2 = None
        self._cap = None

    def start(self) -> None:
        if self.use_picamera2:
            from picamera2 import Picamera2
            self._picam2 = Picamera2()
            cfg = self._picam2.create_preview_configuration(
                main={"format": "RGB888", "size": (self.width, self.height)},
                controls={"FrameRate": self.fps, "ExposureTime": self.exposure_us},
            )
            self._picam2.configure(cfg)
            self._picam2.start()
            time.sleep(0.4)
        else:
            backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_V4L2
            self._cap = cv2.VideoCapture(self.usb_index, backend)
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self._cap.set(cv2.CAP_PROP_FPS, self.fps)
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not self._cap.isOpened():
                raise RuntimeError(f"Could not open camera at index {self.usb_index}")

        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while self._running:
            if self._picam2 is not None:
                bgr = cv2.cvtColor(self._picam2.capture_array(), cv2.COLOR_RGB2BGR)
            elif self._cap is not None:
                ok, bgr = self._cap.read()
                if not ok:
                    time.sleep(0.005)
                    continue
            else:
                break

            with self._lock:
                self._frame = bgr

    def read(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._picam2 is not None:
            self._picam2.stop()
        if self._cap is not None:
            self._cap.release()