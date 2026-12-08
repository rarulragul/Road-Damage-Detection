"""Thread-safe OpenCV webcam capture, real-time YOLO inference, FPS calculation, and MJPEG stream."""

from __future__ import annotations

import os
import platform
import time
from datetime import datetime
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Any, Generator, Optional

import cv2
import numpy as np

import config
from database import db
from detection.detector import get_detector
from utils.file_utils import generate_unique_filename

CAMERA_ERROR_MESSAGE = (
    "Unable to access camera.\n\n"
    "Please check:\n"
    "1. Camera permission\n"
    "2. Camera connection\n"
    "3. Another application using the camera\n"
    "4. CAMERA_INDEX setting"
)


class CameraManager:
    """Manages live OpenCV VideoCapture, real-time detection thread, FPS, and MJPEG streaming."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[Thread] = None
        self._stop_event = Event()

        self._camera_active = False
        self._detection_active = False
        self._camera_index = config.get_config().camera_index
        self._last_error: Optional[str] = None

        self._latest_jpeg: Optional[bytes] = None
        self._fps: float = 0.0
        self._latest_detections: list[dict[str, Any]] = []
        self._latest_timestamp: str = ""
        self._last_db_log_time: float = 0.0

    def _open_capture(self, index: int) -> Optional[cv2.VideoCapture]:
        """Try opening camera reliably on Windows (DSHOW first, then default backend)."""
        backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if platform.system() == "Windows" else [cv2.CAP_ANY]
        for backend in backends:
            cap = cv2.VideoCapture(index, backend)
            if cap is not None and cap.isOpened():
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    return cap
                cap.release()
            elif cap is not None:
                cap.release()
        return None

    def start_camera(self, camera_index: Optional[int] = None) -> tuple[bool, str]:
        """Start live webcam capture thread."""
        cfg = config.get_config()
        idx = cfg.camera_index if camera_index is None else int(camera_index)

        with self._lock:
            if self._camera_active and self._cap is not None and self._camera_index == idx:
                return True, f"Camera {idx} is already active."

        # Clean up existing stream if switching index
        self.stop_camera()

        cap = self._open_capture(idx)
        if cap is None:
            with self._lock:
                self._camera_active = False
                self._detection_active = False
                self._last_error = CAMERA_ERROR_MESSAGE
            return False, CAMERA_ERROR_MESSAGE

        with self._lock:
            self._cap = cap
            self._camera_index = idx
            self._camera_active = True
            self._last_error = None
            self._fps = 0.0
            self._latest_detections = []
            self._latest_timestamp = ""
            self._stop_event.clear()
            self._thread = Thread(target=self._capture_loop, daemon=True)
            self._thread.start()

        return True, f"Camera {idx} started."

    def stop_camera(self) -> tuple[bool, str]:
        """Stop detection and release OpenCV VideoCapture cleanly."""
        with self._lock:
            self._detection_active = False
            self._camera_active = False
            self._stop_event.set()
            thread = self._thread
            self._thread = None

        if thread is not None and thread.is_alive():
            thread.join(timeout=2.5)

        with self._lock:
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None
            self._latest_jpeg = None
            self._fps = 0.0
            self._latest_detections = []

        return True, "Camera stopped."

    def start_detection(self) -> tuple[bool, str]:
        """Enable real-time YOLO detection on live camera frames (requires loaded model)."""
        detector = get_detector()
        if not detector.is_loaded:
            status = detector.get_status()
            err = status.get("error") or "AI MODEL NOT FOUND. Please place the trained YOLO model at: models/best.pt"
            with self._lock:
                self._detection_active = False
                self._last_error = err
            return False, err

        with self._lock:
            if not self._camera_active:
                return False, "Please start the camera before starting detection."
            self._detection_active = True
            self._last_error = None
        return True, "Real-time AI detection started."

    def stop_detection(self) -> tuple[bool, str]:
        """Pause real-time YOLO inference while keeping raw camera feed alive."""
        with self._lock:
            self._detection_active = False
            self._latest_detections = []
        return True, "Real-time AI detection stopped."

    def _capture_loop(self) -> None:
        """Continuously grab frames, run optional YOLO inference, measure real FPS, and encode JPEG."""
        detector = get_detector()
        consecutive_failures = 0

        while not self._stop_event.is_set():
            loop_start = time.perf_counter()

            with self._lock:
                cap = self._cap
                cam_active = self._camera_active
                det_active = self._detection_active

            if not cam_active or cap is None:
                break

            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                consecutive_failures += 1
                if consecutive_failures >= 15:
                    with self._lock:
                        self._last_error = CAMERA_ERROR_MESSAGE
                        self._camera_active = False
                        self._detection_active = False
                    break
                time.sleep(0.03)
                continue

            consecutive_failures = 0
            display_frame = frame
            detections: list[dict[str, Any]] = []
            ts_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            if det_active:
                if not detector.is_loaded:
                    with self._lock:
                        self._detection_active = False
                        self._last_error = detector.get_status().get("error")
                else:
                    try:
                        display_frame, detections = detector.detect_frame(frame)
                        self._maybe_log_detections(display_frame, detections)
                    except Exception as exc:
                        with self._lock:
                            self._detection_active = False
                            self._last_error = f"Inference error: {exc}"

            # Compute actual smoothed FPS from real processing time
            elapsed = max(1e-4, time.perf_counter() - loop_start)
            inst_fps = 1.0 / elapsed

            ok_enc, buf = cv2.imencode(
                ".jpg",
                display_frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), config.CAMERA_JPEG_QUALITY],
            )

            with self._lock:
                self._fps = inst_fps if self._fps == 0.0 else (0.75 * self._fps + 0.25 * inst_fps)
                self._latest_detections = detections
                self._latest_timestamp = ts_str
                if ok_enc:
                    self._latest_jpeg = buf.tobytes()

        # Release capture if loop exited due to camera disconnect
        with self._lock:
            if self._cap is not None and not self._camera_active:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None

    def _maybe_log_detections(self, annotated_frame: np.ndarray, detections: list[dict[str, Any]]) -> None:
        """Throttle SQLite logging so live webcam streams do not flood the database."""
        if not detections:
            return
        now = time.monotonic()
        if now - self._last_db_log_time < config.CAMERA_LOG_INTERVAL_SECONDS:
            return
        self._last_db_log_time = now

        try:
            os.makedirs(config.RESULTS_FOLDER, exist_ok=True)
            filename = generate_unique_filename("cam", "jpg")
            save_path = Path(config.RESULTS_FOLDER) / filename
            cv2.imwrite(str(save_path), annotated_frame)
            img_h, img_w = annotated_frame.shape[:2]
            db.insert_detections(
                detections=detections,
                image_path=f"results/{filename}",
                source="camera",
                image_width=img_w,
                image_height=img_h,
            )
        except Exception:
            # Never crash the real-time camera loop because of a transient DB write issue
            pass

    @staticmethod
    def _render_idle_frame(message: str = "Camera Inactive") -> bytes:
        """Generate a clean dark status frame when camera is stopped."""
        canvas = np.zeros((480, 854, 3), dtype=np.uint8)
        canvas[:] = (22, 27, 38)
        cv2.putText(
            canvas,
            message,
            (280, 235),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.95,
            (180, 195, 215),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "Click 'Start Camera' to begin live stream",
            (215, 275),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (110, 130, 160),
            1,
            cv2.LINE_AA,
        )
        _, buf = cv2.imencode(".jpg", canvas)
        return buf.tobytes()

    def generate_mjpeg(self) -> Generator[bytes, None, None]:
        """Yield multipart MJPEG frames for Flask /video_feed."""
        idle_bytes = self._render_idle_frame()
        while True:
            with self._lock:
                cam_active = self._camera_active
                frame_bytes = self._latest_jpeg

            if not cam_active:
                payload = idle_bytes
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + payload + b"\r\n"
                )
                time.sleep(0.35)
                continue

            if frame_bytes is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                )
            time.sleep(0.03)

    def get_status(self) -> dict[str, Any]:
        """Return live telemetry from actual camera and YOLO inference state."""
        detector_status = get_detector().get_status()
        with self._lock:
            if detector_status["loaded"] and self._last_error and "AI MODEL NOT FOUND" in self._last_error:
                self._last_error = None
            dets = list(self._latest_detections)
            primary = max(dets, key=lambda d: d["confidence"]) if dets else None
            return {
                "model_loaded": detector_status["loaded"],
                "model_status": detector_status["status_text"],
                "model_error": detector_status.get("error"),
                "camera_active": self._camera_active,
                "camera_status": "CAMERA ACTIVE" if self._camera_active else "CAMERA INACTIVE",
                "camera_index": self._camera_index,
                "detection_active": self._detection_active,
                "detection_status": "DETECTION RUNNING" if self._detection_active else "DETECTION STOPPED",
                "fps": round(self._fps, 1),
                "detected_count": len(dets),
                "primary_detection": primary,
                "detections": dets,
                "timestamp": self._latest_timestamp,
                "camera_error": self._last_error,
                "error": self._last_error,
            }


_camera_manager: Optional[CameraManager] = None
_camera_lock = Lock()


def get_camera_manager() -> CameraManager:
    """Return singleton CameraManager instance."""
    global _camera_manager
    with _camera_lock:
        if _camera_manager is None:
            _camera_manager = CameraManager()
        return _camera_manager

