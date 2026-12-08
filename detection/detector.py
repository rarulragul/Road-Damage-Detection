"""Central YOLO model loader, inference runner, and OpenCV bounding-box renderer."""

from __future__ import annotations

from pathlib import Path
from threading import Lock
from typing import Any, Optional

import cv2
import numpy as np

import config
from detection.severity import assess_severity

# BGR colors for OpenCV drawing by severity
SEVERITY_COLORS: dict[str, tuple[int, int, int]] = {
    "LOW": (80, 200, 120),     # Green
    "MEDIUM": (0, 180, 255),   # Amber/Orange
    "HIGH": (60, 60, 240),     # Red
}


class RoadDamageDetector:
    """Thread-safe wrapper around Ultralytics YOLO model loaded from models/best.pt."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._model = None
        self._class_names: dict[int, str] = {}
        self._loaded = False
        self._error_message: Optional[str] = None
        self._model_path: Path = config.get_config().resolve_model_path()
        self.load_model()

    def load_model(self) -> bool:
        """Load YOLO weights from configured MODEL_PATH. Never falls back to fake/random models."""
        cfg = config.get_config()
        model_path = cfg.resolve_model_path()

        print(f"[MODEL] Checking: {cfg.model_path} ({model_path})", flush=True)

        with self._lock:
            self._model_path = model_path
            if not model_path.is_file():
                self._model = None
                self._class_names = {}
                self._loaded = False
                self._error_message = (
                    "AI MODEL NOT FOUND. Please place the trained YOLO model at: "
                    f"{cfg.model_path}"
                )
                print(f"[MODEL] ERROR: {cfg.model_path} not found", flush=True)
                return False

            try:
                print("[MODEL] Loading YOLO model...", flush=True)
                from ultralytics import YOLO

                loaded_model = YOLO(str(model_path))
                raw_names = getattr(loaded_model, "names", {}) or {}
                if isinstance(raw_names, list):
                    self._class_names = {idx: str(name) for idx, name in enumerate(raw_names)}
                else:
                    self._class_names = {int(k): str(v) for k, v in raw_names.items()}

                self._model = loaded_model
                self._loaded = True
                self._error_message = None
                print(
                    f"[MODEL] YOLO model loaded successfully (classes: {list(self._class_names.values())})",
                    flush=True,
                )
                return True
            except Exception as exc:
                self._model = None
                self._class_names = {}
                self._loaded = False
                self._error_message = f"Failed to load YOLO model from {cfg.model_path}: {exc}"
                print(f"[MODEL] ERROR: {self._error_message}", flush=True)
                return False

    @property
    def is_loaded(self) -> bool:
        return self._loaded and self._model is not None

    def get_status(self) -> dict[str, Any]:
        """Return actual model availability, path, classes, and error details."""
        cfg = config.get_config()
        model_exists = self._model_path.is_file()
        return {
            "loaded": self.is_loaded,
            "status_text": "MODEL LOADED" if self.is_loaded else "MODEL NOT LOADED",
            "model_path": cfg.model_path,
            "model_exists": model_exists,
            "classes": list(self._class_names.values()),
            "class_map": self._class_names,
            "error": self._error_message,
        }

    def detect_frame(
        self,
        frame: np.ndarray,
        conf: Optional[float] = None,
        iou: Optional[float] = None,
        imgsz: Optional[int] = None,
        max_det: Optional[int] = None,
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """
        Run real YOLO inference on a BGR OpenCV frame and draw bounding boxes.

        Raises RuntimeError if the model is not loaded.
        """
        if not self.is_loaded:
            raise RuntimeError(
                self._error_message
                or "AI MODEL NOT FOUND. Please place the trained YOLO model at: models/best.pt"
            )

        if frame is None or frame.size == 0:
            raise ValueError("Invalid or empty image frame.")

        cfg = config.get_config()
        conf_thr = cfg.confidence_threshold if conf is None else float(conf)
        iou_thr = cfg.iou_threshold if iou is None else float(iou)
        img_size = cfg.image_size if imgsz is None else int(imgsz)
        max_detections = cfg.max_detections if max_det is None else int(max_det)

        img_h, img_w = frame.shape[:2]

        with self._lock:
            results = self._model.predict(
                source=frame,
                conf=conf_thr,
                iou=iou_thr,
                imgsz=img_size,
                max_det=max_detections,
                verbose=False,
            )

        annotated = frame.copy()
        parsed: list[dict[str, Any]] = []

        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return annotated, parsed

        boxes = results[0].boxes
        num_regions = len(boxes)

        # Extract actual model detections first
        raw_items = []
        for box in boxes:
            xyxy = box.xyxy[0].cpu().numpy().tolist()
            x1 = max(0, min(img_w - 1, int(round(xyxy[0]))))
            y1 = max(0, min(img_h - 1, int(round(xyxy[1]))))
            x2 = max(0, min(img_w, int(round(xyxy[2]))))
            y2 = max(0, min(img_h, int(round(xyxy[3]))))
            conf_val = float(box.conf[0].cpu().item())
            cls_id = int(box.cls[0].cpu().item())
            class_name = self._class_names.get(cls_id, f"class_{cls_id}")
            raw_items.append((x1, y1, x2, y2, conf_val, cls_id, class_name))

        for x1, y1, x2, y2, conf_val, cls_id, class_name in raw_items:
            sev = assess_severity(
                image_width=img_w,
                image_height=img_h,
                bbox=[x1, y1, x2, y2],
                confidence=conf_val,
                damage_class=class_name,
                num_detections=num_regions,
            )

            det_dict = {
                "class_id": cls_id,
                "class_name": class_name,
                "confidence": round(conf_val, 4),
                "confidence_pct": round(conf_val * 100.0, 1),
                "bbox": [x1, y1, x2, y2],
                "severity": sev.level,
                "severity_score": sev.score,
                "relative_area": sev.relative_area,
                "relative_area_pct": round(sev.relative_area * 100.0, 2),
                "bbox_area": sev.bbox_area,
                "severity_reason": sev.reason,
                "region_count": num_regions,
            }
            parsed.append(det_dict)

            self._draw_detection(annotated, det_dict)

        return annotated, parsed

    @staticmethod
    def _draw_detection(frame: np.ndarray, det: dict[str, Any]) -> None:
        """Render bounding box, class name, confidence, and severity onto frame."""
        x1, y1, x2, y2 = det["bbox"]
        sev = det["severity"]
        color = SEVERITY_COLORS.get(sev, (255, 255, 255))

        thickness = max(2, int(round(min(frame.shape[:2]) / 300)))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        label = f"[{det['class_name'].upper()}] {det['confidence_pct']}% | {sev}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = max(0.5, min(0.8, frame.shape[1] / 1200.0))
        font_thickness = 2 if font_scale >= 0.65 else 1

        (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, font_thickness)
        pad_x, pad_y = 6, 5

        label_y_top = max(0, y1 - text_h - pad_y * 2 - 2)
        label_y_bot = label_y_top + text_h + pad_y * 2
        if y1 < text_h + pad_y * 2 + 4:
            label_y_top = y1
            label_y_bot = min(frame.shape[0], y1 + text_h + pad_y * 2)

        label_x_right = min(frame.shape[1], x1 + text_w + pad_x * 2)
        cv2.rectangle(frame, (x1, label_y_top), (label_x_right, label_y_bot), color, -1)
        cv2.putText(
            frame,
            label,
            (x1 + pad_x, label_y_bot - pad_y - baseline // 2),
            font,
            font_scale,
            (255, 255, 255),
            font_thickness,
            cv2.LINE_AA,
        )


_detector_instance: Optional[RoadDamageDetector] = None
_detector_lock = Lock()


def get_detector() -> RoadDamageDetector:
    """Return the singleton RoadDamageDetector instance."""
    global _detector_instance
    with _detector_lock:
        if _detector_instance is None:
            _detector_instance = RoadDamageDetector()
        return _detector_instance

