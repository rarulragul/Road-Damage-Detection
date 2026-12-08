"""Central configuration management for Road Damage Detection System."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Lock

BASE_DIR = Path(__file__).resolve().parent

# Default configuration constants
MODEL_PATH = str(BASE_DIR / "models" / "best.pt")
CONFIDENCE_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45
IMAGE_SIZE = 640
MAX_DETECTIONS = 100
CAMERA_INDEX = 0
DATABASE_PATH = str(BASE_DIR / "database" / "road_damage.db")

# Severity thresholds (relative bounding-box area = bbox_area / frame_area)
LOW_SEVERITY_THRESHOLD = 0.05
MEDIUM_SEVERITY_THRESHOLD = 0.15

# Upload and storage directories
UPLOAD_FOLDER = str(BASE_DIR / "uploads")
RESULTS_FOLDER = str(BASE_DIR / "results")
REPORTS_FOLDER = str(BASE_DIR / "reports")
RUNS_FOLDER = str(BASE_DIR / "runs")
MODELS_FOLDER = str(BASE_DIR / "models")
DATABASE_FOLDER = str(BASE_DIR / "database")
SETTINGS_FILE = str(BASE_DIR / "database" / "settings.json")

# File validation limits
ALLOWED_IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
ALLOWED_VIDEO_EXTENSIONS = {"mp4", "avi", "mov", "mkv", "webm"}
MAX_IMAGE_SIZE_BYTES = 20 * 1024 * 1024      # 20 MB
MAX_VIDEO_SIZE_BYTES = 200 * 1024 * 1024     # 200 MB
MAX_CONTENT_LENGTH = MAX_VIDEO_SIZE_BYTES

# Real-time camera performance & DB logging
CAMERA_LOG_INTERVAL_SECONDS = 3.0
CAMERA_JPEG_QUALITY = 82
VIDEO_PROCESS_MAX_WIDTH = 1280


@dataclass
class AppConfig:
    """Runtime-editable configuration values."""

    model_path: str = "models/best.pt"
    confidence_threshold: float = CONFIDENCE_THRESHOLD
    iou_threshold: float = IOU_THRESHOLD
    image_size: int = IMAGE_SIZE
    max_detections: int = MAX_DETECTIONS
    camera_index: int = CAMERA_INDEX
    database_path: str = "database/road_damage.db"
    low_severity_threshold: float = LOW_SEVERITY_THRESHOLD
    medium_severity_threshold: float = MEDIUM_SEVERITY_THRESHOLD

    def resolve_model_path(self) -> Path:
        p = Path(self.model_path)
        return p if p.is_absolute() else (BASE_DIR / p)

    def resolve_database_path(self) -> Path:
        p = Path(self.database_path)
        return p if p.is_absolute() else (BASE_DIR / p)


_config_lock = Lock()
_current_config = AppConfig()


def validate_config_values(data: dict) -> tuple[bool, str, dict]:
    """Validate incoming settings values and return sanitized dict."""
    try:
        conf = float(data.get("confidence_threshold", _current_config.confidence_threshold))
        iou = float(data.get("iou_threshold", _current_config.iou_threshold))
        imgsz = int(data.get("image_size", _current_config.image_size))
        max_det = int(data.get("max_detections", _current_config.max_detections))
        cam_idx = int(data.get("camera_index", _current_config.camera_index))
        low_thr = float(data.get("low_severity_threshold", _current_config.low_severity_threshold))
        med_thr = float(data.get("medium_severity_threshold", _current_config.medium_severity_threshold))
    except (TypeError, ValueError):
        return False, "All numeric settings must be valid numbers.", {}

    if not (0.05 <= conf <= 0.95):
        return False, "Confidence threshold must be between 0.05 and 0.95.", {}
    if not (0.10 <= iou <= 0.95):
        return False, "IoU threshold must be between 0.10 and 0.95.", {}
    if imgsz not in (320, 416, 480, 512, 640, 800, 960, 1280):
        return False, "Image size must be one of: 320, 416, 480, 512, 640, 800, 960, 1280.", {}
    if not (1 <= max_det <= 300):
        return False, "Max detections must be between 1 and 300.", {}
    if not (0 <= cam_idx <= 10):
        return False, "Camera index must be between 0 and 10.", {}
    if not (0.005 <= low_thr < med_thr <= 0.80):
        return False, "Severity thresholds must satisfy 0.005 <= Low < Medium <= 0.80.", {}

    sanitized = {
        "confidence_threshold": round(conf, 3),
        "iou_threshold": round(iou, 3),
        "image_size": imgsz,
        "max_detections": max_det,
        "camera_index": cam_idx,
        "low_severity_threshold": round(low_thr, 4),
        "medium_severity_threshold": round(med_thr, 4),
    }
    return True, "Valid", sanitized


def load_config() -> AppConfig:
    """Load persisted settings overrides from disk if available."""
    global _current_config
    with _config_lock:
        cfg = AppConfig()
        settings_path = Path(SETTINGS_FILE)
        if settings_path.is_file():
            try:
                raw = json.loads(settings_path.read_text(encoding="utf-8"))
                ok, _, sanitized = validate_config_values(raw)
                if ok:
                    for key, val in sanitized.items():
                        setattr(cfg, key, val)
            except (OSError, json.JSONDecodeError):
                pass
        _current_config = cfg
        return AppConfig(**asdict(_current_config))


def get_config() -> AppConfig:
    """Return a copy of the active runtime configuration."""
    with _config_lock:
        return AppConfig(**asdict(_current_config))


def save_config(updates: dict) -> tuple[bool, str, AppConfig]:
    """Validate, apply, and persist configuration updates."""
    global _current_config
    ok, msg, sanitized = validate_config_values(updates)
    if not ok:
        return False, msg, get_config()

    with _config_lock:
        for key, val in sanitized.items():
            setattr(_current_config, key, val)

        os.makedirs(DATABASE_FOLDER, exist_ok=True)
        Path(SETTINGS_FILE).write_text(
            json.dumps(asdict(_current_config), indent=2),
            encoding="utf-8",
        )
        return True, "Settings saved successfully.", AppConfig(**asdict(_current_config))


def reset_config() -> AppConfig:
    """Reset runtime settings back to defaults and persist."""
    global _current_config
    with _config_lock:
        _current_config = AppConfig()
        os.makedirs(DATABASE_FOLDER, exist_ok=True)
        Path(SETTINGS_FILE).write_text(
            json.dumps(asdict(_current_config), indent=2),
            encoding="utf-8",
        )
        return AppConfig(**asdict(_current_config))

