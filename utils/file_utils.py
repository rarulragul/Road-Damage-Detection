"""File validation, directory setup, and safe upload helpers."""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Iterable

from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

import config


def ensure_directories() -> None:
    """Create all required runtime directories if they do not exist."""
    dirs = [
        config.MODELS_FOLDER,
        config.DATABASE_FOLDER,
        config.UPLOAD_FOLDER,
        config.RESULTS_FOLDER,
        config.REPORTS_FOLDER,
        config.RUNS_FOLDER,
    ]
    for directory in dirs:
        os.makedirs(directory, exist_ok=True)


def get_extension(filename: str) -> str:
    """Return lowercase extension without leading dot."""
    if "." not in filename:
        return ""
    return filename.rsplit(".", 1)[1].lower().strip()


def is_allowed_file(filename: str, allowed_extensions: Iterable[str]) -> bool:
    """Check whether filename has an allowed extension."""
    ext = get_extension(filename)
    return bool(ext and ext in set(allowed_extensions))


def generate_unique_filename(prefix: str, ext: str) -> str:
    """Generate a collision-free filename with safe characters."""
    clean_ext = ext.lstrip(".").lower()
    token = uuid.uuid4().hex[:12]
    return f"{prefix}_{token}.{clean_ext}"


def save_uploaded_file(
    file_storage: Optional[FileStorage],
    dest_dir: str,
    allowed_extensions: Iterable[str],
    max_bytes: int,
    prefix: str = "upload",
) -> tuple[bool, str, Optional[Path]]:
    """
    Validate and safely save an uploaded FileStorage object.

    Returns (success, error_or_message, saved_path).
    """
    if file_storage is None or not file_storage.filename:
        return False, "No file selected. Please choose a valid file to upload.", None

    safe_orig = secure_filename(file_storage.filename)
    if not safe_orig:
        return False, "Invalid filename.", None

    if not is_allowed_file(safe_orig, allowed_extensions):
        allowed_str = ", ".join(sorted(allowed_extensions)).upper()
        return False, f"Unsupported file extension. Allowed formats: {allowed_str}.", None

    # Determine actual size safely without loading huge files unnecessarily
    stream = file_storage.stream
    stream.seek(0, os.SEEK_END)
    size_bytes = stream.tell()
    stream.seek(0)

    if size_bytes == 0:
        return False, "Uploaded file is empty (0 bytes).", None

    if size_bytes > max_bytes:
        max_mb = round(max_bytes / (1024 * 1024), 1)
        return False, f"File exceeds the maximum allowed size of {max_mb} MB.", None

    os.makedirs(dest_dir, exist_ok=True)
    ext = get_extension(safe_orig)
    unique_name = generate_unique_filename(prefix, ext)
    dest_path = Path(dest_dir).resolve() / unique_name

    # Extra safety: confirm path remains inside dest_dir
    if dest_path.parent != Path(dest_dir).resolve():
        return False, "Invalid upload destination path.", None

    file_storage.save(str(dest_path))
    return True, "File uploaded successfully.", dest_path

