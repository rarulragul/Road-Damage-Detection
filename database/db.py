"""SQLite database layer (standard-library sqlite3) for Road Damage Detection System."""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from threading import Lock
from typing import Any, Iterator, Optional

import config

_db_lock = Lock()
_active_db_path: Optional[Path] = None

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_path TEXT NOT NULL,
    original_path TEXT,
    detection_type TEXT NOT NULL,
    confidence REAL NOT NULL,
    severity TEXT NOT NULL,
    severity_score REAL NOT NULL DEFAULT 0.0,
    severity_reason TEXT NOT NULL DEFAULT '',
    relative_area REAL NOT NULL DEFAULT 0.0,
    bbox_x1 INTEGER NOT NULL,
    bbox_y1 INTEGER NOT NULL,
    bbox_x2 INTEGER NOT NULL,
    bbox_y2 INTEGER NOT NULL,
    image_width INTEGER NOT NULL DEFAULT 0,
    image_height INTEGER NOT NULL DEFAULT 0,
    region_count INTEGER NOT NULL DEFAULT 1,
    source TEXT NOT NULL,
    timestamp TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_detections_type ON detections (detection_type);
CREATE INDEX IF NOT EXISTS idx_detections_severity ON detections (severity);
CREATE INDEX IF NOT EXISTS idx_detections_source ON detections (source);
CREATE INDEX IF NOT EXISTS idx_detections_timestamp ON detections (timestamp);
"""


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Convert an sqlite3.Row into the API/template detection dictionary."""
    raw_ts = str(row["timestamp"] or "")
    display_ts = raw_ts
    iso_ts = raw_ts
    if raw_ts:
        try:
            dt = datetime.fromisoformat(raw_ts.replace(" ", "T"))
            display_ts = dt.strftime("%Y-%m-%d %H:%M:%S")
            iso_ts = dt.isoformat()
        except ValueError:
            pass

    conf = float(row["confidence"])
    rel_area = float(row["relative_area"])
    x1, y1, x2, y2 = (
        int(row["bbox_x1"]),
        int(row["bbox_y1"]),
        int(row["bbox_x2"]),
        int(row["bbox_y2"]),
    )
    return {
        "id": int(row["id"]),
        "image_path": row["image_path"],
        "original_path": row["original_path"],
        "detection_type": row["detection_type"],
        "confidence": round(conf, 4),
        "confidence_pct": round(conf * 100.0, 1),
        "severity": row["severity"],
        "severity_score": round(float(row["severity_score"]), 4),
        "severity_reason": row["severity_reason"],
        "relative_area": round(rel_area, 4),
        "relative_area_pct": round(rel_area * 100.0, 2),
        "bbox": [x1, y1, x2, y2],
        "bbox_x1": x1,
        "bbox_y1": y1,
        "bbox_x2": x2,
        "bbox_y2": y2,
        "image_width": int(row["image_width"]),
        "image_height": int(row["image_height"]),
        "region_count": int(row["region_count"]),
        "source": row["source"],
        "timestamp": display_ts,
        "iso_timestamp": iso_ts,
    }


def init_db(db_path: Optional[str] = None) -> None:
    """Initialize SQLite database file, WAL mode, and schema."""
    global _active_db_path
    cfg = config.get_config()
    resolved = Path(db_path) if db_path else cfg.resolve_database_path()
    os.makedirs(resolved.parent, exist_ok=True)

    with _db_lock:
        _active_db_path = resolved
        conn = sqlite3.connect(str(resolved), timeout=15.0)
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.executescript(SCHEMA_SQL)
            conn.commit()
        finally:
            conn.close()


@contextmanager
def _get_conn() -> Iterator[sqlite3.Connection]:
    """Open a short-lived, thread-safe SQLite connection."""
    if _active_db_path is None:
        init_db()
    conn = sqlite3.connect(str(_active_db_path), timeout=15.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def insert_detections(
    detections: list[dict[str, Any]],
    image_path: str,
    source: str,
    image_width: int,
    image_height: int,
    original_path: Optional[str] = None,
    timestamp: Optional[datetime] = None,
) -> list[int]:
    """Insert one or more detection boxes into SQLite and return inserted IDs."""
    if not detections:
        return []

    ts_str = (timestamp or datetime.now()).strftime("%Y-%m-%d %H:%M:%S")
    region_count = len(detections)
    clean_img = image_path.replace("\\", "/")
    clean_orig = original_path.replace("\\", "/") if original_path else None
    inserted_ids: list[int] = []

    with _db_lock, _get_conn() as conn:
        try:
            cur = conn.cursor()
            for det in detections:
                bbox = det.get("bbox", [0, 0, 0, 0])
                cur.execute(
                    """
                    INSERT INTO detections (
                        image_path, original_path, detection_type, confidence, severity,
                        severity_score, severity_reason, relative_area,
                        bbox_x1, bbox_y1, bbox_x2, bbox_y2,
                        image_width, image_height, region_count, source, timestamp
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        clean_img,
                        clean_orig,
                        str(det.get("class_name", "unknown")),
                        float(det.get("confidence", 0.0)),
                        str(det.get("severity", "LOW")).upper(),
                        float(det.get("severity_score", 0.0)),
                        str(det.get("severity_reason", "")),
                        float(det.get("relative_area", 0.0)),
                        int(bbox[0]),
                        int(bbox[1]),
                        int(bbox[2]),
                        int(bbox[3]),
                        int(image_width),
                        int(image_height),
                        int(det.get("region_count", region_count)),
                        source,
                        ts_str,
                    ),
                )
                inserted_ids.append(int(cur.lastrowid))
            conn.commit()
            return inserted_ids
        except Exception:
            conn.rollback()
            raise


def get_detections(
    search: str = "",
    severity: str = "",
    source: str = "",
    damage_type: str = "",
    limit: int = 200,
    offset: int = 0,
) -> dict[str, Any]:
    """Query filtered detection records from SQLite."""
    clauses: list[str] = []
    params: list[Any] = []

    if search:
        like = f"%{search.strip()}%"
        clauses.append(
            "(detection_type LIKE ? OR severity LIKE ? OR source LIKE ? OR severity_reason LIKE ?)"
        )
        params.extend([like, like, like, like])
    if severity:
        clauses.append("UPPER(severity) = ?")
        params.append(severity.upper())
    if source:
        clauses.append("LOWER(source) = ?")
        params.append(source.lower())
    if damage_type:
        clauses.append("detection_type = ?")
        params.append(damage_type)

    where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""

    with _get_conn() as conn:
        total = conn.execute(
            f"SELECT COUNT(*) FROM detections {where_sql}",
            params,
        ).fetchone()[0]

        rows = conn.execute(
            f"""
            SELECT * FROM detections
            {where_sql}
            ORDER BY timestamp DESC, id DESC
            LIMIT ? OFFSET ?
            """,
            [*params, max(1, int(limit)), max(0, int(offset))],
        ).fetchall()

        return {
            "total": int(total),
            "items": [_row_to_dict(r) for r in rows],
        }


def get_detection_by_id(det_id: int) -> Optional[dict[str, Any]]:
    """Fetch a single detection record by primary key."""
    with _get_conn() as conn:
        row = conn.execute("SELECT * FROM detections WHERE id = ?", (int(det_id),)).fetchone()
        return _row_to_dict(row) if row else None


def delete_detection(det_id: int) -> bool:
    """Delete a single detection record by ID."""
    with _db_lock, _get_conn() as conn:
        cur = conn.execute("DELETE FROM detections WHERE id = ?", (int(det_id),))
        conn.commit()
        return cur.rowcount > 0


def clear_history() -> int:
    """Delete all detection records and return count removed."""
    with _db_lock, _get_conn() as conn:
        cur = conn.execute("DELETE FROM detections")
        conn.commit()
        return int(cur.rowcount)


def get_distinct_damage_types() -> list[str]:
    """Return sorted distinct damage class names currently stored in DB."""
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT DISTINCT detection_type FROM detections WHERE detection_type IS NOT NULL ORDER BY detection_type ASC"
        ).fetchall()
        return [str(r[0]) for r in rows if r[0]]


def get_dashboard_stats() -> dict[str, Any]:
    """Compute real dashboard statistics strictly from SQLite records."""
    with _get_conn() as conn:
        agg = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN UPPER(severity) = 'HIGH' THEN 1 ELSE 0 END) AS high_cnt,
                SUM(CASE WHEN UPPER(severity) = 'MEDIUM' THEN 1 ELSE 0 END) AS med_cnt,
                SUM(CASE WHEN UPPER(severity) = 'LOW' THEN 1 ELSE 0 END) AS low_cnt,
                AVG(confidence) AS avg_conf
            FROM detections
            """
        ).fetchone()

        total = int(agg["total"] or 0)
        high_count = int(agg["high_cnt"] or 0)
        medium_count = int(agg["med_cnt"] or 0)
        low_count = int(agg["low_cnt"] or 0)
        avg_conf = agg["avg_conf"]
        avg_confidence_pct = round(float(avg_conf) * 100.0, 1) if avg_conf is not None else 0.0

        type_rows = conn.execute(
            """
            SELECT detection_type, COUNT(*) AS cnt
            FROM detections
            GROUP BY detection_type
            ORDER BY cnt DESC
            """
        ).fetchall()
        damage_breakdown = {str(r["detection_type"]): int(r["cnt"]) for r in type_rows}

        source_rows = conn.execute(
            """
            SELECT source, COUNT(*) AS cnt
            FROM detections
            GROUP BY source
            """
        ).fetchall()
        source_breakdown = {str(r["source"]): int(r["cnt"]) for r in source_rows}

        pothole_count = sum(
            cnt for name, cnt in damage_breakdown.items() if "pothole" in name.lower()
        )
        crack_count = sum(
            cnt for name, cnt in damage_breakdown.items() if "crack" in name.lower()
        )

        recent_rows = conn.execute(
            "SELECT * FROM detections ORDER BY timestamp DESC, id DESC LIMIT 8"
        ).fetchall()

        return {
            "total_detections": total,
            "potholes": int(pothole_count),
            "cracks": int(crack_count),
            "high_severity": high_count,
            "medium_severity": medium_count,
            "low_severity": low_count,
            "avg_confidence_pct": avg_confidence_pct,
            "damage_breakdown": damage_breakdown,
            "source_breakdown": source_breakdown,
            "recent_detections": [_row_to_dict(r) for r in recent_rows],
        }


def get_analytics_data(period: str = "day") -> dict[str, Any]:
    """Compute Chart.js analytics series (type, severity, timeline) from SQLite."""
    stats = get_dashboard_stats()
    period = period if period in ("day", "week", "month") else "day"
    now = datetime.now()

    if period == "day":
        cutoff = now - timedelta(days=30)
        fmt = "%Y-%m-%d"
    elif period == "week":
        cutoff = now - timedelta(weeks=12)
        fmt = "%Y-W%W"
    else:
        cutoff = now - timedelta(days=365)
        fmt = "%Y-%m"

    cutoff_str = cutoff.strftime("%Y-%m-%d %H:%M:%S")
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT timestamp, severity FROM detections WHERE timestamp >= ? ORDER BY timestamp ASC",
            (cutoff_str,),
        ).fetchall()

    timeline_counts: dict[str, int] = {}
    timeline_high: dict[str, int] = {}
    for row in rows:
        raw_ts = str(row["timestamp"] or "")
        if not raw_ts:
            continue
        try:
            dt = datetime.fromisoformat(raw_ts.replace(" ", "T"))
        except ValueError:
            continue
        bucket = dt.strftime(fmt)
        timeline_counts[bucket] = timeline_counts.get(bucket, 0) + 1
        if str(row["severity"]).upper() == "HIGH":
            timeline_high[bucket] = timeline_high.get(bucket, 0) + 1

    timeline_labels = sorted(timeline_counts.keys())
    timeline_values = [timeline_counts[k] for k in timeline_labels]
    timeline_high_values = [timeline_high.get(k, 0) for k in timeline_labels]

    return {
        "period": period,
        "damage_types": {
            "labels": list(stats["damage_breakdown"].keys()),
            "values": list(stats["damage_breakdown"].values()),
        },
        "severity": {
            "labels": ["LOW", "MEDIUM", "HIGH"],
            "values": [
                stats["low_severity"],
                stats["medium_severity"],
                stats["high_severity"],
            ],
        },
        "sources": {
            "labels": list(stats["source_breakdown"].keys()),
            "values": list(stats["source_breakdown"].values()),
        },
        "timeline": {
            "labels": timeline_labels,
            "values": timeline_values,
            "high_values": timeline_high_values,
        },
        "summary": {
            "total": stats["total_detections"],
            "avg_confidence_pct": stats["avg_confidence_pct"],
            "high": stats["high_severity"],
            "medium": stats["medium_severity"],
            "low": stats["low_severity"],
        },
    }
