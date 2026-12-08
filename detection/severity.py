"""Explainable, configurable road damage severity assessment module."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import config

# Configurable class-risk multipliers (unknown dynamic classes default to 1.0)
CLASS_SEVERITY_WEIGHTS: dict[str, float] = {
    "pothole": 1.25,
    "alligator crack": 1.15,
    "alligator_crack": 1.15,
    "rutting": 1.15,
    "crack": 1.0,
    "longitudinal crack": 0.95,
    "longitudinal_crack": 0.95,
    "transverse crack": 1.0,
    "transverse_crack": 1.0,
}


@dataclass
class SeverityResult:
    """Structured severity calculation output."""

    level: str
    score: float
    relative_area: float
    bbox_area: int
    reason: str


def _get_class_weight(damage_class: str) -> float:
    normalized = damage_class.strip().lower()
    if normalized in CLASS_SEVERITY_WEIGHTS:
        return CLASS_SEVERITY_WEIGHTS[normalized]
    for key, weight in CLASS_SEVERITY_WEIGHTS.items():
        if key in normalized:
            return weight
    return 1.0


def assess_severity(
    image_width: int,
    image_height: int,
    bbox: Sequence[float | int],
    confidence: float,
    damage_class: str,
    num_detections: int = 1,
    low_threshold: float | None = None,
    medium_threshold: float | None = None,
) -> SeverityResult:
    """
    Calculate severity deterministically from measurable geometry, confidence, class, and region count.

    - relative_area = bbox_area / image_area
    - density_factor scales gently when multiple damaged regions appear in the same frame
    - effective_score = relative_area * class_weight * density_factor * (0.7 + 0.3 * confidence)
    """
    cfg = config.get_config()
    low_thr = low_threshold if low_threshold is not None else cfg.low_severity_threshold
    med_thr = medium_threshold if medium_threshold is not None else cfg.medium_severity_threshold

    x1, y1, x2, y2 = [float(v) for v in bbox]
    box_w = max(0.0, x2 - x1)
    box_h = max(0.0, y2 - y1)
    bbox_area = int(round(box_w * box_h))
    image_area = max(1, int(image_width) * int(image_height))
    relative_area = min(1.0, bbox_area / float(image_area))

    class_weight = _get_class_weight(damage_class)
    clamped_conf = max(0.0, min(1.0, float(confidence)))
    regions = max(1, int(num_detections))
    density_factor = 1.0 + min(0.30, max(0, regions - 1) * 0.06)

    # Effective weighted score remains on the same scale as relative_area
    severity_score = relative_area * class_weight * density_factor * (0.75 + 0.25 * clamped_conf)

    if severity_score >= med_thr:
        level = "HIGH"
    elif severity_score >= low_thr:
        level = "MEDIUM"
    else:
        level = "LOW"

    rel_pct = relative_area * 100.0
    conf_pct = clamped_conf * 100.0
    low_pct = low_thr * 100.0
    med_pct = med_thr * 100.0

    if level == "HIGH":
        reason = (
            f"Large or high-impact {damage_class} region covering {rel_pct:.1f}% of the road image "
            f"(weighted score {severity_score:.3f} >= {med_pct:.1f}% HIGH threshold) "
            f"with {conf_pct:.1f}% confidence across {regions} detected region(s)."
        )
    elif level == "MEDIUM":
        reason = (
            f"Moderate {damage_class} damage covering {rel_pct:.1f}% of the road image "
            f"(weighted score {severity_score:.3f} between {low_pct:.1f}% and {med_pct:.1f}% thresholds) "
            f"with {conf_pct:.1f}% confidence across {regions} detected region(s)."
        )
    else:
        reason = (
            f"Localized {damage_class} damage covering {rel_pct:.1f}% of the road image "
            f"(weighted score {severity_score:.3f} < {low_pct:.1f}% MEDIUM threshold) "
            f"with {conf_pct:.1f}% confidence."
        )

    return SeverityResult(
        level=level,
        score=round(severity_score, 4),
        relative_area=round(relative_area, 4),
        bbox_area=bbox_area,
        reason=reason,
    )

