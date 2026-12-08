"""Report generation utilities (PDF reports using ReportLab)."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

import config


def generate_pdf_report(record: dict[str, Any]) -> Path:
    """
    Generate a downloadable PDF inspection report for a stored detection record.

    All values are taken strictly from the database record.
    """
    os.makedirs(config.REPORTS_FOLDER, exist_ok=True)
    report_filename = f"road_damage_report_{record['id']}.pdf"
    output_path = Path(config.REPORTS_FOLDER) / report_filename

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=18,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontSize=10,
        textColor=colors.HexColor("#475569"),
        spaceAfter=14,
    )
    section_style = ParagraphStyle(
        "SectionHeader",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=colors.HexColor("#1e293b"),
        spaceBefore=10,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "BodyTextCustom",
        parent=styles["Normal"],
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#1e293b"),
    )

    elements: list[Any] = [
        Paragraph("AI-Based Road Damage Detection and Severity Assessment", title_style),
        Paragraph(
            f"Automated Computer Vision Inspection Report &bull; Generated {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            subtitle_style,
        ),
    ]

    # Annotated detection image if present on disk
    rel_img = str(record.get("image_path", "")).lstrip("/")
    img_path = config.BASE_DIR / rel_img
    if rel_img and img_path.is_file():
        elements.append(Paragraph("Annotated Detection Visual", section_style))
        try:
            rl_img = RLImage(str(img_path))
            max_w = 170 * mm
            max_h = 95 * mm
            aspect = rl_img.imageHeight / max(1, rl_img.imageWidth)
            draw_w = max_w
            draw_h = draw_w * aspect
            if draw_h > max_h:
                draw_h = max_h
                draw_w = draw_h / max(1e-6, aspect)
            rl_img.drawWidth = draw_w
            rl_img.drawHeight = draw_h
            elements.append(rl_img)
            elements.append(Spacer(1, 8))
        except Exception:
            elements.append(Paragraph("Annotated image could not be embedded.", body_style))

    elements.append(Paragraph("Detection Telemetry &amp; Assessment Summary", section_style))

    bbox = record.get("bbox", [0, 0, 0, 0])
    bbox_text = f"[{bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}] (px)"
    resolution_text = f"{record.get('image_width', 0)} x {record.get('image_height', 0)} px"

    table_data = [
        ["Field", "Measured Value"],
        ["Detection ID", f"#{record.get('id')}"],
        ["Date / Time", str(record.get("timestamp", ""))],
        ["Source", str(record.get("source", "")).upper()],
        ["Damage Type", str(record.get("detection_type", ""))],
        ["Confidence Score", f"{record.get('confidence_pct', 0)}% ({record.get('confidence', 0)})"],
        ["Severity Level", str(record.get("severity", ""))],
        ["Severity Score", str(record.get("severity_score", 0))],
        ["Relative Damage Area", f"{record.get('relative_area_pct', 0)}% of frame"],
        ["Bounding Box (x1, y1, x2, y2)", bbox_text],
        ["Frame Resolution", resolution_text],
        ["Regions in Frame", str(record.get("region_count", 1))],
    ]

    table = Table(table_data, colWidths=[62 * mm, 110 * mm])
    sev = str(record.get("severity", "LOW")).upper()
    sev_color = {
        "HIGH": colors.HexColor("#dc2626"),
        "MEDIUM": colors.HexColor("#d97706"),
        "LOW": colors.HexColor("#059669"),
    }.get(sev, colors.HexColor("#334155"))

    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9.5),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#f8fafc"), colors.white]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
                ("TEXTCOLOR", (1, 6), (1, 6), sev_color),
                ("FONTNAME", (1, 6), (1, 6), "Helvetica-Bold"),
            ]
        )
    )
    elements.append(table)
    elements.append(Spacer(1, 10))

    elements.append(Paragraph("Severity Explanation", section_style))
    reason = record.get("severity_reason") or "Calculated from detected bounding-box geometry and model confidence."
    elements.append(Paragraph(str(reason), body_style))

    doc.build(elements)
    return output_path

