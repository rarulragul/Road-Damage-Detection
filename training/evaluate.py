"""Evaluate trained YOLOv8 model and export real metrics + confusion matrix for /performance."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from training.train import verify_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate trained YOLOv8 Road Damage model")
    parser.add_argument("--model", type=str, default=config.MODEL_PATH, help="Path to trained weights (models/best.pt)")
    parser.add_argument("--data", type=str, default=str(Path(__file__).parent / "data.yaml"), help="Path to data.yaml")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"], help="Dataset split to evaluate")
    parser.add_argument("--imgsz", type=int, default=config.IMAGE_SIZE, help="Image size")
    parser.add_argument("--conf", type=float, default=config.CONFIDENCE_THRESHOLD, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=config.IOU_THRESHOLD, help="IoU threshold")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.is_file():
        print(f"AI MODEL NOT FOUND at: {model_path}")
        print("Train or place your trained YOLO model at models/best.pt before running evaluation.")
        return 1

    data_yaml = Path(args.data).resolve()
    ok, msg = verify_dataset(data_yaml)
    print(msg)
    if not ok:
        return 1

    from ultralytics import YOLO

    model = YOLO(str(model_path))
    eval_run_name = "road_damage_eval"
    metrics = model.val(
        data=str(data_yaml),
        split=args.split,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        plots=True,
        workers=(0 if os.name == "nt" else 4),
        project=str(PROJECT_ROOT / "runs"),
        name=eval_run_name,
        exist_ok=True,
    )

    box = metrics.box
    precision = float(box.mp)
    recall = float(box.mr)
    map50 = float(box.map50)
    map50_95 = float(box.map)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # Per-class real metrics
    per_class = []
    names = getattr(model, "names", {}) or {}
    ap_class_index = getattr(box, "ap_class_index", [])
    for i, cls_idx in enumerate(ap_class_index):
        cls_name = names.get(int(cls_idx), f"class_{cls_idx}")
        p_i = float(box.p[i]) if i < len(box.p) else 0.0
        r_i = float(box.r[i]) if i < len(box.r) else 0.0
        ap50_i = float(box.ap50[i]) if i < len(box.ap50) else 0.0
        ap_i = float(box.ap[i]) if i < len(box.ap) else 0.0
        per_class.append(
            {
                "class_id": int(cls_idx),
                "class_name": str(cls_name),
                "precision": round(p_i, 4),
                "recall": round(r_i, 4),
                "map50": round(ap50_i, 4),
                "map50_95": round(ap_i, 4),
            }
        )

    results_dir = Path(config.RESULTS_FOLDER)
    results_dir.mkdir(parents=True, exist_ok=True)

    run_dir = Path(getattr(metrics, "save_dir", PROJECT_ROOT / "runs" / eval_run_name))
    cm_rel_path = None
    for cm_name in ("confusion_matrix.png", "confusion_matrix_normalized.png"):
        src_cm = run_dir / cm_name
        if src_cm.is_file():
            dst_cm = results_dir / cm_name
            shutil.copy2(src_cm, dst_cm)
            if cm_rel_path is None:
                cm_rel_path = f"results/{cm_name}"

    payload = {
        "available": True,
        "source": f"models/best.pt ({args.split} split)",
        "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": str(data_yaml.relative_to(PROJECT_ROOT).as_posix()),
        "split": args.split,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "map50": round(map50, 4),
        "map50_95": round(map50_95, 4),
        "f1_score": round(f1, 4),
        "per_class": per_class,
        "confusion_matrix_path": cm_rel_path,
    }

    out_json = results_dir / "evaluation_metrics.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n--- Evaluation Complete ---")
    print(f"Precision:  {payload['precision']:.4f}")
    print(f"Recall:     {payload['recall']:.4f}")
    print(f"F1 Score:   {payload['f1_score']:.4f}")
    print(f"mAP@50:     {payload['map50']:.4f}")
    print(f"mAP@50-95:  {payload['map50_95']:.4f}")
    print(f"Saved metrics to: {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

