"""Validation script for the trained Road Damage Detection YOLO model."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from training.train import verify_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate trained YOLOv8 Road Damage model")
    parser.add_argument("--model", type=str, default=config.MODEL_PATH, help="Path to trained weights")
    parser.add_argument("--data", type=str, default=str(Path(__file__).parent / "data.yaml"), help="Path to data.yaml")
    parser.add_argument("--imgsz", type=int, default=config.IMAGE_SIZE, help="Image size")
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"], help="Dataset split")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.is_file():
        print(f"Trained model not found at: {model_path}")
        print("Train the model first using: python training/train.py")
        return 1

    data_yaml = Path(args.data).resolve()
    ok, msg = verify_dataset(data_yaml)
    print(msg)
    if not ok:
        return 1

    from ultralytics import YOLO

    model = YOLO(str(model_path))
    metrics = model.val(
        data=str(data_yaml),
        split=args.split,
        imgsz=args.imgsz,
        workers=(0 if os.name == "nt" else 4),
        project=str(PROJECT_ROOT / "runs"),
        name="road_damage_val",
        exist_ok=True,
    )

    box = metrics.box
    print("\n--- Validation Results ---")
    print(f"Precision (mp): {float(box.mp):.4f}")
    print(f"Recall (mr):    {float(box.mr):.4f}")
    print(f"mAP@50:         {float(box.map50):.4f}")
    print(f"mAP@50-95:      {float(box.map):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

