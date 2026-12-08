"""YOLOv8 training script for custom Road Damage Detection model."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config


def verify_dataset(data_yaml_path: Path) -> tuple[bool, str]:
    """Verify data.yaml and required train/val image directories exist and are non-empty."""
    if not data_yaml_path.is_file():
        return False, f"Dataset config not found at: {data_yaml_path}"

    cfg = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8")) or {}
    base_rel = cfg.get("path", "../dataset")
    dataset_root = Path(base_rel)
    if not dataset_root.is_absolute():
        dataset_root = (data_yaml_path.parent / dataset_root).resolve()

    train_dir = dataset_root / cfg.get("train", "images/train")
    val_dir = dataset_root / cfg.get("val", "images/val")

    if not train_dir.is_dir() or not val_dir.is_dir():
        return (
            False,
            "Dataset directories not found.\n"
            f"Expected:\n  Train images: {train_dir}\n  Val images:   {val_dir}\n"
            "Please prepare a YOLO-format dataset before running training.",
        )

    image_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    train_images = [p for p in train_dir.rglob("*") if p.suffix.lower() in image_exts]
    val_images = [p for p in val_dir.rglob("*") if p.suffix.lower() in image_exts]

    if not train_images or not val_images:
        return (
            False,
            f"Dataset is empty (train={len(train_images)}, val={len(val_images)} images).\n"
            "Add annotated YOLO images and labels before training.",
        )

    return True, f"Dataset verified: {len(train_images)} train images, {len(val_images)} val images."


def main() -> int:
    parser = argparse.ArgumentParser(description="Train YOLOv8 Road Damage Detection Model")
    parser.add_argument("--data", type=str, default=str(Path(__file__).parent / "data.yaml"), help="Path to data.yaml")
    parser.add_argument("--weights", type=str, default="yolov8n.pt", help="Base YOLO weights (e.g. yolov8n.pt, yolov8s.pt)")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=config.IMAGE_SIZE, help="Input image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--device", type=str, default="", help="Device (e.g. '0' for GPU or 'cpu')")
    parser.add_argument("--fraction", type=float, default=1.0, help="Fraction of training dataset to use (0.1 - 1.0)")
    parser.add_argument("--workers", type=int, default=(0 if os.name == "nt" else 4), help="DataLoader workers")
    parser.add_argument("--name", type=str, default="road_damage_train", help="Run name inside runs/")
    args = parser.parse_args()

    data_yaml = Path(args.data).resolve()
    ok, msg = verify_dataset(data_yaml)
    print(msg)
    if not ok:
        return 1

    from ultralytics import YOLO

    print(f"Loading base YOLO model: {args.weights}")
    model = YOLO(args.weights)

    train_kwargs = {
        "data": str(data_yaml),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "fraction": args.fraction,
        "workers": args.workers,
        "project": str(PROJECT_ROOT / "runs"),
        "name": args.name,
        "exist_ok": True,
    }
    if args.device:
        train_kwargs["device"] = args.device

    print("Starting YOLO training...")
    results = model.train(**train_kwargs)

    save_dir = Path(getattr(results, "save_dir", PROJECT_ROOT / "runs" / args.name))
    best_pt_src = save_dir / "weights" / "best.pt"
    if not best_pt_src.is_file():
        print(f"Training finished, but best.pt was not found at {best_pt_src}")
        return 1

    dest_models_dir = PROJECT_ROOT / "models"
    dest_models_dir.mkdir(parents=True, exist_ok=True)
    best_pt_dst = dest_models_dir / "best.pt"
    shutil.copy2(best_pt_src, best_pt_dst)

    print(f"Training complete! Best model copied to: {best_pt_dst}")
    print("Run `python training/evaluate.py` to generate evaluation metrics for the web dashboard.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

