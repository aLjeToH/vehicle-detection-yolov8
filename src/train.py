"""Stage 1: train YOLOv8n on the vehicle dataset starting from COCO-pretrained weights.

Example:
    python src/train.py --data data/data.yaml --epochs 15 --batch 32 --device 0
"""
import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv8 on the vehicle detection dataset (stage 1).")
    parser.add_argument("--data", default="data/data.yaml", help="Path to the dataset YAML config.")
    parser.add_argument("--weights", default="yolov8n.pt", help="Initial weights (downloaded automatically if missing).")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size.")
    parser.add_argument("--batch", type=int, default=32, help="Batch size.")
    parser.add_argument("--device", default="0", help="CUDA device id(s), e.g. '0' or '0,1', or 'cpu'.")
    parser.add_argument("--workers", type=int, default=8, help="Number of dataloader workers.")
    parser.add_argument("--project", default="runs/detect", help="Directory where runs are saved.")
    parser.add_argument("--name", default="stage1", help="Run name (subfolder of --project).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if torch.cuda.is_available():
        print(f"CUDA available: {torch.cuda.get_device_name(0)}")
    else:
        print("CUDA is not available, training will run on CPU (slow).")

    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(f"Dataset config not found: {data_path}. See data/README.md.")

    model = YOLO(args.weights)
    model.train(
        data=str(data_path.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        plots=True,
    )
    print(f"Training finished. Best weights: {Path(args.project) / args.name / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    # Required for multiprocessing dataloaders on Windows.
    torch.multiprocessing.freeze_support()
    main()
