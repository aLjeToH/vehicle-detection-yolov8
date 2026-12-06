"""Stage 2: fine-tune a stage-1 checkpoint with a lower learning rate and a cosine schedule.

Example:
    python src/finetune.py --weights runs/detect/stage1/weights/best.pt --epochs 35
"""
import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune a trained YOLOv8 checkpoint (stage 2).")
    parser.add_argument("--weights", required=True, help="Checkpoint from stage 1 (best.pt).")
    parser.add_argument("--data", default="data/data.yaml", help="Path to the dataset YAML config.")
    parser.add_argument("--epochs", type=int, default=35, help="Number of additional epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size.")
    parser.add_argument("--batch", type=int, default=32, help="Batch size.")
    parser.add_argument("--device", default="0", help="CUDA device id(s), e.g. '0', or 'cpu'.")
    parser.add_argument("--workers", type=int, default=8, help="Number of dataloader workers.")
    parser.add_argument("--lr0", type=float, default=0.001, help="Initial learning rate (10x lower than stage 1).")
    parser.add_argument("--lrf", type=float, default=0.01, help="Final LR as a fraction of lr0.")
    parser.add_argument("--warmup-epochs", type=float, default=1.0, help="Warmup epochs.")
    parser.add_argument("--project", default="runs/detect", help="Directory where runs are saved.")
    parser.add_argument("--name", default="stage2", help="Run name (subfolder of --project).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    weights = Path(args.weights)
    if not weights.exists():
        raise SystemExit(f"Weights not found: {weights}")
    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(f"Dataset config not found: {data_path}. See data/README.md.")

    if not torch.cuda.is_available():
        print("CUDA is not available, training will run on CPU (slow).")

    model = YOLO(str(weights))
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
        lr0=args.lr0,
        lrf=args.lrf,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=args.warmup_epochs,
        cos_lr=True,
    )

    # Final validation of the best checkpoint.
    metrics = model.val(data=str(data_path.resolve()))
    print(f"mAP50:    {metrics.box.map50:.3f}")
    print(f"mAP50-95: {metrics.box.map:.3f}")


if __name__ == "__main__":
    torch.multiprocessing.freeze_support()
    main()
