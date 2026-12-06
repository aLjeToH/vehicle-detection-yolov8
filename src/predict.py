"""Run vehicle detection on an image, a folder of images, or a video and save annotated results.

Examples:
    python src/predict.py --weights best.pt --source street.jpg
    python src/predict.py --weights best.pt --source images/ --conf 0.4
    python src/predict.py --weights best.pt --source traffic.mp4 --device cpu
"""
import argparse
from collections import Counter
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect vehicles with a trained YOLOv8 model.")
    parser.add_argument("--weights", required=True, help="Path to model weights (.pt or .onnx).")
    parser.add_argument("--source", required=True, help="Image file, folder of images, or video file.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.7, help="IoU threshold for NMS.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument("--device", default=None, help="Device, e.g. '0' or 'cpu' (auto by default).")
    parser.add_argument("--project", default="runs/predict", help="Directory where results are saved.")
    parser.add_argument("--name", default="exp", help="Run name (subfolder of --project).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not Path(args.source).exists():
        raise SystemExit(f"Source not found: {args.source}")

    model = YOLO(args.weights)
    results = model.predict(
        source=args.source,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device,
        save=True,
        project=args.project,
        name=args.name,
        stream=True,  # Keeps memory usage flat on long videos.
        verbose=False,
    )

    totals = Counter()
    save_dir = None
    for frame_count, result in enumerate(results, start=1):
        save_dir = result.save_dir
        totals.update(result.names[int(c)] for c in result.boxes.cls)

    print(f"Processed {frame_count} image(s)/frame(s).")
    print("Detections per class: " + (", ".join(f"{k}={v}" for k, v in sorted(totals.items())) or "none"))
    print(f"Annotated results saved to: {save_dir}")


if __name__ == "__main__":
    main()
