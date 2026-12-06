"""Export a trained YOLOv8 model to ONNX (e.g. for ONNX Runtime in C# / C++).

Example:
    python src/export_onnx.py --weights best.pt --imgsz 640 --simplify
"""
import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export YOLOv8 weights to ONNX.")
    parser.add_argument("--weights", required=True, help="Path to the .pt weights.")
    parser.add_argument("--imgsz", type=int, default=640, help="Export input size.")
    parser.add_argument("--opset", type=int, default=None, help="ONNX opset version (Ultralytics default if omitted).")
    parser.add_argument("--dynamic", action="store_true", help="Allow dynamic input shapes.")
    parser.add_argument("--simplify", action="store_true", help="Simplify the graph with onnxslim.")
    parser.add_argument("--half", action="store_true", help="Export in FP16 (requires a CUDA device).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not Path(args.weights).exists():
        raise SystemExit(f"Weights not found: {args.weights}")

    model = YOLO(args.weights)
    onnx_path = model.export(
        format="onnx",
        imgsz=args.imgsz,
        opset=args.opset,
        dynamic=args.dynamic,
        simplify=args.simplify,
        half=args.half,
    )
    print(f"ONNX model saved to: {onnx_path}")


if __name__ == "__main__":
    main()
