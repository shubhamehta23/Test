#!/usr/bin/env python3
import argparse
from pathlib import Path

from ultralytics import YOLO


def run_predict(weights: str, source: str, imgsz: int = 640, conf: float = 0.25, save: bool = True, project: str = "runs", name: str = "predict"):
    model = YOLO(weights)
    results = model.predict(source=source, imgsz=imgsz, conf=conf, save=save, project=project, name=name)
    return results


def main():
    parser = argparse.ArgumentParser(description="Run inference with YOLO model")
    parser.add_argument("--weights", type=str, default="runs/yolo-safety/weights/best.pt", help="Path to model weights")
    parser.add_argument("--source", type=str, default="data/dataset/test/images", help="Image/video path or directory")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--nosave", action="store_true", help="Do not save visualized predictions")
    parser.add_argument("--project", type=str, default="runs", help="Project directory for outputs")
    parser.add_argument("--name", type=str, default="predict", help="Run name for outputs")
    args = parser.parse_args()

    run_predict(
        weights=args.weights,
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        save=not args.nosave,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()
