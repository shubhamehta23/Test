#!/usr/bin/env python3
import argparse
from pathlib import Path

from ultralytics import YOLO
import yaml


def _resolve(base: Path, p: str) -> str:
    path = Path(p)
    return str(path if path.is_absolute() else (base / path).resolve())


def run_train(config_path: str, overrides: dict | None = None):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    base_dir = Path(config_path).resolve().parent
    if overrides:
        cfg.update({k: v for k, v in overrides.items() if v is not None})

    data_yaml = _resolve(base_dir, cfg.get("data", "data/data.yaml"))
    model_name = cfg.get("model", "yolov8n.pt")

    project_dir = cfg.get("project", "runs")
    project_dir = _resolve(base_dir, project_dir)

    device = cfg.get("device", "cpu")

    model = YOLO(model_name)

    # Ultralytics accepts direct args in train()
    results = model.train(
        data=data_yaml,
        epochs=cfg.get("epochs", 50),
        imgsz=cfg.get("imgsz", 640),
        batch=cfg.get("batch", 16),
        device=device,
        project=project_dir,
        name=cfg.get("name", "yolo-safety"),
        workers=cfg.get("workers", 4),
        seed=cfg.get("seed", 42),
        patience=cfg.get("patience", 20),
        optimizer=cfg.get("optimizer", "auto"),
        lr0=cfg.get("lr0", 0.01),
        verbose=True,
    )

    return results


def main():
    parser = argparse.ArgumentParser(description="Train YOLO model for space station safety equipment detection")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to training config YAML")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs")
    parser.add_argument("--device", type=str, default=None, help="Override device, e.g., 'cpu' or '0'")
    parser.add_argument("--project", type=str, default=None, help="Override project dir for runs")
    parser.add_argument("--name", type=str, default=None, help="Override run name")
    parser.add_argument("--imgsz", type=int, default=None, help="Override image size")
    parser.add_argument("--batch", type=int, default=None, help="Override batch size")
    args = parser.parse_args()
    run_train(args.config, overrides={
        "epochs": args.epochs,
        "device": args.device,
        "project": args.project,
        "name": args.name,
        "imgsz": args.imgsz,
        "batch": args.batch,
    })


if __name__ == "__main__":
    main()
