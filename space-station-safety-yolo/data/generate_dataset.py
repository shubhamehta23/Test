#!/usr/bin/env python3
import os
import random
import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CLASS_NAMES: List[str] = [
    "Oxygen Tank",
    "Nitrogen Tank",
    "First Aid Box",
    "Fire Alarm",
    "Safety Switch Panel",
    "Emergency Phone",
    "Fire Extinguisher",
]

# Simple color palette for classes
CLASS_COLORS = [
    (52, 152, 219),   # Oxygen Tank - blue
    (127, 140, 141),  # Nitrogen Tank - gray
    (46, 204, 113),   # First Aid Box - green
    (231, 76, 60),    # Fire Alarm - red
    (241, 196, 15),   # Safety Switch Panel - yellow
    (52, 73, 94),     # Emergency Phone - dark blue/gray
    (192, 57, 43),    # Fire Extinguisher - dark red
]

RNG = random.Random()


def ensure_dirs(root: Path):
    for split in ["train", "val", "test"]:
        (root / split / "images").mkdir(parents=True, exist_ok=True)
        (root / split / "labels").mkdir(parents=True, exist_ok=True)


def draw_background(img: Image.Image, rng: random.Random) -> None:
    """Draw a simple synthetic space station-like backdrop."""
    w, h = img.size
    draw = ImageDraw.Draw(img)
    # Base gradient-like floor/wall
    base = np.linspace(40, 70, h).astype(np.uint8)
    grad = np.tile(base[:, None], (1, w))
    bg = np.stack([grad + 10, grad, grad + 5], axis=-1)
    bg = np.clip(bg, 0, 255).astype(np.uint8)
    img.paste(Image.fromarray(bg, mode="RGB"))

    # Draw panels and pipes
    for _ in range(rng.randint(5, 10)):
        x1 = rng.randint(0, w - 60)
        y1 = rng.randint(0, h - 60)
        x2 = min(w - 1, x1 + rng.randint(60, 200))
        y2 = min(h - 1, y1 + rng.randint(20, 120))
        color = (60 + rng.randint(0, 40), 60 + rng.randint(0, 40), 60 + rng.randint(0, 40))
        draw.rounded_rectangle([x1, y1, x2, y2], radius=8, outline=(90, 90, 90), width=2, fill=color)

    # Grid lines
    for x in range(0, w, 80):
        draw.line([(x, 0), (x, h)], fill=(80, 80, 80), width=1)
    for y in range(0, h, 80):
        draw.line([(0, y), (w, y)], fill=(80, 80, 80), width=1)


def random_bbox(w: int, h: int, min_size: int, max_size: int, rng: random.Random) -> Tuple[int, int, int, int]:
    bw = rng.randint(min_size, max_size)
    bh = rng.randint(min_size, max_size)
    x1 = rng.randint(0, max(0, w - bw - 1))
    y1 = rng.randint(0, max(0, h - bh - 1))
    return x1, y1, x1 + bw, y1 + bh


def draw_object(draw: ImageDraw.ImageDraw, cls: int, bbox: Tuple[int, int, int, int]):
    x1, y1, x2, y2 = bbox
    color = CLASS_COLORS[cls]
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    w = x2 - x1
    h = y2 - y1
    font = ImageFont.load_default()

    if cls == 0:  # Oxygen Tank - cylinder + O2
        draw.rounded_rectangle([x1, y1, x2, y2], radius=min(w, h)//4, fill=color, outline=(20, 20, 20), width=2)
        draw.text((cx - w//6, cy - 6), "O2", fill=(255, 255, 255), font=font)
    elif cls == 1:  # Nitrogen Tank - cylinder + N2
        draw.rounded_rectangle([x1, y1, x2, y2], radius=min(w, h)//4, fill=color, outline=(20, 20, 20), width=2)
        draw.text((cx - w//6, cy - 6), "N2", fill=(255, 255, 255), font=font)
    elif cls == 2:  # First Aid Box - green square with cross
        draw.rectangle([x1, y1, x2, y2], fill=color, outline=(255, 255, 255), width=2)
        # White cross
        thickness = max(2, w // 8)
        draw.rectangle([cx - thickness//2, y1 + h//6, cx + thickness//2, y2 - h//6], fill=(255, 255, 255))
        draw.rectangle([x1 + w//6, cy - thickness//2, x2 - w//6, cy + thickness//2], fill=(255, 255, 255))
    elif cls == 3:  # Fire Alarm - red circle
        draw.ellipse([x1, y1, x2, y2], fill=color, outline=(200, 200, 200), width=2)
    elif cls == 4:  # Safety Switch Panel - yellow rectangle with stripes
        draw.rectangle([x1, y1, x2, y2], fill=color, outline=(20, 20, 20), width=2)
        # Hazard stripes
        for i in range(x1, x2, max(8, w // 10)):
            draw.line([(i, y1), (i + h, y2)], fill=(40, 40, 40), width=2)
    elif cls == 5:  # Emergency Phone - blue rectangle + handset icon
        draw.rounded_rectangle([x1, y1, x2, y2], radius=min(w, h)//6, fill=color, outline=(200, 200, 200), width=2)
        draw.text((cx - w//8, cy - 6), "☎", fill=(255, 255, 255), font=font)
    elif cls == 6:  # Fire Extinguisher - red body + white nozzle
        draw.rectangle([x1, y1, x2, y2], fill=color, outline=(20, 20, 20), width=2)
        # Nozzle
        draw.rectangle([x2 - w//4, y1 - h//6, x2 - w//4 + max(3, w//12), y1 + h//6], fill=(240, 240, 240))


def bbox_to_yolo(bbox: Tuple[int, int, int, int], img_w: int, img_h: int) -> Tuple[float, float, float, float]:
    x1, y1, x2, y2 = bbox
    bw = x2 - x1
    bh = y2 - y1
    xc = x1 + bw / 2.0
    yc = y1 + bh / 2.0
    return xc / img_w, yc / img_h, bw / img_w, bh / img_h


def save_labels(label_path: Path, labels: List[Tuple[int, Tuple[float, float, float, float]]]):
    with open(label_path, "w", encoding="utf-8") as f:
        for cls, (xc, yc, w, h) in labels:
            f.write(f"{cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")


def generate_split(root: Path, split: str, num_images: int, imgsz: int, rng: random.Random):
    images_dir = root / split / "images"
    labels_dir = root / split / "labels"
    for i in range(num_images):
        img = Image.new("RGB", (imgsz, imgsz))
        draw_background(img, rng)
        draw = ImageDraw.Draw(img)
        n_objs = rng.randint(2, 6)
        labels = []
        for _ in range(n_objs):
            cls = rng.randint(0, len(CLASS_NAMES) - 1)
            bbox = random_bbox(imgsz, imgsz, min_size=max(20, imgsz//12), max_size=max(40, imgsz//4), rng=rng)
            draw_object(draw, cls, bbox)
            labels.append((cls, bbox_to_yolo(bbox, imgsz, imgsz)))

        img_name = f"{split}_{i:05d}.jpg"
        label_name = img_name.replace('.jpg', '.txt')
        img.save(images_dir / img_name, quality=95)
        save_labels(labels_dir / label_name, labels)


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic YOLO dataset for space station safety equipment")
    parser.add_argument("--out", type=str, default="data/dataset", help="Output dataset root directory")
    parser.add_argument("--train", type=int, default=60, help="Number of training images")
    parser.add_argument("--val", type=int, default=20, help="Number of validation images")
    parser.add_argument("--test", type=int, default=20, help="Number of test images")
    parser.add_argument("--imgsz", type=int, default=640, help="Square image size (pixels)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    global RNG
    RNG = random.Random(args.seed)

    root = Path(args.out)
    ensure_dirs(root)

    print(f"Generating dataset at {root.resolve()} ...")
    generate_split(root, "train", args.train, args.imgsz, RNG)
    generate_split(root, "val", args.val, args.imgsz, RNG)
    generate_split(root, "test", args.test, args.imgsz, RNG)
    print("Done. Classes:")
    for i, name in enumerate(CLASS_NAMES):
        print(f"  {i}: {name}")


if __name__ == "__main__":
    main()
