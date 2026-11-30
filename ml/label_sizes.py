"""Box sizes per class and split in the YOLO dataset (pixels), to check whether objects are too small to detect."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "data" / "yolo" / "labels"
CLASSES = ["car", "truck", "pedestrian", "cyclist", "traffic_light", "traffic_sign"]
IMG_W, IMG_H = 800, 600


def main():
    print(f"{'split':6} {'class':14} {'boxes':>6} {'median h':>9} {'p25 h':>6} {'p75 h':>6} {'< 10 px':>8} {'< 16 px':>8}")
    for split in ("train", "val", "test"):
        heights = {c: [] for c in range(len(CLASSES))}
        for label_file in (LABELS / split).glob("*.txt"):
            for line in label_file.read_text().splitlines():
                parts = line.split()
                if len(parts) == 5:
                    heights[int(parts[0])].append(float(parts[4]) * IMG_H)
        for c, name in enumerate(CLASSES):
            h = np.array(heights[c])
            if len(h) == 0:
                continue
            print(f"{split:6} {name:14} {len(h):6d} {np.median(h):9.1f} {np.percentile(h, 25):6.1f} "
                  f"{np.percentile(h, 75):6.1f} {100 * np.mean(h < 10):7.0f}% {100 * np.mean(h < 16):7.0f}%")
        print()


if __name__ == "__main__":
    main()