"""Package data/yolo for training in the cloud.

Images are converted from PNG to JPG (about 5 times smaller, faster upload).
Labels, dataset.yaml and summary.json are copied unchanged.
"""
import zipfile
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "yolo"
OUT_DIR = ROOT / "data" / "export"
NAME = "yolo_carla"
JPEG_QUALITY = 95


def main():
    if not (SRC / "dataset.yaml").exists():
        raise SystemExit("data/yolo not found: run 'dvc repro' first")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = OUT_DIR / f"{NAME}.zip"

    count = 0
    # JPGs are already compressed, so the zip only stores them (ZIP_STORED is faster)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for extra in ("dataset.yaml", "summary.json"):
            if (SRC / extra).exists():
                zf.write(SRC / extra, f"{NAME}/{extra}")

        for split in ("train", "val", "test"):
            images = sorted((SRC / "images" / split).glob("*.png"))
            for img_path in images:
                image = cv2.imread(str(img_path))
                ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                if not ok:
                    raise RuntimeError(f"Could not encode {img_path}")
                zf.writestr(f"{NAME}/images/{split}/{img_path.stem}.jpg", buffer.tobytes())

                label = SRC / "labels" / split / f"{img_path.stem}.txt"
                if label.exists():   # background images may have no label file
                    zf.write(label, f"{NAME}/labels/{split}/{label.name}")
                count += 1
            print(f"{split}: {len(images)} images")

    size_mb = zip_path.stat().st_size / 1e6
    print(f"{count} images -> {zip_path} ({size_mb:.0f} MB)")


if __name__ == "__main__":
    main()