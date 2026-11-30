"""Build the YOLO dataset from recorded runs: split by town, cap background images, write dataset.yaml."""

import json
import os
import random
import shutil
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"
OUT_DIR = REPO_ROOT / "data" / "yolo"
LOG_FILE = RAW_DIR / "batch_log.jsonl"

CLASSES = ["car", "truck", "pedestrian", "cyclist", "traffic_light", "traffic_sign"]
SPLIT_BY_TOWN = {"Town05_Opt": "val", "Town02_Opt": "test"}   # Town01 in train: covers old-style traffic lights
MAX_BACKGROUND_SHARE = 0.10   # train only: at most 10% of images without any box
SEED = 0


def ok_runs():
    """Runs marked ok in the batch log (a later entry for the same run wins)."""
    runs = {}
    for line in LOG_FILE.read_text().splitlines():
        if line.strip():
            entry = json.loads(line)
            if entry["status"] == "ok":
                runs[entry["run"]] = entry
    return list(runs.values())


def link_or_copy(src, dst):
    """Hard link (no extra disk space on the same drive); copy if linking is not possible."""
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)   # always build from scratch, so the result matches the settings

    samples = {"train": [], "val": [], "test": []}
    for entry in ok_runs():
        split = SPLIT_BY_TOWN.get(entry["town"], "train")
        run_dir = RAW_DIR / entry["run"]
        for label_file in sorted((run_dir / "labels").glob("*.txt")):
            text = label_file.read_text()
            samples[split].append({
                "name": f"{entry['town']}_{entry['weather']}_{label_file.stem}",
                "image": run_dir / "rgb" / f"{label_file.stem}.png",
                "labels": text,
                "empty": not text.strip(),
            })

    # Keep only a small share of background (empty) images in train
    rng = random.Random(SEED)
    with_boxes = [s for s in samples["train"] if not s["empty"]]
    background = [s for s in samples["train"] if s["empty"]]
    keep = int(len(with_boxes) * MAX_BACKGROUND_SHARE / (1 - MAX_BACKGROUND_SHARE))
    rng.shuffle(background)
    samples["train"] = with_boxes + background[:keep]
    print(f"train: kept {min(keep, len(background))} of {len(background)} background images")

    summary = {"split_by_town": SPLIT_BY_TOWN, "max_background_share": MAX_BACKGROUND_SHARE, "splits": {}}
    print(f"\n{'split':<6} {'images':>6} {'empty':>6} " + " ".join(f"{c:>13}" for c in CLASSES))
    for split, items in samples.items():
        image_dir = OUT_DIR / "images" / split
        label_dir = OUT_DIR / "labels" / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        counts = Counter()
        for s in items:
            link_or_copy(s["image"], image_dir / f"{s['name']}.png")
            (label_dir / f"{s['name']}.txt").write_text(s["labels"])
            for line in s["labels"].splitlines():
                if line.strip():
                    counts[CLASSES[int(line.split()[0])]] += 1
        empty = sum(s["empty"] for s in items)
        summary["splits"][split] = {"images": len(items), "background": empty,
                                    "boxes": {c: counts[c] for c in CLASSES}}
        print(f"{split:<6} {len(items):>6} {empty:>6} " + " ".join(f"{counts[c]:>13}" for c in CLASSES))

    # dataset.yaml without "path": YOLO then uses the folder of the yaml file, so the dataset can be moved
    yaml_lines = ["# YOLO dataset built by carla_tools/build_dataset.py",
                  "train: images/train", "val: images/val", "test: images/test", "names:"]
    yaml_lines += [f"  {i}: {name}" for i, name in enumerate(CLASSES)]
    (OUT_DIR / "dataset.yaml").write_text("\n".join(yaml_lines) + "\n")
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nDataset written to {OUT_DIR}")


if __name__ == "__main__":
    main()