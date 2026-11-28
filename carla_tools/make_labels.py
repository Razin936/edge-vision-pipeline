"""Create YOLO bounding-box labels for a recorded CARLA run.

Cars, trucks, pedestrians, cyclists and traffic signs come from the instance segmentation masks.
Traffic lights come from projecting each lamp head's 3D box into the image (camera geometry).
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["car", "truck", "pedestrian", "cyclist", "traffic_light", "traffic_sign"]

# CARLA semantic tag ids (CARLA 0.9.14 and newer) for objects taken from the instance masks
INSTANCE_TAG_TO_CLASS = {
    14: "car",
    15: "truck", 16: "truck",                        # bus counted as truck
    12: "pedestrian",
    13: "cyclist", 18: "cyclist", 19: "cyclist",     # rider, motorcycle, bicycle
    8: "traffic_sign",
}
TRAFFIC_LIGHT_TAG = 7

COLORS = {  # BGR colours for the preview images
    "car": (255, 128, 0), "truck": (255, 0, 255), "pedestrian": (0, 0, 255),
    "cyclist": (0, 255, 255), "traffic_light": (0, 255, 0), "traffic_sign": (255, 255, 0),
}

# Quality rules
MIN_PIXELS = 50        # instance objects: minimum visible pixels
MIN_SIDE = 6           # instance objects: minimum box width and height in pixels
SIGN_MIN_SIDE = 8      # traffic signs: minimum width and height
SIGN_MAX_ASPECT = 3.0  # traffic signs: reject boxes more than 3x taller than wide (or wider than tall)
TL_MIN_SIDE = 4        # traffic light heads: minimum width and height
TL_MIN_VISIBLE = 0.2   # traffic light heads: at least 20% of the box must be traffic-light pixels

REPO_ROOT = Path(__file__).resolve().parent.parent


def keep_box(name, x1, y1, x2, y2):
    """Quality filter for boxes from instance masks."""
    w, h = x2 - x1 + 1, y2 - y1 + 1
    if w < MIN_SIDE or h < MIN_SIDE:
        return False
    if name == "traffic_sign":
        if min(w, h) < SIGN_MIN_SIDE or max(w, h) / min(w, h) > SIGN_MAX_ASPECT:
            return False
    return True


def boxes_from_instance(image_bgr):
    """Return a list of (class_name, x1, y1, x2, y2) for objects found in the instance image."""
    tag = image_bgr[:, :, 2]                                                 # red = class tag
    obj_id = image_bgr[:, :, 1].astype(np.int32) * 256 + image_bgr[:, :, 0]  # green, blue = object id
    relevant = np.isin(tag, list(INSTANCE_TAG_TO_CLASS))
    boxes = []

    for oid in np.unique(obj_id[relevant]):
        mask = relevant & (obj_id == oid)
        if oid == 0:
            # No object id available: split into connected blobs per class instead
            for t in np.unique(tag[mask]):
                blob_mask = (mask & (tag == t)).astype(np.uint8)
                n, _, stats, _ = cv2.connectedComponentsWithStats(blob_mask, connectivity=8)
                for i in range(1, n):
                    x, y, w, h, area = stats[i]
                    name = INSTANCE_TAG_TO_CLASS[int(t)]
                    if area >= MIN_PIXELS and keep_box(name, x, y, x + w - 1, y + h - 1):
                        boxes.append((name, x, y, x + w - 1, y + h - 1))
            continue

        if mask.sum() < MIN_PIXELS:
            continue
        tags, counts = np.unique(tag[mask], return_counts=True)
        names = {INSTANCE_TAG_TO_CLASS[int(t)] for t in tags}
        # A rider and a bicycle share one object: label the whole thing as cyclist
        name = "cyclist" if "cyclist" in names else INSTANCE_TAG_TO_CLASS[int(tags[np.argmax(counts)])]
        ys, xs = np.nonzero(mask)
        box = (name, xs.min(), ys.min(), xs.max(), ys.max())
        if keep_box(*box):
            boxes.append(box)
    return boxes


def project_points(world_to_camera, corners, K):
    """Project 3D world points (metres) to pixel coordinates. Returns (u, v) or None if behind the camera."""
    points = np.c_[np.asarray(corners, dtype=float), np.ones(len(corners))]   # N x 4, homogeneous
    cam = (np.asarray(world_to_camera) @ points.T)[:3]                        # CARLA camera axes
    # CARLA camera axes: x forward, y right, z up  ->  standard: x right, y down, z forward
    x, y, z = cam[1], -cam[2], cam[0]
    if np.any(z <= 0.1):
        return None
    u = K["fx"] * x / z + K["cx"]
    v = K["fy"] * y / z + K["cy"]
    return u, v


def traffic_light_boxes(heads, world_to_camera, K, semantic_tag, width, height):
    """One box per visible traffic light lamp head."""
    boxes = []
    for head in heads:
        projected = project_points(world_to_camera, head["corners"], K)
        if projected is None:
            continue
        u, v = projected
        x1, x2 = int(np.floor(max(u.min(), 0))), int(np.ceil(min(u.max(), width - 1)))
        y1, y2 = int(np.floor(max(v.min(), 0))), int(np.ceil(min(v.max(), height - 1)))
        if x2 - x1 + 1 < TL_MIN_SIDE or y2 - y1 + 1 < TL_MIN_SIDE:
            continue   # too small, or outside the image
        region = semantic_tag[y1:y2 + 1, x1:x2 + 1]
        if (region == TRAFFIC_LIGHT_TAG).mean() < TL_MIN_VISIBLE:
            continue   # hidden behind something
        boxes.append(("traffic_light", x1, y1, x2, y2))
    return boxes


def to_yolo_line(name, x1, y1, x2, y2, width, height):
    """YOLO format: class_id x_center y_center box_width box_height, all divided by image size."""
    cx = (x1 + x2 + 1) / 2 / width
    cy = (y1 + y2 + 1) / 2 / height
    bw = (x2 - x1 + 1) / width
    bh = (y2 - y1 + 1) / height
    return f"{CLASSES.index(name)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def latest_run(raw_dir):
    runs = sorted(p for p in raw_dir.glob("run_*") if p.is_dir())
    if not runs:
        raise SystemExit(f"No run folders found in {raw_dir}")
    return runs[-1]


def main():
    parser = argparse.ArgumentParser(description="Make YOLO labels from a recorded CARLA run.")
    parser.add_argument("run", nargs="?", help="run folder (default: newest in data/raw)")
    args = parser.parse_args()

    run_dir = Path(args.run) if args.run else latest_run(REPO_ROOT / "data" / "raw")
    label_dir = run_dir / "labels"
    vis_dir = run_dir / "labels_vis"
    label_dir.mkdir(exist_ok=True)
    vis_dir.mkdir(exist_ok=True)

    # Geometry for traffic lights (only in runs recorded with the newer recorder)
    meta = json.loads((run_dir / "meta.json").read_text())
    K = meta["camera"]["intrinsics"]
    heads, poses = [], {}
    if (run_dir / "traffic_lights.json").exists() and (run_dir / "poses.jsonl").exists():
        heads = json.loads((run_dir / "traffic_lights.json").read_text())
        for line in (run_dir / "poses.jsonl").read_text().splitlines():
            if line.strip():
                pose = json.loads(line)
                poses[pose["stem"]] = pose["world_to_camera"]
    else:
        print("No traffic_lights.json / poses.jsonl in this run: traffic lights are skipped.")

    counts = {c: 0 for c in CLASSES}
    instance_files = sorted((run_dir / "instance").glob("*.png"))
    print(f"Labelling {len(instance_files)} images in {run_dir}")

    for inst_path in instance_files:
        stem = inst_path.stem
        instance = cv2.imread(str(inst_path), cv2.IMREAD_COLOR)
        height, width = instance.shape[:2]
        boxes = boxes_from_instance(instance)
        
        if stem in poses:
            semantic_tag = cv2.imread(str(run_dir / "semantic" / inst_path.name), cv2.IMREAD_COLOR)[:, :, 2]
            boxes += traffic_light_boxes(heads, poses[stem], K, semantic_tag, width, height)

        lines = [to_yolo_line(*b, width, height) for b in boxes]
        (label_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))

        # Preview: boxes drawn on the RGB image, for checking by eye
        rgb = cv2.imread(str(run_dir / "rgb" / inst_path.name), cv2.IMREAD_COLOR)
        for name, x1, y1, x2, y2 in boxes:
            counts[name] += 1
            cv2.rectangle(rgb, (int(x1), int(y1)), (int(x2), int(y2)), COLORS[name], 2)
            cv2.putText(rgb, name, (int(x1), max(int(y1) - 4, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLORS[name], 1, cv2.LINE_AA)
        cv2.imwrite(str(vis_dir / inst_path.name), rgb)

    (run_dir / "classes.txt").write_text("\n".join(CLASSES) + "\n")
    print("Boxes per class:")
    for name, n in counts.items():
        print(f"  {name:<14} {n}")
    print(f"Labels in {label_dir}, previews in {vis_dir}")


if __name__ == "__main__":
    main()