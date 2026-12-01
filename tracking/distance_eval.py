"""Distance to objects from the bottom of their box (flat-road formula), checked against depth ground truth.

Flat road, camera height H, no pitch: a road point Z metres ahead appears fy*H/Z pixels below the
horizon row cy, so Z = fy * H / (v_bottom - cy).
Ground truth: nearest surface of the object from the depth camera (2nd percentile of the depth over
the object's pixels), which is what braking cares about.
Boxes come from the instance masks (perfect boxes), so only the geometry is tested, not the detector.

Error diagnosis per object (from the depth at the object's lowest pixels):
  lowest_height_m : height of the lowest visible point above our road plane (0 = touches the road)
  overhang_m      : how much closer the nearest surface is than the lowest point (e.g. rear bumper)
  surface         : what is just below the object in the semantic image (road, sidewalk, other)

Run: python tracking/distance_eval.py
Output: docs/distance_flat_road.csv (summary), tracking/runs/distance_rows.csv (every object)
"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"
OUT_SUMMARY = REPO_ROOT / "docs" / "distance_flat_road.csv"
OUT_ROWS = REPO_ROOT / "tracking" / "runs" / "distance_rows.csv"

TAG_TO_CLASS = {14: "car", 15: "truck", 16: "truck", 12: "pedestrian", 13: "cyclist", 18: "cyclist", 19: "cyclist"}
SURFACE = {1: "road", 24: "road", 2: "sidewalk"}   # CARLA semantic tags: 1 road, 24 road line, 2 sidewalk
CLASSES = ["car", "truck", "pedestrian", "cyclist"]
SURFACES = ["road", "sidewalk", "other"]
MIN_PIXELS = 50               # ignore tiny objects (same rule as make_labels.py)
MIN_BELOW_HORIZON_PX = 3      # box bottom must be clearly below the horizon row
MAX_GT_DEPTH_M = 80.0         # beyond this, one pixel is worth more than 10 m
DIST_BINS = [0, 10, 20, 30, 40, 60, 80]


def decode_depth(depth_bgr):
    """CARLA raw depth PNG -> metres (distance along the camera's forward axis)."""
    b, g, r = (depth_bgr[:, :, i].astype(np.float64) for i in range(3))
    return 1000.0 * (r + g * 256 + b * 65536) / (256 ** 3 - 1)


def objects(instance_bgr):
    """(class, object id, bottom row, mask, bottom hidden?, columns of the bottom row) per road user."""
    tag = instance_bgr[:, :, 2]
    obj_id = instance_bgr[:, :, 1].astype(np.int32) * 256 + instance_bgr[:, :, 0]
    relevant = np.isin(tag, list(TAG_TO_CLASS)) & (obj_id > 0)
    height = tag.shape[0]
    found = []
    for oid in np.unique(obj_id[relevant]):
        mask = relevant & (obj_id == oid)
        if mask.sum() < MIN_PIXELS:
            continue
        tags, counts = np.unique(tag[mask], return_counts=True)
        names = {TAG_TO_CLASS[int(t)] for t in tags}
        name = "cyclist" if "cyclist" in names else TAG_TO_CLASS[int(tags[np.argmax(counts)])]
        ys, xs = np.nonzero(mask)
        bottom = int(ys.max())
        cols = xs[ys == bottom]
        # Bottom hidden? Another road user just below the lowest pixels means something in front
        # covers the lower part, so the box ends too high.
        hidden = False
        if bottom + 1 < height:
            below_tag, below_id = tag[bottom + 1, cols], obj_id[bottom + 1, cols]
            hidden = bool((np.isin(below_tag, list(TAG_TO_CLASS)) & (below_id != oid)).mean() > 0.5)
        found.append((name, int(oid), bottom, mask, hidden, cols))
    return found


def batch_runs():
    """The runs of the YOLO dataset batch: status ok in data/raw/batch_log.jsonl, newest per town and weather."""
    newest = {}
    for line in (RAW_DIR / "batch_log.jsonl").read_text().splitlines():
        if line.strip():
            entry = json.loads(line)
            if entry["status"] == "ok" and entry["run"]:
                newest[(entry["town"], entry["weather"])] = RAW_DIR / entry["run"]
    return [newest[k] for k in sorted(newest)]


def distance_bin(z):
    for lo, hi in zip(DIST_BINS, DIST_BINS[1:]):
        if lo <= z < hi:
            return f"{lo}-{hi} m"
    return None


def summarise(rows, key_fn, keys, title, table, out):
    print(f"\n{title}")
    print(f"{'group':<22}{'objects':>8}{'bias m':>8}{'med |err|':>10}{'p90 |err|':>10}{'rel %':>7}"
          f"{'low pt h m':>11}{'overhang m':>11}")
    groups = defaultdict(list)
    for r in rows:
        groups[key_fn(r)].append(r)
    for k in keys:
        g = groups.get(k)
        if not g:
            continue
        gt = np.array([r["gt_m"] for r in g])
        err = np.array([r["est_m"] for r in g]) - gt
        stats = {"table": table, "group": k, "objects": len(g),
                 "bias_m": round(float(np.median(err)), 2),
                 "median_abs_m": round(float(np.median(np.abs(err))), 2),
                 "p90_abs_m": round(float(np.percentile(np.abs(err), 90)), 2),
                 "median_rel_pct": round(float(np.median(np.abs(err) / gt * 100)), 1),
                 "median_lowest_height_m": round(float(np.median([r["lowest_height_m"] for r in g])), 3),
                 "median_overhang_m": round(float(np.median([r["overhang_m"] for r in g])), 2)}
        print(f"{str(k):<22}{stats['objects']:>8}{stats['bias_m']:>8.2f}{stats['median_abs_m']:>10.2f}"
              f"{stats['p90_abs_m']:>10.2f}{stats['median_rel_pct']:>7.1f}"
              f"{stats['median_lowest_height_m']:>11.3f}{stats['median_overhang_m']:>11.2f}")
        out.append(stats)


def main():
    runs = batch_runs()
    print(f"{len(runs)} runs from data/raw/batch_log.jsonl")
    rows, skipped = [], Counter()
    for run_dir in runs:
        meta = json.loads((run_dir / "meta.json").read_text())
        K = meta["camera"]["intrinsics"]
        fy, cy = K["fy"], K["cy"]
        cam_h = meta["camera"]["mount_m"]["z"]
        img_h = meta["camera"]["height"]
        for inst_path in sorted((run_dir / "instance").glob("*.png")):
            instance = cv2.imread(str(inst_path), cv2.IMREAD_COLOR)
            depth = decode_depth(cv2.imread(str(run_dir / "depth" / inst_path.name), cv2.IMREAD_COLOR))
            semantic = cv2.imread(str(run_dir / "semantic" / inst_path.name), cv2.IMREAD_COLOR)[:, :, 2]
            for name, oid, bottom, mask, hidden, cols in objects(instance):
                if bottom >= img_h - 1:
                    skipped["cut off at image bottom"] += 1
                    continue
                below = bottom + 0.5 - cy          # centre of the lowest pixel row
                if below < MIN_BELOW_HORIZON_PX:
                    skipped["at or above horizon"] += 1
                    continue
                gt = float(np.percentile(depth[mask], 2))
                if gt > MAX_GT_DEPTH_M:
                    skipped["farther than 80 m"] += 1
                    continue
                z_low = float(np.median(depth[bottom, cols]))       # depth of the lowest visible point
                lowest_height = cam_h - below * z_low / fy          # its height above our road plane
                surface = "unknown"
                if bottom + 2 < img_h:
                    tag_below = int(np.bincount(semantic[bottom + 2, cols]).argmax())
                    surface = SURFACE.get(tag_below, "other")
                rows.append({"run": run_dir.name, "stem": inst_path.stem, "object_id": oid, "class": name,
                             "town": meta["town"], "weather": meta["weather_preset"],
                             "bottom_row": bottom, "gt_m": round(gt, 3), "est_m": round(fy * cam_h / below, 3),
                             "z_lowest_m": round(z_low, 3), "lowest_height_m": round(lowest_height, 3),
                             "overhang_m": round(z_low - gt, 3), "surface": surface,
                             "bottom_hidden": hidden, "dist_bin": distance_bin(gt)})
        print(f"  {run_dir.name}: {len(rows)} objects so far", flush=True)

    summary = []
    visible = [r for r in rows if not r["bottom_hidden"]]
    summarise(rows, lambda r: r["bottom_hidden"], [False, True],
              "Bottom of the box visible or hidden by another road user:", "bottom_hidden", summary)
    summarise(visible, lambda r: r["class"], CLASSES, "Per class (bottom visible):", "class", summary)
    summarise(visible, lambda r: f"{r['class']}/{r['surface']}", [f"{c}/{s}" for c in CLASSES for s in SURFACES],
              "Per class and surface below the object (bottom visible):", "class_surface", summary)
    bins = [distance_bin(lo) for lo in DIST_BINS[:-1]]
    summarise(visible, lambda r: f"{r['class']}/{r['dist_bin']}", [f"{c}/{b}" for c in ("car", "pedestrian") for b in bins],
              "Car and pedestrian per true distance (bottom visible):", "class_distance", summary)
    summarise(visible, lambda r: r["town"], sorted({r["town"] for r in rows}),
              "Per town (bottom visible):", "town", summary)
    print("\nSkipped:", dict(skipped))

    OUT_ROWS.parent.mkdir(parents=True, exist_ok=True)
    for path, data in ((OUT_ROWS, rows), (OUT_SUMMARY, summary)):
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    print(f"\nWrote {OUT_SUMMARY} and {OUT_ROWS}")


if __name__ == "__main__":
    main()