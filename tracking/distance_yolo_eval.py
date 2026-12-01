"""Distance from YOLO boxes: how much does the detector add to the flat-road distance error?

For every frame of the validation (Town05) and test (Town02) towns:
  1. run YOLO26n on the CPU, keep car, truck, pedestrian, cyclist
  2. match detections to the true objects (instance masks) by box overlap (IoU >= 0.5)
  3. distance with the corrected flat-road formula (per-class parameters fitted on the training towns,
     see tracking/distance_correct.py) from the detected box and from the true box, vs depth ground truth
  4. flag detections whose bottom may be hidden: another detection covers its bottom edge and ends lower

Run after tracking/distance_eval.py:  python tracking/distance_yolo_eval.py
Output: docs/distance_yolo.csv, docs/images/distance_yolo_sample.jpg
"""

import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from distance_correct import CAM_H, CY, FY, fit, load, print_header, print_row, stats
from distance_eval import DIST_BINS, batch_runs, decode_depth, distance_bin, objects

REPO_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = REPO_ROOT / "ml" / "weights" / "yolo26n_carla_v2.pt"
OUT_CSV = REPO_ROOT / "docs" / "distance_yolo.csv"
OUT_IMAGE = REPO_ROOT / "docs" / "images" / "distance_yolo_sample.jpg"

YOLO_CLASSES = {0: "car", 1: "truck", 2: "pedestrian", 3: "cyclist"}
COLORS = {"car": (255, 128, 0), "truck": (255, 0, 255), "pedestrian": (0, 0, 255), "cyclist": (0, 200, 255)}
CONF = 0.25            # Ultralytics default confidence
IOU_MATCH = 0.5        # a detection counts as the object if the boxes overlap this much
MIN_BELOW_PX = 3       # box bottom must be clearly below the horizon
MAX_GT_M = 80.0
BINS = [distance_bin(lo) for lo in DIST_BINS[:-1]]


def est_distance(bottom_y, cls, params):
    """Corrected flat-road distance from the bottom edge of a box (pixel row, continuous)."""
    below = bottom_y - CY
    if below < MIN_BELOW_PX:
        return None
    contact, overhang = params[cls]
    return FY * (CAM_H - contact) / below - overhang


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def match(det_boxes, gt_boxes):
    """Greedy one-to-one matching, best overlap first."""
    pairs = sorted(((iou(d, g), i, j) for i, d in enumerate(det_boxes) for j, g in enumerate(gt_boxes)), reverse=True)
    used_d, used_g, out = set(), set(), []
    for score, i, j in pairs:
        if score < IOU_MATCH:
            break
        if i not in used_d and j not in used_g:
            used_d.add(i)
            used_g.add(j)
            out.append((i, j))
    return out


def bottom_maybe_hidden(boxes):
    """Box i may have a hidden bottom if another box j covers its bottom edge (j's top is above i's
    bottom), ends at least 2 px lower (j is closer) and overlaps at least 30 % of i's width."""
    flags = []
    for i, a in enumerate(boxes):
        flag = False
        for j, b in enumerate(boxes):
            if i != j:
                overlap_w = min(a[2], b[2]) - max(a[0], b[0])
                if overlap_w > 0.3 * (a[2] - a[0]) and b[1] < a[3] and b[3] > a[3] + 2:
                    flag = True
                    break
        flags.append(flag)
    return flags


def ground_truth(instance, depth, img_h):
    """True road users with box (x1, y1, x2, y2 as pixel edges), nearest depth and hidden flag."""
    gts = []
    for name, oid, bottom, mask, hidden, cols in objects(instance):
        if bottom >= img_h - 1 or bottom + 1.0 - CY < MIN_BELOW_PX:
            continue
        gt_m = float(np.percentile(depth[mask], 2))
        if gt_m > MAX_GT_M:
            continue
        ys, xs = np.nonzero(mask)
        gts.append({"class": name, "box": (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1),
                    "bottom": bottom, "gt_m": gt_m, "hidden": hidden})
    return gts


def draw_sample(path, rgb_path, items):
    image = cv2.imread(str(rgb_path))
    for cls, box, est, gt_m, flag in items:
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        cv2.rectangle(image, (x1, y1), (x2, y2), COLORS[cls], 2)
        text = f"{est:.1f} / {gt_m:.1f} m" + (" ?" if flag else "")
        cv2.putText(image, text, (x1, max(y1 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(image, text, (x1, max(y1 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(image, "YOLO box: estimate / true distance (? = bottom maybe hidden)", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 90])


def main():
    rows = load()
    params = fit([r for r in rows if not r["hidden"] and r["split"] == "train"])
    model = YOLO(str(WEIGHTS))
    runs = batch_runs()
    out = []

    for split, town in (("val", "Town05_Opt"), ("test", "Town02_Opt")):
        records, gt_count, det_count, ms = [], Counter(), Counter(), []
        best = (0, None, [])   # frame with most matched objects, for the sample image
        town_runs = [r for r in runs if json.loads((r / "meta.json").read_text())["town"] == town]
        for run_dir in town_runs:
            img_h = json.loads((run_dir / "meta.json").read_text())["camera"]["height"]
            for rgb_path in sorted((run_dir / "rgb").glob("*.png")):
                result = model.predict(str(rgb_path), imgsz=800, conf=CONF, device="cpu", verbose=False)[0]
                ms.append(result.speed["inference"])
                boxes = result.boxes.xyxy.cpu().numpy()
                classes = result.boxes.cls.cpu().numpy().astype(int)
                dets = [(YOLO_CLASSES[c], b) for b, c in zip(boxes, classes) if c in YOLO_CLASSES]
                flags = bottom_maybe_hidden([d[1] for d in dets])

                instance = cv2.imread(str(run_dir / "instance" / rgb_path.name), cv2.IMREAD_COLOR)
                depth = decode_depth(cv2.imread(str(run_dir / "depth" / rgb_path.name), cv2.IMREAD_COLOR))
                gts = ground_truth(instance, depth, img_h)
                for g in gts:
                    if not g["hidden"]:
                        gt_count[distance_bin(g["gt_m"])] += 1

                frame_items = []
                for i, j in match([d[1] for d in dets], [g["box"] for g in gts]):
                    g, (cls, box) = gts[j], dets[i]
                    if not g["hidden"]:
                        det_count[distance_bin(g["gt_m"])] += 1
                    est_det = est_distance(float(box[3]), cls, params)
                    est_gt = est_distance(g["bottom"] + 1.0, g["class"], params)
                    if est_det is None or est_gt is None:
                        continue
                    records.append({"gt_m": g["gt_m"], "est_det": est_det, "est_gt": est_gt, "hidden": g["hidden"],
                                    "flag": flags[i], "dist_bin": distance_bin(g["gt_m"]),
                                    "class_ok": cls == g["class"], "bottom_err_px": float(box[3]) - (g["bottom"] + 1.0)})
                    frame_items.append((cls, box, est_det, g["gt_m"], flags[i]))
                if split == "test" and len(frame_items) > best[0]:
                    best = (len(frame_items), rgb_path, frame_items)

        visible = [r for r in records if not r["hidden"]]
        print(f"\n===== {split} ({town}): {sum(gt_count.values())} visible objects, "
              f"YOLO CPU inference median {np.median(ms):.0f} ms per image =====")
        print("Detection recall (bottom visible, IoU >= 0.5):")
        for b in BINS:
            if gt_count[b]:
                recall = 100 * det_count[b] / gt_count[b]
                print(f"  {b:<10}{det_count[b]:>6} / {gt_count[b]:<6}{recall:6.1f} %")
                out.append({"split": split, "table": "recall", "group": b, "objects": gt_count[b],
                            "recall_pct": round(recall, 1)})

        err = np.array([r["bottom_err_px"] for r in visible])
        print(f"Box bottom, detected minus true: median {np.median(err):+.1f} px, "
              f"p90 of |error| {np.percentile(np.abs(err), 90):.1f} px; class correct {np.mean([r['class_ok'] for r in visible]) * 100:.1f} %")

        print("Distance error, matched objects with visible bottom:")
        print_header("box used")
        for name, key in (("true box (part 1)", "est_gt"), ("YOLO box", "est_det")):
            s = stats(visible, lambda r, p, k=key: r[k], None)
            print_row(name, s)
            out.append({"split": split, "table": "distance", "group": name, **s})
        print_header("YOLO box, per distance")
        for b in BINS:
            g = [r for r in visible if r["dist_bin"] == b]
            if g:
                s = stats(g, lambda r, p: r["est_det"], None)
                print_row(b, s)
                out.append({"split": split, "table": "distance_yolo_bin", "group": b, **s})

        hidden = [r for r in records if r["hidden"]]
        n_tp = sum(r["flag"] for r in hidden)
        n_fp = sum(r["flag"] for r in visible)
        print(f"Hidden-bottom flag from boxes: {n_tp} of {len(hidden)} truly hidden flagged, "
              f"{n_fp} of {len(visible)} visible flagged by mistake")
        out.append({"split": split, "table": "hidden_flag", "group": "flagged hidden / hidden",
                    "objects": len(hidden), "recall_pct": round(100 * n_tp / max(len(hidden), 1), 1)})
        out.append({"split": split, "table": "hidden_flag", "group": "flagged visible / visible",
                    "objects": len(visible), "recall_pct": round(100 * n_fp / max(len(visible), 1), 1)})

    fields = []
    for row in out:
        fields += [k for k in row if k not in fields]
    with OUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(out)
    draw_sample(OUT_IMAGE, best[1], best[2])
    print(f"\nWrote {OUT_CSV} and {OUT_IMAGE} (frame {best[1].parent.parent.name}/{best[1].name}, {best[0]} objects)")


if __name__ == "__main__":
    main()