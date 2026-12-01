"""Parity check: does the C++ detector find the same boxes as Python (Ultralytics), on every device?

Reference: Ultralytics predict with the OpenVINO FP32 model on the CPU, same settings as the C++ code
(800 x 800 letterbox, confidence 0.25, NMS IoU 0.7). Each C++ result file (inference/runs/cpp_*.csv) is
compared box by box (same class, overlap >= 0.5): share of matched boxes, coordinate and confidence differences.
Every result is also scored against the ground-truth labels at this operating point (precision and recall,
same class, IoU >= 0.5), which is what matters in the car (mAP averages over all confidence thresholds).

Run after the C++ runs:  python ml/parity_cpp.py
Output: docs/cpp_parity.csv
"""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent.parent
TEST_IMAGES = REPO_ROOT / "data" / "yolo" / "images" / "test"
TEST_LABELS = REPO_ROOT / "data" / "yolo" / "labels" / "test"
MODEL = REPO_ROOT / "ml" / "weights" / "fp32_openvino_model"
RUNS = REPO_ROOT / "inference" / "runs"
OUT_CSV = REPO_ROOT / "docs" / "cpp_parity.csv"
NAMES = ["car", "truck", "pedestrian", "cyclist", "traffic_light", "traffic_sign"]
IMG_W, IMG_H = 800, 600
MATCH_IOU = 0.5


def iou_matrix(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match(a, b):
    """a, b: lists of (class, conf, box). One-to-one pairs with the same class and IoU >= 0.5."""
    if not a or not b:
        return []
    iou = iou_matrix([x[2] for x in a], [x[2] for x in b])
    same = np.array([[x[0] == y[0] for y in b] for x in a])
    score = np.where(same, iou, 0.0)
    rows, cols = linear_sum_assignment(-score)
    return [(r, c) for r, c in zip(rows, cols) if score[r, c] >= MATCH_IOU]


def read_cpp(path):
    out = defaultdict(list)
    for row in csv.DictReader(path.open()):
        box = np.array([float(row[k]) for k in ("x1", "y1", "x2", "y2")])
        out[row["image"]].append((row["class"], float(row["conf"]), box))
    return out


def python_reference(images):
    model = YOLO(str(MODEL), task="detect")
    out = {}
    for p in images:
        r = model.predict(str(p), imgsz=800, conf=0.25, iou=0.7, device="cpu", verbose=False)[0]
        out[p.name] = [(NAMES[int(c)], float(s), b) for b, s, c in zip(
            r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy())]
    return out


def ground_truth(images):
    gt = {}
    for p in images:
        boxes = []
        label_file = TEST_LABELS / f"{p.stem}.txt"
        if label_file.exists():
            for line in label_file.read_text().splitlines():
                if line.strip():
                    c, cx, cy, bw, bh = line.split()
                    cx, cy, bw, bh = float(cx) * IMG_W, float(cy) * IMG_H, float(bw) * IMG_W, float(bh) * IMG_H
                    boxes.append((NAMES[int(c)], 1.0, np.array([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])))
        gt[p.name] = boxes
    return gt


def compare(result, reference, images):
    """Box-by-box agreement of a result with the Python reference."""
    n_res = n_ref = matched = 0
    coord_diffs, conf_diffs = [], []
    for p in images:
        a, b = result.get(p.name, []), reference.get(p.name, [])
        n_res += len(a)
        n_ref += len(b)
        for i, j in match(a, b):
            matched += 1
            coord_diffs.append(np.abs(a[i][2] - b[j][2]).max())
            conf_diffs.append(abs(a[i][1] - b[j][1]))
    return {"boxes": n_res, "reference_boxes": n_ref,
            "matched_pct": round(100 * matched / max(n_ref, 1), 2),
            "mean_coord_diff_px": round(float(np.mean(coord_diffs)), 3) if coord_diffs else "",
            "max_coord_diff_px": round(float(np.max(coord_diffs)), 2) if coord_diffs else "",
            "mean_conf_diff": round(float(np.mean(conf_diffs)), 4) if conf_diffs else ""}


def score_vs_gt(result, gt, images):
    tp = n_res = n_gt = 0
    for p in images:
        a, g = result.get(p.name, []), gt.get(p.name, [])
        n_res += len(a)
        n_gt += len(g)
        tp += len(match(a, g))
    return {"precision": round(tp / max(n_res, 1), 4), "recall": round(tp / max(n_gt, 1), 4)}


def main():
    images = sorted(p for p in TEST_IMAGES.iterdir() if p.suffix in (".png", ".jpg"))[:400]
    print(f"{len(images)} test images; running the Python reference (Ultralytics, OpenVINO FP32, CPU) ...")
    reference = python_reference(images)
    gt = ground_truth(images)

    rows = [{"result": "Python reference (FP32 CPU)", **compare(reference, reference, images),
             **score_vs_gt(reference, gt, images)}]
    for path in sorted(RUNS.glob("cpp_*.csv")):
        rows.append({"result": f"C++ {path.stem[4:]}", **compare(read_cpp(path), reference, images),
                     **score_vs_gt(read_cpp(path), gt, images)})

    print(f"\n{'result':<30}{'boxes':>7}{'matched %':>11}{'mean |d| px':>13}{'max |d| px':>12}"
          f"{'mean |d conf|':>15}{'precision':>11}{'recall':>8}")
    for r in rows:
        print(f"{r['result']:<30}{r['boxes']:>7}{r['matched_pct']:>11}{str(r['mean_coord_diff_px']):>13}"
              f"{str(r['max_coord_diff_px']):>12}{str(r['mean_conf_diff']):>15}{r['precision']:>11.3f}{r['recall']:>8.3f}")

    with OUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {OUT_CSV}")


if __name__ == "__main__":
    main()