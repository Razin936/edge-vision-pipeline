"""Run YOLO once on every frame of the 10 Hz sequences and store detections and ground truth.

Tracking experiments then run in seconds instead of re-running the detector each time.
Ground truth per frame: every road user in the instance image with its CARLA actor id
(actor id = green + 256 * blue), class, box and nearest depth (2nd percentile).
Ids around 42,700 in Town10HD are parked cars that belong to the map (not actors, speed 0).

Run after the sequence batch:  python tracking/cache_sequences.py
Output: tracking/runs/seq_cache/<run>.json
"""

import json
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from distance_eval import decode_depth

REPO_ROOT = Path(__file__).resolve().parent.parent
SEQ_DIR = REPO_ROOT / "data" / "raw_seq"
CACHE_DIR = REPO_ROOT / "tracking" / "runs" / "seq_cache"
WEIGHTS = REPO_ROOT / "ml" / "weights" / "yolo26n_carla_v2.pt"

SPLIT_BY_TOWN = {"Town05_Opt": "val", "Town02_Opt": "test"}   # all other towns: train
TAG_TO_CLASS = {14: "car", 15: "truck", 16: "truck", 12: "pedestrian", 13: "cyclist", 18: "cyclist", 19: "cyclist"}
YOLO_CLASSES = {0: "car", 1: "truck", 2: "pedestrian", 3: "cyclist"}
MIN_CONF = 0.1     # keep low-confidence boxes too; the tracker decides what to use
MIN_PIXELS = 50    # ground truth: ignore tiny objects (same rule as make_labels.py)


def ground_truth(instance_bgr, depth):
    """Every road user in the frame: actor id, class, box (pixel edges x1, y1, x2, y2), pixels, nearest depth."""
    tag = instance_bgr[:, :, 2]
    actor_id = instance_bgr[:, :, 1].astype(np.int32) + 256 * instance_bgr[:, :, 0].astype(np.int32)
    relevant = np.isin(tag, list(TAG_TO_CLASS)) & (actor_id > 0)
    found = []
    for oid in np.unique(actor_id[relevant]):
        mask = relevant & (actor_id == oid)
        pixels = int(mask.sum())
        if pixels < MIN_PIXELS:
            continue
        tags, counts = np.unique(tag[mask], return_counts=True)
        names = {TAG_TO_CLASS[int(t)] for t in tags}
        name = "cyclist" if "cyclist" in names else TAG_TO_CLASS[int(tags[np.argmax(counts)])]
        ys, xs = np.nonzero(mask)
        found.append({"id": int(oid), "class": name,
                      "box": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                      "pixels": pixels, "depth_m": round(float(np.percentile(depth[mask], 2)), 2)})
    return found


def ok_runs():
    runs = []
    for line in (SEQ_DIR / "batch_log.jsonl").read_text().splitlines():
        if line.strip():
            entry = json.loads(line)
            if entry["status"] == "ok" and entry["run"]:
                runs.append(SEQ_DIR / entry["run"])
    return runs


def main():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(WEIGHTS))
    for run_dir in ok_runs():
        start = time.time()
        meta = json.loads((run_dir / "meta.json").read_text())
        frames = []
        for rgb_path in sorted((run_dir / "rgb").glob("*.png")):
            result = model.predict(str(rgb_path), imgsz=800, conf=MIN_CONF, device="cpu", verbose=False)[0]
            dets = []
            for box, conf, cls in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy(),
                                      result.boxes.cls.cpu().numpy().astype(int)):
                if cls in YOLO_CLASSES:
                    dets.append({"box": [round(float(v), 1) for v in box], "conf": round(float(conf), 3),
                                 "class": YOLO_CLASSES[cls]})
            instance = cv2.imread(str(run_dir / "instance" / rgb_path.name), cv2.IMREAD_COLOR)
            depth = decode_depth(cv2.imread(str(run_dir / "depth" / rgb_path.name), cv2.IMREAD_COLOR))
            frames.append({"stem": rgb_path.stem, "dets": dets, "gts": ground_truth(instance, depth)})

        cache = {"run": run_dir.name, "town": meta["town"], "weather": meta["weather_preset"],
                 "split": SPLIT_BY_TOWN.get(meta["town"], "train"),
                 "dt_s": meta["fixed_delta_seconds"] * meta["every_ticks"], "ego_id": meta["ego_id"],
                 "frames": frames}
        (CACHE_DIR / f"{run_dir.name}.json").write_text(json.dumps(cache))
        n_det = np.mean([len(f["dets"]) for f in frames])
        n_gt = np.mean([len(f["gts"]) for f in frames])
        print(f"{run_dir.name}: {len(frames)} frames, {n_det:.1f} detections and {n_gt:.1f} true road users "
              f"per frame, {time.time() - start:.0f} s", flush=True)
    print(f"\nCache in {CACHE_DIR}")


if __name__ == "__main__":
    main()