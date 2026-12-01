"""Cut out traffic-light head crops with ground-truth labels from the traffic-light runs.

Label per crop (from the simulator, not from colours in the image):
  red / yellow / green : head faces the camera (within 45 deg), state from tl_states.jsonl
  back                 : camera is behind the lamp face (90 deg or more): lamps cannot be seen
  45 to 90 deg         : skipped. Measured: at grazing angles (75 to 90 deg) lit lamps are often still
                         visible from the side, so "back" would contradict the image.
Whether a light is meant for the ego lane is a separate, geometric question (light-to-lane association).
Facing: lamp direction = head box yaw + 90 degrees (checked against the stop lines,
see the agreement printout). Splits by town, same as build_dataset.py.

Sources: data/raw_tl (natural light cycle) and data/raw_tl_yellow (all lights frozen yellow,
extra data for the rare class). Each crop records its source in index.csv.

Output: data/tl_crops/<split>/<label>/*.png, data/tl_crops/index.csv, data/tl_crops/contact_sheet.png
"""

import csv
import json
import math
import random
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from make_labels import TRAFFIC_LIGHT_TAG, project_points

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIRS = [REPO_ROOT / "data" / "raw_tl", REPO_ROOT / "data" / "raw_tl_yellow"]
OUT_DIR = REPO_ROOT / "data" / "tl_crops"

SPLIT_BY_TOWN = {"Town05_Opt": "val", "Town02_Opt": "test"}   # same as build_dataset.py, all others: train
SPLITS = ["train", "val", "test"]
LABELS = ["red", "yellow", "green", "back"]
STATE_TO_LABEL = {"Red": "red", "Yellow": "yellow", "Green": "green"}   # Off and Unknown are skipped

MIN_HEAD_HEIGHT_M = 0.8   # smaller heads are pedestrian parts (0.2 m and 0.5 m in Town10HD), not car lights
MIN_BOX_HEIGHT_PX = 10    # smaller crops are too blurry to read a state
MIN_VISIBLE = 0.2         # share of traffic-light pixels in the box (same rule as make_labels.py)
FRONT_MAX_DEG = 45        # camera within 45 deg of the lamp direction: lamps clearly visible
BACK_MIN_DEG = 90         # camera behind the lamp face: lamps cannot be seen; 45 to 90 is skipped
CROP_MARGIN = 0.25        # extra border around the box, as share of the longer box side


def angle_between(a, b):
    """Smallest difference between two directions, in degrees (0 to 180)."""
    return abs((a - b + 180.0) % 360.0 - 180.0)


def circular_mean(yaws_deg):
    """Average direction of several yaw angles (handles the jump from 180 to -180)."""
    s = sum(math.sin(math.radians(y)) for y in yaws_deg)
    c = sum(math.cos(math.radians(y)) for y in yaws_deg)
    return math.degrees(math.atan2(s, c))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_run(run_dir):
    """Everything one run needs: camera, head boxes with height and lamp direction, poses, states."""
    meta = json.loads((run_dir / "meta.json").read_text())
    heads = json.loads((run_dir / "traffic_lights.json").read_text())
    actors = json.loads((run_dir / "traffic_light_actors.json").read_text())
    poses = {p["stem"]: np.array(p["world_to_camera"]) for p in read_jsonl(run_dir / "poses.jsonl")}
    states = {s["stem"]: s["states"] for s in read_jsonl(run_dir / "tl_states.jsonl")}
    for h in heads:
        corners = np.array(h["corners"])
        h["center"] = corners.mean(axis=0)
        h["height_m"] = float(corners[:, 2].max() - corners[:, 2].min())
        h["face_yaw"] = actors[str(h["actor_id"])]["head_yaws"][h["head"]] + 90.0
    return meta, heads, actors, poses, states


def facing_agreement(heads, actors):
    """Check: lamp direction (head yaw + 90) vs stop lines (driving yaw + 180), for car heads."""
    agree = total = 0
    for h in heads:
        stops = actors[str(h["actor_id"])]["stop_waypoints"]
        if h["height_m"] < MIN_HEAD_HEIGHT_M or not stops:
            continue
        expected = circular_mean([s[2] for s in stops]) + 180.0
        total += 1
        agree += angle_between(h["face_yaw"], expected) < 30
    return agree, total


def contact_sheet(rows, path, per_label=16, cell_w=40, cell_h=80):
    """Random crops per label in one image, for checking the labels by eye."""
    rng = random.Random(0)
    label_w, gap = 100, 6
    sheet = np.full((len(LABELS) * (cell_h + gap) + gap, label_w + per_label * (cell_w + 4), 3), 255, np.uint8)
    for i, label in enumerate(LABELS):
        files = [r["file"] for r in rows if r["label"] == label]
        y = gap + i * (cell_h + gap)
        cv2.putText(sheet, label, (6, y + cell_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        for j, name in enumerate(rng.sample(files, min(per_label, len(files)))):
            crop = cv2.imread(str(OUT_DIR / name))
            x = label_w + j * (cell_w + 4)
            sheet[y:y + cell_h, x:x + cell_w] = cv2.resize(crop, (cell_w, cell_h), interpolation=cv2.INTER_LINEAR)
    cv2.imwrite(str(path), sheet)


def print_table(rows, title):
    """Crops per split and label."""
    counts = Counter((r["split"], r["label"]) for r in rows)
    print(f"\n{title}")
    print(f"{'split':<7}" + "".join(f"{label:>11}" for label in LABELS) + f"{'total':>8}")
    for split in SPLITS:
        n = [counts[(split, label)] for label in LABELS]
        print(f"{split:<7}" + "".join(f"{x:>11}" for x in n) + f"{sum(n):>8}")


def main():
    runs = sorted(p for raw_dir in RAW_DIRS for p in raw_dir.glob("run_*") if (p / "tl_states.jsonl").exists())
    if not runs:
        raise SystemExit(f"No traffic-light runs in {[str(d) for d in RAW_DIRS]}")
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)   # rebuild from scratch, so no old crops are left over
    for split in SPLITS:
        for label in LABELS:
            (OUT_DIR / split / label).mkdir(parents=True, exist_ok=True)

    rows, skipped, checked_towns = [], Counter(), set()
    for run_dir in runs:
        meta, heads, actors, poses, states = load_run(run_dir)
        town, weather = meta["town"], meta["weather_preset"]
        source = "forced_yellow" if meta.get("forced_tl_state") == "Yellow" else "natural"
        split = SPLIT_BY_TOWN.get(town, "train")
        K = meta["camera"]["intrinsics"]
        width, height = meta["camera"]["width"], meta["camera"]["height"]

        if town not in checked_towns:   # the map is the same in every run of a town: check once
            checked_towns.add(town)
            sizes = Counter(round(h["height_m"], 1) for h in heads)
            agree, total = facing_agreement(heads, actors)
            print(f"{town}: head heights (m) {dict(sorted(sizes.items()))}; "
                  f"facing agrees with stop lines for {agree}/{total} car heads")

        car_heads = [h for h in heads if h["height_m"] >= MIN_HEAD_HEIGHT_M]
        for stem, w2c in poses.items():
            cam_pos = np.linalg.inv(w2c)[:3, 3]   # camera position in the world
            semantic = rgb = None
            for h in car_heads:
                projected = project_points(w2c, h["corners"], K)
                if projected is None:
                    continue   # behind the camera
                u, v = projected
                if u.min() < 0 or v.min() < 0 or u.max() > width - 1 or v.max() > height - 1:
                    continue   # not fully inside the image
                x1, x2 = int(math.floor(u.min())), int(math.ceil(u.max()))
                y1, y2 = int(math.floor(v.min())), int(math.ceil(v.max()))
                bw, bh = x2 - x1 + 1, y2 - y1 + 1
                if bh < MIN_BOX_HEIGHT_PX:
                    skipped["too small"] += 1
                    continue
                if semantic is None:   # read the images only for frames that have a candidate
                    semantic = cv2.imread(str(run_dir / "semantic" / f"{stem}.png"), cv2.IMREAD_COLOR)[:, :, 2]
                    rgb = cv2.imread(str(run_dir / "rgb" / f"{stem}.png"), cv2.IMREAD_COLOR)
                visible = float((semantic[y1:y2 + 1, x1:x2 + 1] == TRAFFIC_LIGHT_TAG).mean())
                if visible < MIN_VISIBLE:
                    skipped["hidden"] += 1
                    continue

                to_cam = cam_pos[:2] - h["center"][:2]
                facing = angle_between(h["face_yaw"], math.degrees(math.atan2(to_cam[1], to_cam[0])))
                state = states[stem][str(h["actor_id"])]
                if facing <= FRONT_MAX_DEG:
                    label = STATE_TO_LABEL.get(state)
                    if label is None:
                        skipped[f"state {state}"] += 1
                        continue
                elif facing >= BACK_MIN_DEG:
                    label = "back"
                else:
                    skipped["grazing angle 45-90"] += 1
                    continue

                pad = int(round(CROP_MARGIN * max(bw, bh)))
                cx1, cy1 = max(x1 - pad, 0), max(y1 - pad, 0)
                cx2, cy2 = min(x2 + pad, width - 1), min(y2 + pad, height - 1)
                name = f"{split}/{label}/{run_dir.name}_{stem}_{h['actor_id']}_{h['head']}.png"
                cv2.imwrite(str(OUT_DIR / name), rgb[cy1:cy2 + 1, cx1:cx2 + 1])
                rows.append({"file": name, "split": split, "label": label, "source": source,
                             "town": town, "weather": weather, "state": state,
                             "facing_deg": round(facing, 1),
                             "distance_m": round(float(np.linalg.norm(cam_pos - h["center"])), 1),
                             "box_w": bw, "box_h": bh, "visible": round(visible, 2)})

    with (OUT_DIR / "index.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print_table([r for r in rows if r["source"] == "natural"], "Natural light cycle (data/raw_tl):")
    print_table([r for r in rows if r["source"] == "forced_yellow"], "Forced yellow (data/raw_tl_yellow):")
    print_table(rows, "All crops:")

    test = Counter((r["weather"], r["label"]) for r in rows if r["split"] == "test")
    print(f"\nTest (Town02) per weather, all sources:")
    for weather in sorted({r["weather"] for r in rows}):
        print(f"  {weather:<13}" + "".join(f"{test[(weather, label)]:>11}" for label in LABELS))
    print("\nSkipped:", dict(skipped))

    contact_sheet(rows, OUT_DIR / "contact_sheet.png")
    print(f"\n{len(rows)} crops in {OUT_DIR}, index.csv and contact_sheet.png written")


if __name__ == "__main__":
    main()