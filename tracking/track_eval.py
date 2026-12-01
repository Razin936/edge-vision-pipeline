"""Score the tracker on the 10 Hz CARLA sequences against the true actor ids.

Variants (one change at a time): detector only (new id every frame), IoU tracker (no motion model),
Kalman tracker (SORT idea), Kalman + second round for low-confidence boxes (ByteTrack idea).
Two settings (confidence for new tracks, frames a track may stay unseen) are tuned on the training
clips only (score = mean of MOTA and IDF1); validation (Town05) and test (Town02) are reported.

Metrics, counted over all frames of a split (only true objects with a box >= 20 px high are scored;
smaller ones count neither as missed nor as false):
  MOTA = 1 - (missed + false + id switches) / true objects   (detection and tracking together)
  IDF1 = share of object appearances carried by the right track id over the whole clip
  ID switch = a true object suddenly gets another track id; MT = mostly tracked (>= 80 % of its frames)

Run after tracking/cache_sequences.py:  python tracking/track_eval.py
Output: docs/tracking_results.csv, tracking/runs/tracks/<run>.json (tracks of the final setting)
"""

import csv
import itertools
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from tracker import Tracker, iou_matrix, match

REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = REPO_ROOT / "tracking" / "runs" / "seq_cache"
TRACKS_DIR = REPO_ROOT / "tracking" / "runs" / "tracks"
OUT_CSV = REPO_ROOT / "docs" / "tracking_results.csv"

MIN_EVAL_H = 20      # pixels: smaller true objects are not scored
MATCH_IOU = 0.5      # a track output counts as the true object if the boxes overlap this much
GRID = {"high_conf": [0.3, 0.4, 0.5, 0.6], "max_age": [3, 5, 10, 20]}


def box_h(box):
    return box[3] - box[1]


def detector_only(frames, high_conf):
    """Baseline without memory: every confident box gets a brand-new id in every frame."""
    outputs, next_id = [], 1
    for f in frames:
        out = []
        for d in f["dets"]:
            if d["conf"] >= high_conf:
                out.append((next_id, np.array(d["box"]), d["class"]))
                next_id += 1
        outputs.append(out)
    return outputs


def run_tracker(frames, **settings):
    tracker = Tracker(**settings)
    times, outputs = [], []
    for f in frames:
        t0 = time.perf_counter()
        outputs.append(tracker.step(f["dets"]))
        times.append((time.perf_counter() - t0) * 1000)
    return outputs, times


def count(frames, outputs):
    """CLEAR MOT counts and IDF1 parts for one clip."""
    c = Counter()
    last_track_of, pair_frames, tracked, seen = {}, Counter(), Counter(), Counter()
    for f, out in zip(frames, outputs):
        scored = [g for g in f["gts"] if box_h(g["box"]) >= MIN_EVAL_H]
        ignored = [g for g in f["gts"] if box_h(g["box"]) < MIN_EVAL_H]
        out_boxes = np.array([o[1] for o in out]).reshape(-1, 4)
        iou = iou_matrix([g["box"] for g in scored], out_boxes)

        # Keep last frame's pairs if they still overlap (CLEAR MOT rule), then best pairs for the rest
        pairs, used_g, used_o = [], set(), set()
        for gi, g in enumerate(scored):
            prev = last_track_of.get(g["id"])
            for oi, o in enumerate(out):
                if o[0] == prev and oi not in used_o and iou[gi, oi] >= MATCH_IOU:
                    pairs.append((gi, oi))
                    used_g.add(gi)
                    used_o.add(oi)
                    break
        rest_g = [i for i in range(len(scored)) if i not in used_g]
        rest_o = [i for i in range(len(out)) if i not in used_o]
        if rest_g and rest_o:
            sub_pairs, _, _ = match(iou[np.ix_(rest_g, rest_o)], MATCH_IOU)
            pairs += [(rest_g[a], rest_o[b]) for a, b in sub_pairs]

        matched_o = {oi for _, oi in pairs}
        ign_iou = iou_matrix(out_boxes, [g["box"] for g in ignored])
        for oi, o in enumerate(out):
            if oi in matched_o:
                continue
            small = box_h(o[1]) < MIN_EVAL_H
            covers_ignored = ign_iou.shape[1] > 0 and ign_iou[oi].max() >= MATCH_IOU
            if not (small or covers_ignored):
                c["false"] += 1
        c["gt"] += len(scored)
        c["missed"] += len(scored) - len(pairs)
        c["outputs"] += len(pairs)
        for gi, oi in pairs:
            gid, tid = scored[gi]["id"], out[oi][0]
            if gid in last_track_of and last_track_of[gid] != tid:
                c["id_switches"] += 1
            last_track_of[gid] = tid
            pair_frames[(gid, tid)] += 1
            tracked[gid] += 1
        for g in scored:
            seen[g["id"]] += 1

    c["outputs"] += c["false"]
    # IDF1: best one-to-one assignment of true ids to track ids over the whole clip
    gids = sorted({g for g, _ in pair_frames})
    tids = sorted({t for _, t in pair_frames})
    if gids:
        m = np.array([[pair_frames[(g, t)] for t in tids] for g in gids])
        rows, cols = linear_sum_assignment(-m)
        c["idtp"] += int(m[rows, cols].sum())
    c["objects"] += len(seen)
    c["mostly_tracked"] += sum(1 for g, n in seen.items() if tracked[g] >= 0.8 * n)
    return c


def scores(c):
    mota = 1 - (c["missed"] + c["false"] + c["id_switches"]) / max(c["gt"], 1)
    idf1 = 2 * c["idtp"] / max(c["gt"] + c["outputs"], 1)
    return {"true_objects": c["gt"], "missed": c["missed"], "false": c["false"], "id_switches": c["id_switches"],
            "MOTA": round(mota, 3), "IDF1": round(idf1, 3),
            "MT_pct": round(100 * c["mostly_tracked"] / max(c["objects"], 1), 1)}


def evaluate(clips, method, settings):
    total = Counter()
    for clip in clips:
        frames = clip["frames"]
        if method == "detector only":
            outputs = detector_only(frames, settings["high_conf"])
        else:
            outputs, _ = run_tracker(frames, **settings)
        total.update(count(frames, outputs))
    return scores(total)


def print_header(first):
    print(f"{first:<34}{'true obj':>9}{'missed':>8}{'false':>7}{'ID sw':>7}{'MOTA':>7}{'IDF1':>7}{'MT %':>7}")


def print_row(name, s):
    print(f"{name:<34}{s['true_objects']:>9}{s['missed']:>8}{s['false']:>7}{s['id_switches']:>7}"
          f"{s['MOTA']:>7.3f}{s['IDF1']:>7.3f}{s['MT_pct']:>7.1f}")


def main():
    clips = [json.loads(p.read_text()) for p in sorted(CACHE_DIR.glob("*.json"))]
    by_split = {s: [c for c in clips if c["split"] == s] for s in ("train", "val", "test")}
    print(" | ".join(f"{s}: {len(v)} clips" for s, v in by_split.items()))

    # Tune the two settings of the full tracker on the training clips only
    results = []
    for high_conf, max_age in itertools.product(GRID["high_conf"], GRID["max_age"]):
        settings = {"use_kalman": True, "use_low": True, "high_conf": high_conf, "max_age": max_age}
        s = evaluate(by_split["train"], "tracker", settings)
        results.append(((s["MOTA"] + s["IDF1"]) / 2, high_conf, max_age, s))
    results.sort(reverse=True, key=lambda r: r[0])
    print("\nTuning on train clips (best 5 of 16, score = mean of MOTA and IDF1):")
    print_header("high_conf / max_age")
    for score, hc, ma, s in results[:5]:
        print_row(f"{hc} / {ma} frames", s)
    _, best_hc, best_ma, _ = results[0]
    print(f"Chosen: new tracks from boxes with confidence >= {best_hc}, delete after {best_ma} unseen frames")

    variants = [
        ("detector only (new id each frame)", "detector only", {"high_conf": best_hc}),
        ("IoU tracker (no motion model)", "tracker", {"use_kalman": False, "use_low": False,
                                                       "high_conf": best_hc, "max_age": best_ma}),
        ("Kalman (SORT idea)", "tracker", {"use_kalman": True, "use_low": False,
                                           "high_conf": best_hc, "max_age": best_ma}),
        ("Kalman + low-conf round", "tracker", {"use_kalman": True, "use_low": True,
                                                "high_conf": best_hc, "max_age": best_ma}),
    ]
    rows = []
    for split in ("train", "val", "test"):
        print(f"\n{split}:")
        print_header("variant")
        for name, method, settings in variants:
            s = evaluate(by_split[split], method, settings)
            print_row(name, s)
            rows.append({"split": split, "variant": name, **s})

    final = variants[-1][2]
    print("\nTest per clip, final tracker:")
    print_header("clip")
    TRACKS_DIR.mkdir(parents=True, exist_ok=True)
    all_times = []
    for clip in clips:
        outputs, times = run_tracker(clip["frames"], **final)
        all_times += times
        if clip["split"] == "test":
            s = scores(count(clip["frames"], outputs))
            print_row(f"{clip['town']} {clip['weather']}", s)
            rows.append({"split": "test", "variant": f"final, {clip['weather']}", **s})
        tracks = [{"stem": f["stem"], "tracks": [{"id": int(t), "box": [round(float(v), 1) for v in b], "class": c}
                                                 for t, b, c in out]}
                  for f, out in zip(clip["frames"], outputs)]
        (TRACKS_DIR / f"{clip['run']}.json").write_text(json.dumps({**{k: clip[k] for k in
                                                                      ("run", "town", "weather", "split", "dt_s", "ego_id")},
                                                                   "frames": tracks}))
    print(f"\nTracker time per frame (Python, CPU): median {np.median(all_times):.2f} ms, "
          f"p99 {np.percentile(all_times, 99):.2f} ms")

    with OUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {OUT_CSV} and tracks to {TRACKS_DIR}")


if __name__ == "__main__":
    main()