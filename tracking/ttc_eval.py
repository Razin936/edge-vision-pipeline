"""Closing speed and time-to-collision (TTC) from tracks, checked against simulator ground truth.

For every confirmed track in the 10 Hz clips:
  distance      : corrected flat-road formula on the track's box (tracking/distance_correct.py)
  closing speed : minus the slope of a straight line through the track's last N distances (least squares).
                  Small N reacts fast but is noisy, large N is calm but late. N is chosen on the training clips.
  TTC           : distance / closing speed, only if the object comes closer faster than 0.5 m/s (else infinite)
Ground truth: each track is matched to the true object (box overlap >= 0.5). True distance = nearest surface
(depth camera); true closing speed = CARLA velocities (actors.jsonl) relative to our car, projected on our
driving direction (parked cars that belong to the map: speed 0).
Only objects in our driving corridor are scored (lateral offset <= 2 m, distance <= 40 m), as for an AEB.
Warning test like a forward-collision warning: warn when TTC < 2.5 s; false alarm = warning while true TTC > 4 s.

Run after tracking/track_eval.py:  python tracking/ttc_eval.py
Output: docs/ttc_results.csv, docs/images/ttc_example.png
"""

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # draw into files, no window
import matplotlib.pyplot as plt
import numpy as np

from distance_correct import CAM_H, CY, FY, fit, load
from tracker import iou_matrix, match

REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = REPO_ROOT / "tracking" / "runs" / "seq_cache"
TRACKS_DIR = REPO_ROOT / "tracking" / "runs" / "tracks"
SEQ_DIR = REPO_ROOT / "data" / "raw_seq"
OUT_CSV = REPO_ROOT / "docs" / "ttc_results.csv"
OUT_PLOT = REPO_ROOT / "docs" / "images" / "ttc_example.png"

FX, CX = 400.0, 400.0     # camera: focal length and image centre column (pixels)
CORRIDOR_M = 2.0          # lateral offset that counts as "in our path"
MAX_RANGE_M = 40.0
MIN_CLOSING = 0.5         # m/s: slower approach counts as "not approaching" (TTC infinite)
TTC_WARN_S = 2.5          # warning threshold
TTC_SAFE_S = 4.0          # a warning while the true TTC is above this is a false alarm
TTC_EVAL_MAX_S = 6.0      # TTC error is scored for true TTC up to this
WINDOWS = [2, 5, 10, 15]  # frames of history for the closing speed (0.2 to 1.5 s at 10 Hz)
SPLITS = ["train", "val", "test"]


def load_actors(run_name):
    """stem -> {actor id: ground truth} from actors.jsonl."""
    out = {}
    for line in (SEQ_DIR / run_name / "actors.jsonl").read_text().splitlines():
        if line.strip():
            entry = json.loads(line)
            out[entry["stem"]] = {a["id"]: a for a in entry["actors"]}
    return out


def est_distance(box, cls, params):
    below = box[3] - CY
    if below < 3:
        return None
    contact, overhang = params[cls]
    return FY * (CAM_H - contact) / below - overhang


def slope(points):
    """Least-squares slope of distance over time (metres per second)."""
    t = np.array([p[0] for p in points])
    z = np.array([p[1] for p in points])
    t = t - t.mean()
    return float((t * (z - z.mean())).sum() / max((t * t).sum(), 1e-9))


def ttc(z, closing):
    return z / closing if closing > MIN_CLOSING else math.inf


def samples_for_clip(cache, tracks, actors, params, window):
    """One sample per track and frame (with a matched true object and enough history)."""
    dt, ego_id = tracks["dt_s"], tracks["ego_id"]
    history, out = defaultdict(list), []
    for k, (cf, tf) in enumerate(zip(cache["frames"], tracks["frames"])):
        t = k * dt
        acts = actors[cf["stem"]]
        ego = acts[ego_id]
        yaw = math.radians(ego["yaw"])
        forward = np.array([math.cos(yaw), math.sin(yaw)])
        v_ego = np.array(ego["velocity"][:2])
        trs, gts = tf["tracks"], cf["gts"]
        pairs, _, _ = match(iou_matrix([x["box"] for x in trs], [g["box"] for g in gts]), 0.5)
        gt_of = {ti: gts[gi] for ti, gi in pairs}
        for ti, trk in enumerate(trs):
            z = est_distance(trk["box"], trk["class"], params)
            if z is None:
                continue
            h = history[trk["id"]]
            h.append((t, z))
            while h[0][0] < t - (window - 1) * dt - 1e-6:
                h.pop(0)                       # keep only the last `window` frames
            g = gt_of.get(ti)
            if g is None or len(h) < max(2, int(0.7 * window)):
                continue
            closing_est = -slope(h)
            other = acts.get(g["id"])
            v_other = np.array(other["velocity"][:2]) if other else np.zeros(2)
            closing_gt = -float((v_other - v_ego) @ forward)
            z_gt = g["depth_m"]
            out.append({"run": tracks["run"], "split": tracks["split"], "weather": tracks["weather"],
                        "t": round(t, 2), "track_id": trk["id"], "gt_id": g["id"], "class": trk["class"],
                        "z_est": z, "z_gt": z_gt,
                        "x_est": ((trk["box"][0] + trk["box"][2]) / 2 - CX) * z / FX,
                        "x_gt": ((g["box"][0] + g["box"][2]) / 2 - CX) * z_gt / FX,
                        "closing_est": closing_est, "closing_gt": closing_gt,
                        "ttc_est": ttc(z, closing_est), "ttc_gt": ttc(z_gt, closing_gt)})
    return out


def in_corridor(s):
    return abs(s["x_gt"]) <= CORRIDOR_M and s["z_gt"] <= MAX_RANGE_M


def score(samples):
    rel = [s for s in samples if in_corridor(s)]
    app = [s for s in rel if s["closing_gt"] > MIN_CLOSING]
    res = {"corridor_samples": len(rel), "approaching_samples": len(app),
           "approach_objects": len({(s["run"], s["gt_id"]) for s in app}),
           "closing_bias": math.nan, "closing_median_abs": math.nan, "closing_p90_abs": math.nan,
           "ttc_samples": 0, "ttc_median_abs_s": math.nan, "ttc_median_rel_pct": math.nan,
           "critical_samples": 0, "warning_recall_pct": math.nan, "false_alarm_pct": math.nan}
    if app:
        e = np.array([s["closing_est"] - s["closing_gt"] for s in app])
        res.update(closing_bias=round(float(np.median(e)), 2), closing_median_abs=round(float(np.median(np.abs(e))), 2),
                   closing_p90_abs=round(float(np.percentile(np.abs(e), 90)), 2))
        tt = [s for s in app if s["ttc_gt"] <= TTC_EVAL_MAX_S]
        if tt:
            err = np.array([min(s["ttc_est"], 99.0) - s["ttc_gt"] for s in tt])
            res.update(ttc_samples=len(tt), ttc_median_abs_s=round(float(np.median(np.abs(err))), 2),
                       ttc_median_rel_pct=round(float(np.median(np.abs(err) / np.array([s["ttc_gt"] for s in tt]) * 100)), 1))
    warn = lambda s: s["ttc_est"] < TTC_WARN_S and abs(s["x_est"]) <= CORRIDOR_M
    crit = [s for s in rel if s["ttc_gt"] < TTC_WARN_S]
    safe = [s for s in rel if s["ttc_gt"] > TTC_SAFE_S]
    res["critical_samples"] = len(crit)
    if crit:
        res["warning_recall_pct"] = round(100 * sum(warn(s) for s in crit) / len(crit), 1)
    if safe:
        res["false_alarm_pct"] = round(100 * sum(warn(s) for s in safe) / len(safe), 2)
    return res


def print_header(first):
    print(f"{first:<10}{'corridor':>9}{'approach':>9}{'speed |err|':>12}{'p90':>6}{'TTC |err|':>10}{'TTC rel':>8}"
          f"{'critical':>9}{'warn rec':>9}{'false al':>9}")


def print_row(name, r):
    print(f"{name:<10}{r['corridor_samples']:>9}{r['approach_objects']:>9}{r['closing_median_abs']:>10.2f}ms"
          f"{r['closing_p90_abs']:>6.2f}{r['ttc_median_abs_s']:>9.2f}s{r['ttc_median_rel_pct']:>7.1f}%"
          f"{r['critical_samples']:>9}{r['warning_recall_pct']:>8.1f}%{r['false_alarm_pct']:>8.2f}%")


def plot_example(samples, path):
    app = [s for s in samples if s["split"] == "test" and in_corridor(s) and s["closing_gt"] > MIN_CLOSING]
    if not app:
        print("No approaching object in the test clips: no example plot.")
        return None
    key = Counter((s["run"], s["gt_id"]) for s in app).most_common(1)[0][0]
    seq = sorted([s for s in samples if (s["run"], s["gt_id"]) == key], key=lambda s: s["t"])
    t = [s["t"] for s in seq]
    fig, axes = plt.subplots(3, 1, figsize=(7, 7), sharex=True)
    axes[0].plot(t, [s["z_gt"] for s in seq], "k-", label="true")
    axes[0].plot(t, [s["z_est"] for s in seq], "b.", ms=4, label="estimated")
    axes[0].set_ylabel("distance (m)")
    axes[1].plot(t, [s["closing_gt"] for s in seq], "k-")
    axes[1].plot(t, [s["closing_est"] for s in seq], "b.", ms=4)
    axes[1].set_ylabel("closing speed (m/s)")
    axes[2].plot(t, [min(s["ttc_gt"], 10) for s in seq], "k-")
    axes[2].plot(t, [min(s["ttc_est"], 10) for s in seq], "b.", ms=4)
    axes[2].axhline(TTC_WARN_S, color="r", ls="--", lw=1, label=f"warning {TTC_WARN_S} s")
    axes[2].set_ylabel("TTC (s, capped at 10)")
    axes[2].set_xlabel("time in clip (s)")
    axes[0].legend(loc="upper right")
    axes[2].legend(loc="upper right")
    fig.suptitle(f"{seq[0]['run'].split('_', 3)[3]}: {seq[0]['class']} {key[1]}, estimated (blue) vs true (black)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return key


def main():
    rows = load()
    params = fit([r for r in rows if not r["hidden"] and r["split"] == "train"])
    clips = []
    for p in sorted(TRACKS_DIR.glob("*.json")):
        tracks = json.loads(p.read_text())
        cache = json.loads((CACHE_DIR / p.name).read_text())
        clips.append((cache, tracks, load_actors(tracks["run"])))

    samples_by_window = {w: [s for c in clips for s in samples_for_clip(*c, params, w)] for w in WINDOWS}
    out = []
    for split in SPLITS:
        print(f"\n{split}: closing speed from the last N frames (corridor: |offset| <= {CORRIDOR_M} m, <= {MAX_RANGE_M:.0f} m)")
        print_header("N frames")
        for w in WINDOWS:
            r = score([s for s in samples_by_window[w] if s["split"] == split])
            print_row(f"{w} ({w / 10:.1f} s)", r)
            out.append({"split": split, "window_frames": w, **r})

    train_scores = {w: score([s for s in samples_by_window[w] if s["split"] == "train"]) for w in WINDOWS}
    best = min(WINDOWS, key=lambda w: train_scores[w]["ttc_median_rel_pct"]
               if not math.isnan(train_scores[w]["ttc_median_rel_pct"]) else 1e9)
    print(f"\nChosen on train (lowest TTC error): N = {best} frames ({best / 10:.1f} s)")

    chosen = samples_by_window[best]
    print("\nTest per weather, chosen N:")
    print_header("weather")
    for weather in sorted({s["weather"] for s in chosen if s["split"] == "test"}):
        r = score([s for s in chosen if s["split"] == "test" and s["weather"] == weather])
        print_row(weather[:10], r)
        out.append({"split": f"test {weather}", "window_frames": best, **r})

    key = plot_example(chosen, OUT_PLOT)
    with OUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    print(f"\nWrote {OUT_CSV}" + (f" and {OUT_PLOT} (object {key[1]} in {key[0]})" if key else ""))


if __name__ == "__main__":
    main()