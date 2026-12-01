"""Correct the flat-road distance step by step and measure each step (ablation).

Causes measured by tracking/distance_eval.py:
  1. the formula used the centre of the lowest pixel row; the object touches the ground at its lower edge
  2. the lowest point is not on our road plane (pedestrians on 15 cm sidewalks, tyres a few cm up)
  3. the nearest surface is in front of the lowest point (rear overhang: cars about 0.7 m)
Per-class parameters are fitted on the training towns only; validation Town05, test Town02.
At runtime only the class is known (from the detector), not the surface below the object.

Run after tracking/distance_eval.py:  python tracking/distance_correct.py
Output: docs/distance_corrections.csv
"""

import csv
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
ROWS_CSV = REPO_ROOT / "tracking" / "runs" / "distance_rows.csv"
OUT_CSV = REPO_ROOT / "docs" / "distance_corrections.csv"

FY, CY, CAM_H = 400.0, 300.0, 1.4   # same camera in every run (meta.json)
SPLIT_BY_TOWN = {"Town05_Opt": "val", "Town02_Opt": "test"}   # all other towns: train
CLASSES = ["car", "truck", "pedestrian", "cyclist"]
DIST_BINS = ["0-10 m", "10-20 m", "20-30 m", "30-40 m", "40-60 m", "60-80 m"]


def load():
    rows = list(csv.DictReader(ROWS_CSV.open()))
    for r in rows:
        for key in ("gt_m", "z_lowest_m", "overhang_m"):
            r[key] = float(r[key])
        bottom = int(r["bottom_row"])
        r["hidden"] = r["bottom_hidden"] == "True"
        r["split"] = SPLIT_BY_TOWN.get(r["town"], "train")
        r["below_centre"] = bottom + 0.5 - CY   # rows below the horizon, centre of the lowest pixel
        r["below_edge"] = bottom + 1.0 - CY     # ... lower edge of the lowest pixel
    return rows


def fit(train):
    """Per class: median contact height above our road plane, and median overhang (training towns only)."""
    params = {}
    for c in CLASSES:
        g = [r for r in train if r["class"] == c]
        contact = float(np.median([CAM_H - r["below_edge"] * r["z_lowest_m"] / FY for r in g]))
        overhang = float(np.median([r["overhang_m"] for r in g]))
        params[c] = (contact, overhang)
    return params


STEPS = [
    ("0 raw (pixel centre, road plane)", lambda r, p: FY * CAM_H / r["below_centre"]),
    ("1 lower pixel edge", lambda r, p: FY * CAM_H / r["below_edge"]),
    ("2 + contact height per class", lambda r, p: FY * (CAM_H - p[r["class"]][0]) / r["below_edge"]),
    ("3 + overhang per class", lambda r, p: FY * (CAM_H - p[r["class"]][0]) / r["below_edge"] - p[r["class"]][1]),
]


def stats(rows, est_fn, params):
    gt = np.array([r["gt_m"] for r in rows])
    est = np.array([est_fn(r, params) for r in rows])
    err = est - gt
    return {"objects": len(rows),
            "bias_m": round(float(np.median(err)), 2),
            "median_abs_m": round(float(np.median(np.abs(err))), 2),
            "p90_abs_m": round(float(np.percentile(np.abs(err), 90)), 2),
            "median_rel_pct": round(float(np.median(np.abs(err) / gt * 100)), 1),
            "too_far_10pct": round(float(np.mean(est > gt * 1.1) * 100), 1),
            "too_near_10pct": round(float(np.mean(est < gt * 0.9) * 100), 1)}


def print_header(first="step"):
    print(f"{first:<34}{'objects':>8}{'bias m':>8}{'med |err|':>10}{'p90 |err|':>10}{'rel %':>7}"
          f"{'>10% far':>10}{'>10% near':>11}")


def print_row(name, s):
    print(f"{name:<34}{s['objects']:>8}{s['bias_m']:>8.2f}{s['median_abs_m']:>10.2f}{s['p90_abs_m']:>10.2f}"
          f"{s['median_rel_pct']:>7.1f}{s['too_far_10pct']:>9.1f}%{s['too_near_10pct']:>10.1f}%")


def main():
    rows = load()
    visible = [r for r in rows if not r["hidden"]]
    params = fit([r for r in visible if r["split"] == "train"])
    print("Fitted on training towns (bottom visible):")
    for c, (contact, overhang) in params.items():
        print(f"  {c:<11} contact height {contact:.3f} m, overhang {overhang:.2f} m")

    out = []
    for split, town in (("val", "Town05"), ("test", "Town02")):
        subset = [r for r in visible if r["split"] == split]
        print(f"\n{split} ({town}), bottom visible:")
        print_header()
        for name, fn in STEPS:
            s = stats(subset, fn, params)
            print_row(name, s)
            out.append({"table": "ablation", "split": split, "group": name, **s})

    final_name, final = STEPS[-1]
    test = [r for r in visible if r["split"] == "test"]
    print(f"\nTest (Town02), final step, per class:")
    print_header("class")
    for c in CLASSES:
        s = stats([r for r in test if r["class"] == c], final, params)
        print_row(c, s)
        out.append({"table": "test_class", "split": "test", "group": c, **s})

    print(f"\nTest (Town02), final step, per true distance:")
    print_header("distance")
    for b in DIST_BINS:
        g = [r for r in test if r["dist_bin"] == b]
        if g:
            s = stats(g, final, params)
            print_row(b, s)
            out.append({"table": "test_distance", "split": "test", "group": b, **s})

    hidden = [r for r in rows if r["hidden"] and r["split"] == "test"]
    if hidden:
        print(f"\nTest (Town02), bottom HIDDEN by another road user (not corrected):")
        print_header()
        s = stats(hidden, final, params)
        print_row(final_name, s)
        out.append({"table": "test_hidden", "split": "test", "group": final_name, **s})

    with OUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    print(f"\nWrote {OUT_CSV}")


if __name__ == "__main__":
    main()