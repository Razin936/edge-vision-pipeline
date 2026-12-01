"""Draw the tracker output on four moments of a test clip (2 x 2 grid), for the README.

Each box: track id and estimated distance (corrected flat-road formula). Same colour = same track id.
Run after tracking/track_eval.py:  python tracking/draw_tracks.py
Output: docs/images/tracking_sample.jpg
"""

import json
from pathlib import Path

import cv2
import numpy as np

from distance_correct import fit, load
from ttc_eval import est_distance

REPO_ROOT = Path(__file__).resolve().parent.parent
RUN = "run_20261201_205425_Town02_Opt_rain_night"   # test clip with the approach to car 408
FRAMES = [70, 80, 90, 100]                           # 7 to 10 s at 10 Hz
TRACKS = REPO_ROOT / "tracking" / "runs" / "tracks" / f"{RUN}.json"
RGB_DIR = REPO_ROOT / "data" / "raw_seq" / RUN / "rgb"
OUT = REPO_ROOT / "docs" / "images" / "tracking_sample.jpg"


def colour(track_id):
    rng = np.random.default_rng(track_id)            # same id -> same colour in every frame
    return tuple(int(c) for c in rng.integers(80, 256, 3))


def main():
    rows = load()
    params = fit([r for r in rows if not r["hidden"] and r["split"] == "train"])
    clip = json.loads(TRACKS.read_text())
    tiles = []
    for k in FRAMES:
        frame = clip["frames"][k]
        image = cv2.imread(str(RGB_DIR / f"{frame['stem']}.png"))
        for t in frame["tracks"]:
            x1, y1, x2, y2 = (int(round(v)) for v in t["box"])
            z = est_distance(t["box"], t["class"], params)
            label = f"#{t['id']}" + (f" {z:.1f} m" if z is not None else "")
            cv2.rectangle(image, (x1, y1), (x2, y2), colour(t["id"]), 3)
            cv2.putText(image, label, (x1, max(y1 - 6, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(image, label, (x1, max(y1 - 6, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour(t["id"]), 2, cv2.LINE_AA)
        cv2.putText(image, f"t = {k * clip['dt_s']:.1f} s", (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3,
                    cv2.LINE_AA)
        tiles.append(cv2.resize(image, (400, 300), interpolation=cv2.INTER_AREA))
    grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    cv2.imwrite(str(OUT), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()