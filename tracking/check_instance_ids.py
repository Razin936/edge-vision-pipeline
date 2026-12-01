"""Do the object ids in the instance images equal the CARLA actor ids saved in actors.jsonl?

CARLA stores the object id with the low byte in green and the high byte in blue:
actor id = green + 256 * blue. (Earlier scripts combine them as green * 256 + blue, which is also
unique per object, so their results are unaffected; only the link to actor ids needs this order.)
Run: python tracking/check_instance_ids.py <run folder>
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROAD_USER_TAGS = [12, 13, 14, 15, 16, 18, 19]   # pedestrian, rider, car, truck, bus, motorcycle, bicycle

run = Path(sys.argv[1])
frames = [json.loads(line) for line in (run / "actors.jsonl").read_text().splitlines() if line.strip()]
for entry in frames[::10]:
    instance = cv2.imread(str(run / "instance" / f"{entry['stem']}.png"), cv2.IMREAD_COLOR)
    tag = instance[:, :, 2]
    actor_id = instance[:, :, 1].astype(np.int32) + 256 * instance[:, :, 0].astype(np.int32)
    ids_image = set(np.unique(actor_id[np.isin(tag, ROAD_USER_TAGS) & (actor_id > 0)]).tolist())
    ids_actors = {a["id"] for a in entry["actors"]}
    not_actors = sorted(ids_image - ids_actors)
    print(f"frame {entry['stem']}: {len(ids_image)} road-user ids in image, "
          f"{len(ids_image & ids_actors)} of them are actor ids | not actors: {not_actors}")