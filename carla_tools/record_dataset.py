"""Record synchronized RGB, depth, semantic and instance segmentation images from CARLA."""

import json
import math
import queue
from datetime import datetime
from pathlib import Path

import carla
from traffic import destroy_traffic, spawn_vehicles, spawn_walkers

# ---------- Settings ----------
HOST = "localhost"
PORT = 2000
TM_PORT = 8000

IMAGE_W, IMAGE_H, FOV = 800, 600, 90
CAMERA_MOUNT = carla.Transform(carla.Location(x=1.5, z=1.4))
FIXED_DELTA = 0.05     # seconds per simulation step (20 FPS)
WARMUP_TICKS = 40      # let the car start driving before recording
SAVE_EVERY = 5         # save every 5th step (0.25 s apart), avoids near-identical frames
NUM_SAMPLES = 100      # saved frames per run
SPAWN_INDEX = 0
SAVE_PREVIEWS = True   # extra human-viewable versions of depth and semantic images
NUM_VEHICLES = 40      # background cars, trucks and bikes
NUM_WALKERS = 30       # pedestrians
MIN_SPEED = 0.5        # m/s, skip frames while our car is (almost) standing still
MAX_STEPS = 5000       # safety stop if the car gets stuck
SEED = 42              # same seed = same traffic layout = reproducible run

SENSORS = {
    "rgb": "sensor.camera.rgb",
    "depth": "sensor.camera.depth",
    "semantic": "sensor.camera.semantic_segmentation",
    "instance": "sensor.camera.instance_segmentation",
}

REPO_ROOT = Path(__file__).resolve().parent.parent


def intrinsics(width, height, fov_deg):
    """Pinhole camera parameters of a CARLA camera (focal length and image centre in pixels)."""
    fx = width / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    return {"fx": fx, "fy": fx, "cx": width / 2.0, "cy": height / 2.0}


def weather_to_dict(weather):
    names = ["cloudiness", "precipitation", "precipitation_deposits", "wind_intensity",
             "sun_azimuth_angle", "sun_altitude_angle", "fog_density", "fog_distance", "wetness"]
    return {n: round(getattr(weather, n), 2) for n in names}


def get_frame(sensor_queue, frame, timeout=10.0):
    """Take data from a sensor queue until we get the image that belongs to this world frame."""
    while True:
        data = sensor_queue.get(timeout=timeout)
        if data.frame == frame:
            return data


def traffic_light_heads(world):
    """8 world-space corners (metres) of every lamp head of every traffic light in the map."""
    heads = []
    for light in world.get_actors().filter("traffic.traffic_light"):
        for index, box in enumerate(light.get_light_boxes()):
            corners = [[v.x, v.y, v.z] for v in box.get_world_vertices(carla.Transform())]
            heads.append({"actor_id": light.id, "head": index, "corners": corners})
    return heads


def main():
    client = carla.Client(HOST, PORT)
    client.set_timeout(20.0)
    world = client.get_world()
    original_settings = world.get_settings()
    traffic_manager = client.get_trafficmanager(TM_PORT)

    # Output folder for this run, e.g. data/raw/run_20261128_173500/
    run_dir = REPO_ROOT / "data" / "raw" / datetime.now().strftime("run_%Y%m%d_%H%M%S")
    folders = list(SENSORS) + (["depth_vis", "semantic_vis"] if SAVE_PREVIEWS else [])
    for name in folders:
        (run_dir / name).mkdir(parents=True, exist_ok=True)

    actors = []   # everything we spawn, destroyed at the end
    cameras = []
    vehicle_ids, walker_ids, controller_ids = [], [], []

    try:
        # Synchronous mode for simulator and Traffic Manager
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = FIXED_DELTA
        world.apply_settings(settings)
        traffic_manager.set_synchronous_mode(True)

        # Ego vehicle on autopilot
        blueprints = world.get_blueprint_library()
        spawn_point = world.get_map().get_spawn_points()[SPAWN_INDEX]
        vehicle = world.try_spawn_actor(blueprints.find("vehicle.tesla.model3"), spawn_point)
        if vehicle is None:
            raise RuntimeError("Spawn point occupied. Change SPAWN_INDEX.")
        actors.append(vehicle)
        vehicle.set_autopilot(True, traffic_manager.get_port())

        # Background traffic: other vehicles and pedestrians
        traffic_manager.set_random_device_seed(SEED)
        vehicle_ids = spawn_vehicles(client, world, traffic_manager, NUM_VEHICLES,
                                     exclude_index=SPAWN_INDEX, seed=SEED)
        walker_ids, controller_ids = spawn_walkers(client, world, NUM_WALKERS, seed=SEED)
        print(f"Traffic: {len(vehicle_ids)} vehicles, {len(walker_ids)} pedestrians")

        # Traffic light lamp heads do not move: save their 3D boxes once per run
        heads = traffic_light_heads(world)
        (run_dir / "traffic_lights.json").write_text(json.dumps(heads))
        print(f"Traffic light heads in map: {len(heads)}")

        # Four cameras with identical size, FOV and position, so their pixels line up
        queues = {}
        for name, blueprint_id in SENSORS.items():
            bp = blueprints.find(blueprint_id)
            bp.set_attribute("image_size_x", str(IMAGE_W))
            bp.set_attribute("image_size_y", str(IMAGE_H))
            bp.set_attribute("fov", str(FOV))
            camera = world.spawn_actor(bp, CAMERA_MOUNT, attach_to=vehicle)
            actors.append(camera)
            cameras.append(camera)
            queues[name] = queue.Queue()
            camera.listen(queues[name].put)

        print(f"Recording {NUM_SAMPLES} samples to {run_dir}")
        poses = []   # camera pose of every saved frame
        saved = 0
        step = 0
        while saved < NUM_SAMPLES and step < MAX_STEPS:
            frame = world.tick()
            step += 1
            # Always read all four queues, so they never fill up
            data = {name: get_frame(q, frame) for name, q in queues.items()}
            if step <= WARMUP_TICKS or step % SAVE_EVERY != 0:
                continue
            if vehicle.get_velocity().length() < MIN_SPEED:
                continue   # car is standing (red light, traffic jam): frames would be duplicates

            stem = f"{saved:06d}"
            data["rgb"].save_to_disk(str(run_dir / "rgb" / f"{stem}.png"))
            data["depth"].save_to_disk(str(run_dir / "depth" / f"{stem}.png"), carla.ColorConverter.Raw)
            data["semantic"].save_to_disk(str(run_dir / "semantic" / f"{stem}.png"), carla.ColorConverter.Raw)
            data["instance"].save_to_disk(str(run_dir / "instance" / f"{stem}.png"))
            if SAVE_PREVIEWS:
                data["depth"].save_to_disk(str(run_dir / "depth_vis" / f"{stem}.png"),
                                           carla.ColorConverter.LogarithmicDepth)
                data["semantic"].save_to_disk(str(run_dir / "semantic_vis" / f"{stem}.png"),
                                              carla.ColorConverter.CityScapesPalette)

            # Where was the camera exactly when this image was taken?
            world_to_camera = [list(row) for row in data["rgb"].transform.get_inverse_matrix()]
            poses.append({"stem": stem, "frame": frame, "world_to_camera": world_to_camera})

            saved += 1
            if saved % 10 == 0:
                print(f"Saved {saved}/{NUM_SAMPLES} (step {step})")

        if saved < NUM_SAMPLES:
            print(f"Stopped at MAX_STEPS: only {saved} samples saved.")

        (run_dir / "poses.jsonl").write_text("\n".join(json.dumps(p) for p in poses) + "\n")

        # Metadata: everything needed to understand and reproduce this run
        meta = {
            "created": datetime.now().isoformat(timespec="seconds"),
            "carla_server_version": client.get_server_version(),
            "carla_client_version": client.get_client_version(),
            "map": world.get_map().name,
            "weather": weather_to_dict(world.get_weather()),
            "fixed_delta_seconds": FIXED_DELTA,
            "warmup_ticks": WARMUP_TICKS,
            "save_every": SAVE_EVERY,
            "num_samples": saved,
            "vehicle": "vehicle.tesla.model3",
            "spawn_index": SPAWN_INDEX,
            "seed": SEED,
            "num_vehicles": len(vehicle_ids),
            "num_walkers": len(walker_ids),
            "min_speed_mps": MIN_SPEED,
            "camera": {
                "width": IMAGE_W, "height": IMAGE_H, "fov_deg": FOV,
                "mount_m": {"x": 1.5, "y": 0.0, "z": 1.4},
                "intrinsics": intrinsics(IMAGE_W, IMAGE_H, FOV),
            },
            "sensors": SENSORS,
            "encodings": {
                "depth": "raw RGB: depth_m = 1000 * (R + G*256 + B*65536) / (256**3 - 1)",
                "semantic": "raw: class id in red channel",
                "instance": "red = class id, green and blue = object id",
                "poses.jsonl": "one line per frame: 4x4 world_to_camera matrix, CARLA axes "
                               "(x forward, y right, z up), metres",
                "traffic_lights.json": "8 world corners (metres) per traffic light lamp head",
            },
        }
        (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        print(f"Done. {saved} samples and meta.json in {run_dir}")

    finally:
        destroy_traffic(client, world, vehicle_ids, walker_ids, controller_ids)
        for camera in cameras:
            camera.stop()
        for actor in reversed(actors):
            actor.destroy()
        traffic_manager.set_synchronous_mode(False)
        world.apply_settings(original_settings)
        print("Cleaned up, simulator back to normal mode.")


if __name__ == "__main__":
    main()