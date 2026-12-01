"""Record synchronized RGB, depth, semantic and instance segmentation images from CARLA.

Example:
    python carla_tools/record_dataset.py --town Town03_Opt --weather rain_night --samples 100
    python carla_tools/record_dataset.py --town Town02_Opt --out data/raw_tl   (other output folder)
    python carla_tools/record_dataset.py --force-tl-state Yellow                (all lights frozen yellow)
    python carla_tools/record_dataset.py --every-ticks 2 --no-previews          (continuous 10 Hz sequence)
"""

import argparse
import json
import math
import queue
import random
from datetime import datetime
from pathlib import Path

import carla
from traffic import destroy_traffic, spawn_vehicles, spawn_walkers

# ---------- Fixed settings ----------
HOST = "localhost"
PORT = 2000
TM_PORT = 8000

IMAGE_W, IMAGE_H, FOV = 800, 600, 90
CAMERA_MOUNT = carla.Transform(carla.Location(x=1.5, z=1.4))
FIXED_DELTA = 0.05      # seconds per simulation step (20 FPS)
WARMUP_TICKS = 40       # let the car start driving before recording
MIN_DISTANCE = 4.0      # metres the car must move between two saved frames (no near-duplicates)
STEPS_PER_SAMPLE = 60   # safety stop: at most 60 steps (3 s) per requested sample on average
SAVE_PREVIEWS = True    # extra human-viewable versions of depth and semantic images
PEDESTRIAN_CROSS = 0.2  # share of pedestrians that also cross roads (not only at crossings)

SENSORS = {
    "rgb": "sensor.camera.rgb",
    "depth": "sensor.camera.depth",
    "semantic": "sensor.camera.semantic_segmentation",
    "instance": "sensor.camera.instance_segmentation",
}

WEATHER_PRESETS = {
    "clear_noon": carla.WeatherParameters.ClearNoon,
    "cloudy_noon": carla.WeatherParameters.CloudyNoon,
    "wet_noon": carla.WeatherParameters.WetNoon,
    "rain_noon": carla.WeatherParameters.HardRainNoon,
    "clear_sunset": carla.WeatherParameters.ClearSunset,
    "clear_night": carla.WeatherParameters.ClearNight,
    "rain_night": carla.WeatherParameters.HardRainNight,
    "fog": carla.WeatherParameters(cloudiness=70.0, fog_density=50.0, fog_distance=5.0,
                                   fog_falloff=1.0, wetness=20.0, sun_altitude_angle=40.0),
}

REPO_ROOT = Path(__file__).resolve().parent.parent


def parse_args():
    parser = argparse.ArgumentParser(description="Record a CARLA dataset run.")
    parser.add_argument("--town", default=None, help="map to load, e.g. Town03_Opt (default: keep current map)")
    parser.add_argument("--weather", default="clear_noon", choices=sorted(WEATHER_PRESETS))
    parser.add_argument("--samples", type=int, default=100, help="number of frames to save")
    parser.add_argument("--vehicles", type=int, default=40, help="background vehicles")
    parser.add_argument("--walkers", type=int, default=60, help="pedestrians")
    parser.add_argument("--seed", type=int, default=42, help="random seed for spawn points and traffic")
    parser.add_argument("--spawn", type=int, default=None, help="ego spawn point index (default: random from seed)")
    parser.add_argument("--out", default="data/raw", help="output folder, relative to the repo (default: data/raw)")
    parser.add_argument("--force-tl-state", default=None, choices=["Red", "Yellow", "Green"],
                        help="freeze all traffic lights in this state (rare-class collection); cars then ignore lights")
    parser.add_argument("--every-ticks", type=int, default=0,
                        help="save every N simulation ticks, also when standing (continuous sequence, "
                             "2 = 10 Hz); default 0 = save every 4 m driven")
    parser.add_argument("--no-previews", action="store_true", help="do not save depth_vis/semantic_vis (less disk)")
    return parser.parse_args()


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


def traffic_light_heads(lights):
    """8 world-space corners (metres) of every lamp head of every traffic light in the map."""
    heads = []
    for light in lights:
        for index, box in enumerate(light.get_light_boxes()):
            corners = [[v.x, v.y, v.z] for v in box.get_world_vertices(carla.Transform())]
            heads.append({"actor_id": light.id, "head": index, "corners": corners})
    return heads


def traffic_light_actors(lights):
    """Static facts per traffic light, used later to tell front-facing from back/side.

    stop_waypoints: where cars wait for this light, as [x, y, yaw]. The yaw is the
    driving direction there; the lamps face the opposite way, towards those cars.
    """
    info = {}
    for light in lights:
        t = light.get_transform()
        stops = [[round(w.transform.location.x, 2), round(w.transform.location.y, 2),
                  round(w.transform.rotation.yaw, 1)] for w in light.get_stop_waypoints()]
        info[str(light.id)] = {
            "location": [round(t.location.x, 2), round(t.location.y, 2), round(t.location.z, 2)],
            "yaw": round(t.rotation.yaw, 1),
            "head_yaws": [round(b.rotation.yaw, 1) for b in light.get_light_boxes()],
            "stop_waypoints": stops,
        }
    return info


def actor_states(world):
    """Ground truth of every vehicle (including our car) and pedestrian in this frame.
    World coordinates (CARLA axes, metres), velocity in m/s, box extent = half size in metres."""
    states = []
    for kind, pattern in (("vehicle", "vehicle.*"), ("walker", "walker.pedestrian.*")):
        for actor in world.get_actors().filter(pattern):
            t, v = actor.get_transform(), actor.get_velocity()
            box = actor.bounding_box
            states.append({
                "id": actor.id, "kind": kind, "type": actor.type_id,
                "location": [round(t.location.x, 3), round(t.location.y, 3), round(t.location.z, 3)],
                "yaw": round(t.rotation.yaw, 2), "pitch": round(t.rotation.pitch, 2),
                "velocity": [round(v.x, 3), round(v.y, 3), round(v.z, 3)],
                "extent": [round(box.extent.x, 3), round(box.extent.y, 3), round(box.extent.z, 3)],
                "box_center": [round(box.location.x, 3), round(box.location.y, 3), round(box.location.z, 3)],
            })
    return states


def spawn_ego(world, blueprints, rng, spawn_index):
    """Spawn our car at the given spawn point, or at a random free one."""
    spawn_points = world.get_map().get_spawn_points()
    order = [spawn_index] if spawn_index is not None else rng.sample(range(len(spawn_points)), len(spawn_points))
    bp = blueprints.find("vehicle.tesla.model3")
    for index in order:
        vehicle = world.try_spawn_actor(bp, spawn_points[index])
        if vehicle is not None:
            return vehicle, index
    raise RuntimeError("Could not spawn the ego vehicle.")


def main():
    args = parse_args()
    rng = random.Random(args.seed)
    max_steps = max(5000, args.samples * STEPS_PER_SAMPLE)
    save_previews = SAVE_PREVIEWS and not args.no_previews

    client = carla.Client(HOST, PORT)
    client.set_timeout(120.0)   # loading a new map can take a while
    world = client.get_world()
    if args.town and not world.get_map().name.endswith(args.town):
        print(f"Loading {args.town} ...")
        world = client.load_world(args.town)
    client.set_timeout(20.0)

    town = world.get_map().name.split("/")[-1]
    world.set_weather(WEATHER_PRESETS[args.weather])
    original_settings = world.get_settings()
    traffic_manager = client.get_trafficmanager(TM_PORT)

    # Output folder, e.g. data/raw/run_20261128_233500_Town03_Opt_rain_night/
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = REPO_ROOT / args.out / f"run_{stamp}_{town}_{args.weather}"
    folders = list(SENSORS) + (["depth_vis", "semantic_vis"] if save_previews else [])
    for name in folders:
        (run_dir / name).mkdir(parents=True, exist_ok=True)

    actors = []   # everything we spawn, destroyed at the end
    cameras = []
    vehicle_ids, walker_ids, controller_ids = [], [], []
    lights_frozen = False   # set when --force-tl-state froze the lights; undone at the end

    try:
        # Synchronous mode for simulator and Traffic Manager
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = FIXED_DELTA
        world.apply_settings(settings)
        traffic_manager.set_synchronous_mode(True)
        traffic_manager.set_random_device_seed(args.seed)
        world.set_pedestrians_cross_factor(PEDESTRIAN_CROSS)

        # Ego vehicle on autopilot
        blueprints = world.get_blueprint_library()
        vehicle, spawn_index = spawn_ego(world, blueprints, rng, args.spawn)
        actors.append(vehicle)
        vehicle.set_autopilot(True, traffic_manager.get_port())

        # Background traffic: other vehicles and pedestrians
        vehicle_ids = spawn_vehicles(client, world, traffic_manager, args.vehicles,
                                     exclude_index=spawn_index, seed=args.seed)
        walker_ids, controller_ids = spawn_walkers(client, world, args.walkers, seed=args.seed)
        # Let the Traffic Manager switch vehicle lights on at night, in rain and fog
        for car in [vehicle] + list(world.get_actors(vehicle_ids)):
            traffic_manager.update_vehicle_lights(car, True)
        print(f"{town} | {args.weather} | spawn {spawn_index} | "
              f"{len(vehicle_ids)} vehicles, {len(walker_ids)} pedestrians")

        # Traffic lights do not move: save their lamp head boxes and facing facts once per run
        lights = list(world.get_actors().filter("traffic.traffic_light"))
        heads = traffic_light_heads(lights)
        (run_dir / "traffic_lights.json").write_text(json.dumps(heads))
        (run_dir / "traffic_light_actors.json").write_text(json.dumps(traffic_light_actors(lights)))
        print(f"Traffic lights in map: {len(lights)} ({len(heads)} lamp heads)")

        if args.force_tl_state:
            # Rare-class collection: every light shows the same state for the whole run.
            # Cars must ignore lights, otherwise traffic would wait for ever at red or yellow.
            # The real states are still recorded in tl_states.jsonl, so labels stay ground truth.
            forced_state = getattr(carla.TrafficLightState, args.force_tl_state)
            for light in lights:
                light.set_state(forced_state)
            world.freeze_all_traffic_lights(True)
            lights_frozen = True
            for car in [vehicle] + list(world.get_actors(vehicle_ids)):
                traffic_manager.ignore_lights_percentage(car, 100.0)
            print(f"All traffic lights frozen at {args.force_tl_state}; cars ignore lights")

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

        mode = f"every {args.every_ticks} ticks ({1 / (FIXED_DELTA * args.every_ticks):.0f} Hz)" \
            if args.every_ticks > 0 else f"every {MIN_DISTANCE:.0f} m driven"
        print(f"Recording {args.samples} samples, {mode}, to {run_dir}")
        poses = []           # camera pose of every saved frame
        tl_states = []       # state of every traffic light in every saved frame
        actor_log = []       # ground truth of every vehicle and pedestrian in every saved frame
        last_location = None # where the car was at the last saved frame
        distance_total = 0.0 # metres driven between saved frames
        saved = 0
        step = 0
        while saved < args.samples and step < max_steps:
            frame = world.tick()
            step += 1
            # Always read all four queues, so they never fill up
            data = {name: get_frame(q, frame) for name, q in queues.items()}
            if step <= WARMUP_TICKS:
                continue

            location = vehicle.get_location()
            if args.every_ticks > 0:
                # Continuous sequence: fixed time step, also while standing
                if (step - WARMUP_TICKS) % args.every_ticks != 0:
                    continue
                if last_location is not None:
                    distance_total += location.distance(last_location)
            else:
                # Save only when the car has moved far enough since the last saved frame
                if last_location is not None:
                    moved = location.distance(last_location)
                    if moved < MIN_DISTANCE:
                        continue
                    distance_total += moved
            last_location = location

            stem = f"{saved:06d}"
            data["rgb"].save_to_disk(str(run_dir / "rgb" / f"{stem}.png"))
            data["depth"].save_to_disk(str(run_dir / "depth" / f"{stem}.png"), carla.ColorConverter.Raw)
            data["semantic"].save_to_disk(str(run_dir / "semantic" / f"{stem}.png"), carla.ColorConverter.Raw)
            data["instance"].save_to_disk(str(run_dir / "instance" / f"{stem}.png"))
            if save_previews:
                data["depth"].save_to_disk(str(run_dir / "depth_vis" / f"{stem}.png"),
                                           carla.ColorConverter.LogarithmicDepth)
                data["semantic"].save_to_disk(str(run_dir / "semantic_vis" / f"{stem}.png"),
                                              carla.ColorConverter.CityScapesPalette)

            # Where was the camera exactly when this image was taken?
            world_to_camera = [list(row) for row in data["rgb"].transform.get_inverse_matrix()]
            poses.append({"stem": stem, "frame": frame, "world_to_camera": world_to_camera})

            # Ground-truth light states of this same simulation frame (Red, Yellow, Green, Off, Unknown)
            states = {str(light.id): str(light.get_state()) for light in lights}
            tl_states.append({"stem": stem, "frame": frame, "states": states})

            # Ground truth of all road users in this frame (for tracking, speed and time-to-collision)
            actor_log.append({"stem": stem, "frame": frame, "actors": actor_states(world)})

            saved += 1
            if saved % 10 == 0:
                print(f"Saved {saved}/{args.samples} (step {step}, {distance_total:.0f} m driven)")

        if saved < args.samples:
            print(f"Stopped at {max_steps} steps: only {saved} samples saved.")

        (run_dir / "poses.jsonl").write_text("\n".join(json.dumps(p) for p in poses) + "\n")
        (run_dir / "tl_states.jsonl").write_text("\n".join(json.dumps(s) for s in tl_states) + "\n")
        (run_dir / "actors.jsonl").write_text("\n".join(json.dumps(a) for a in actor_log) + "\n")

        # Metadata: everything needed to understand and reproduce this run
        meta = {
            "created": datetime.now().isoformat(timespec="seconds"),
            "carla_server_version": client.get_server_version(),
            "carla_client_version": client.get_client_version(),
            "town": town,
            "weather_preset": args.weather,
            "weather": weather_to_dict(world.get_weather()),
            "fixed_delta_seconds": FIXED_DELTA,
            "warmup_ticks": WARMUP_TICKS,
            "min_distance_m": MIN_DISTANCE,
            "every_ticks": args.every_ticks,
            "distance_driven_m": round(distance_total, 1),
            "num_samples": saved,
            "steps": step,
            "vehicle": "vehicle.tesla.model3",
            "ego_id": vehicle.id,
            "spawn_index": spawn_index,
            "seed": args.seed,
            "num_vehicles": len(vehicle_ids),
            "num_walkers": len(walker_ids),
            "pedestrian_cross_factor": PEDESTRIAN_CROSS,
            "forced_tl_state": args.force_tl_state,
            "previews_saved": save_previews,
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
                "traffic_light_actors.json": "per light actor id: location, yaw, head box yaws, "
                                             "stop waypoints [x, y, driving yaw]",
                "tl_states.jsonl": "one line per frame: state of every light actor id "
                                   "(Red, Yellow, Green, Off, Unknown)",
                "actors.jsonl": "one line per frame: every vehicle (incl. ego, see ego_id) and pedestrian: "
                                "id, kind, type, world location, yaw, pitch, velocity m/s, "
                                "box extent (half size) and box centre offset, metres",
            },
        }
        (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        print(f"Done. {saved} samples, {distance_total:.0f} m driven, meta.json in {run_dir}")

    finally:
        destroy_traffic(client, world, vehicle_ids, walker_ids, controller_ids)
        for camera in cameras:
            camera.stop()
        for actor in reversed(actors):
            actor.destroy()
        if lights_frozen:
            world.freeze_all_traffic_lights(False)
            world.reset_all_traffic_lights()   # back to the normal light cycle
        traffic_manager.set_synchronous_mode(False)
        world.apply_settings(original_settings)
        print("Cleaned up, simulator back to normal mode.")


if __name__ == "__main__":
    main()