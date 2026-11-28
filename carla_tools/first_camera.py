"""First CARLA script: drive a car on autopilot and save front-camera images."""

import queue
from pathlib import Path

import carla

HOST = "localhost"
PORT = 2000
NUM_FRAMES = 100
# Repo root / data / raw / first_run  (data/ is in .gitignore)
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "first_run"


def main():
    # 1. Connect to the CARLA server
    client = carla.Client(HOST, PORT)
    client.set_timeout(20.0)
    world = client.get_world()
    print(f"Connected. Map: {world.get_map().name}")

    original_settings = world.get_settings()
    traffic_manager = client.get_trafficmanager(8000)
    vehicle = None
    camera = None

    try:
        # 2. Synchronous mode: the simulation only advances when we call tick()
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.05  # 0.05 s per step = 20 FPS
        world.apply_settings(settings)
        traffic_manager.set_synchronous_mode(True)

        # 3. Spawn a car at the first spawn point
        blueprints = world.get_blueprint_library()
        vehicle_bp = blueprints.find("vehicle.tesla.model3")
        spawn_point = world.get_map().get_spawn_points()[0]
        vehicle = world.try_spawn_actor(vehicle_bp, spawn_point)
        if vehicle is None:
            raise RuntimeError("Spawn point is occupied, try another index.")

        # 4. Let the Traffic Manager drive the car
        vehicle.set_autopilot(True, traffic_manager.get_port())

        # 5. Attach an RGB camera like a dashcam
        camera_bp = blueprints.find("sensor.camera.rgb")
        camera_bp.set_attribute("image_size_x", "800")
        camera_bp.set_attribute("image_size_y", "600")
        camera_bp.set_attribute("fov", "90")
        camera_mount = carla.Transform(carla.Location(x=1.5, z=1.4))
        camera = world.spawn_actor(camera_bp, camera_mount, attach_to=vehicle)

        # 6. Every new image goes into a queue
        image_queue = queue.Queue()
        camera.listen(image_queue.put)

        # 7. Step the simulation and save one image per step
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        for i in range(NUM_FRAMES):
            frame = world.tick()
            image = image_queue.get(timeout=10.0)
            if image.frame != frame:
                print(f"Warning: image frame {image.frame} != world frame {frame}")
            image.save_to_disk(str(OUT_DIR / f"{i:04d}.png"))
            if i % 10 == 0:
                print(f"Saved frame {i + 1}/{NUM_FRAMES}")

        print(f"Done. Images in: {OUT_DIR}")

    finally:
        # 8. Always clean up, even after an error
        if camera is not None:
            camera.stop()
            camera.destroy()
        if vehicle is not None:
            vehicle.destroy()
        traffic_manager.set_synchronous_mode(False)
        world.apply_settings(original_settings)
        print("Cleaned up, simulator back to normal mode.")


if __name__ == "__main__":
    main()