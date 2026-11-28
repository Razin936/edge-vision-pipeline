"""Spawn and remove background traffic (vehicles and pedestrians) in CARLA."""

import random

import carla


def spawn_vehicles(client, world, traffic_manager, count, exclude_index=None, seed=None):
    """Spawn up to `count` random vehicles on autopilot. Returns their actor ids."""
    rng = random.Random(seed)
    blueprints = list(world.get_blueprint_library().filter("vehicle.*"))
    spawn_points = world.get_map().get_spawn_points()
    if exclude_index is not None:
        spawn_points = [p for i, p in enumerate(spawn_points) if i != exclude_index]
    rng.shuffle(spawn_points)

    batch = []
    for transform in spawn_points[:count]:
        bp = rng.choice(blueprints)
        if bp.has_attribute("color"):
            bp.set_attribute("color", rng.choice(bp.get_attribute("color").recommended_values))
        bp.set_attribute("role_name", "autopilot")
        batch.append(
            carla.command.SpawnActor(bp, transform).then(
                carla.command.SetAutopilot(carla.command.FutureActor, True, traffic_manager.get_port())
            )
        )
    results = client.apply_batch_sync(batch, True)
    return [r.actor_id for r in results if not r.error]


def spawn_walkers(client, world, count, seed=None):
    """Spawn up to `count` pedestrians that walk to random places. Returns (walker ids, controller ids)."""
    rng = random.Random(seed)
    library = world.get_blueprint_library()
    walker_bps = list(library.filter("walker.pedestrian.*"))
    controller_bp = library.find("controller.ai.walker")

    # 1. Pedestrians at random points on the sidewalks
    batch = []
    for _ in range(count):
        location = world.get_random_location_from_navigation()
        if location is None:
            continue
        bp = rng.choice(walker_bps)
        if bp.has_attribute("is_invincible"):
            bp.set_attribute("is_invincible", "false")
        batch.append(carla.command.SpawnActor(bp, carla.Transform(location)))
    walker_ids = [r.actor_id for r in client.apply_batch_sync(batch, True) if not r.error]

    # 2. One AI controller ("brain") per pedestrian
    batch = [carla.command.SpawnActor(controller_bp, carla.Transform(), wid) for wid in walker_ids]
    controller_ids = [r.actor_id for r in client.apply_batch_sync(batch, True) if not r.error]
    world.tick()

    # 3. Start walking to random targets at 1 to 2 m/s
    for controller in world.get_actors(controller_ids):
        controller.start()
        controller.go_to_location(world.get_random_location_from_navigation())
        controller.set_max_speed(1.0 + rng.random())
    return walker_ids, controller_ids


def destroy_traffic(client, world, vehicle_ids, walker_ids, controller_ids):
    """Remove everything spawned by this module."""
    for controller in world.get_actors(list(controller_ids)):
        controller.stop()
    ids = list(vehicle_ids) + list(controller_ids) + list(walker_ids)
    client.apply_batch([carla.command.DestroyActor(i) for i in ids])