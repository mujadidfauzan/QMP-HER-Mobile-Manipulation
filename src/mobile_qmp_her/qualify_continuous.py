"""Generate or verify tabletop reaches and furniture detours in the pinned build."""

import argparse
from collections import deque
from dataclasses import asdict, replace
import json
from math import atan2, ceil, degrees, radians
from pathlib import Path
import re

import numpy as np

from mobile_qmp_her.envs.continuous_env import ContinuousNavigationEnv, ObjectReachingEnv, object_goal
from mobile_qmp_her.envs.factory import EnvironmentFactory
from mobile_qmp_her.envs.task_sampler import Scenario
from mobile_qmp_her.envs.thor_controller import ThorController, UNITY_COMMIT, xyz
from mobile_qmp_her.goals import Task, world_to_base
SCENES = {
    "train": (1, 2, 4, 5, 6),
    "validation": (21, 22),
    "test": (24, 26, 30),
}
TABLES = {"CounterTop", "DiningTable", "SideTable"}
FURNITURE = TABLES | {"Chair", "Sofa", "Fridge", "StoveBurner", "Cabinet", "Microwave", "Oven", "ShelvingUnit"}
FURNITURE_NAMES = ("table", "island", "counter", "cabinet", "chair", "fridge", "stove", "oven", "sofa", "shelf")
GRID_SIZE = 0.25


def reset_candidate(env, scenario):
    try:
        return env._reset_scenario(scenario)
    except RuntimeError as error:
        message = str(error)
        if "PhysicsRemoteFPSAgentController.TeleportFull" in message and message.startswith("InvalidOperationException:"):
            return None
        raise
    except ValueError as error:
        if "starts already solved" in str(error) or "outside the object approach band" in str(error):
            return None
        raise


def heading(delta):
    return degrees(atan2(delta[0], delta[1]))


def increments(value, limit):
    count = ceil(round(abs(value) / limit, 6))
    if count:
        return [float(np.clip(value / (count * limit), -1, 1))] * count
    return []


def drive(points, yaw, config):
    actions = []
    for first, second in zip(points, points[1:]):
        delta = second - first
        target_yaw = heading(delta)
        angle = (target_yaw - yaw + 180) % 360 - 180
        actions.extend((0., value) for value in increments(angle, config.yaw_step))
        actions.extend((value, 0.) for value in increments(np.linalg.norm(delta), config.base_step))
        yaw = target_yaw
    return tuple(actions)


def grid_paths(grid, start):
    parents = {start: None}
    queue = deque([start])
    while queue:
        x, z = queue.popleft()
        for neighbor in ((x+1, z), (x-1, z), (x, z+1), (x, z-1)):
            if neighbor in grid and neighbor not in parents:
                parents[neighbor] = (x, z)
                queue.append(neighbor)
    return parents


def scene_sample(env, scene):
    env.controller.reset(scene=scene)
    metadata = env.controller.step("GetReachablePositions", raise_for_failure=True).metadata
    poses = sorted(tuple(xyz(point)) for point in metadata["actionReturn"])
    return np.asarray(poses), metadata["objects"]


def navigation_rollout(env, actions, *, shortcut=False):
    for index, action in enumerate(actions, 1):
        _, _, terminated, truncated, info = env.step(action)
        if not info["action_success"]:
            if shortcut and action[0] and info["collision"]:
                return index, info["action_error"]
            return None
        if terminated or truncated:
            if not shortcut and info["success"]:
                return index, None
            return None
    return None


def reported_collider(error):
    match = re.search(r"collided with[^:]*:\s*['\"]([^'\"]+)", error, flags=re.IGNORECASE)
    return match[1] if match else None


def same_obstacle(expected, error):
    actual = reported_collider(error)
    if not expected or not actual:
        return False
    # Unity may report either overlapping collider on the same oven door.
    expected = expected.casefold().replace("ovendoorbottom.", "ovendoor.")
    actual = actual.casefold().replace("ovendoorbottom.", "ovendoor.")
    return actual == expected


def qualify_navigation(env, scene, rng, count):
    poses, objects = scene_sample(env, scene)
    xz = poses[:, [0, 2]]
    keys = [tuple(np.rint((point - xz[0]) / GRID_SIZE).astype(int)) for point in xz]
    grid = dict(zip(keys, poses))
    obstacles = [obj for obj in objects if obj["objectType"] in FURNITURE]
    centers = np.stack([xyz(obj["axisAlignedBoundingBox"]["center"])[[0, 2]] for obj in obstacles])
    radii = np.stack([xyz(obj["axisAlignedBoundingBox"]["size"])[[0, 2]] / 2 for obj in obstacles])
    scenarios = []
    used = set()
    attempts = 0
    for first in rng.permutation(len(poses)):
        checked_starts = 0
        qualified_starts = 0
        parents = grid_paths(grid, keys[first])
        direct = np.linalg.norm(xz - xz[first], axis=1)
        candidates = np.flatnonzero((direct >= 0.8) & (direct <= 2.7))
        for last in rng.permutation(candidates):
            if keys[last] not in parents or tuple(sorted((first, last))) in used:
                continue
            samples = np.linspace(xz[first], xz[last], 31)[1:-1]
            inside = np.all(np.abs(samples[:, None] - centers) < radii - 0.025, axis=-1).any(axis=0)
            if not inside.any():
                continue
            path = [keys[last]]
            while path[-1] != keys[first]:
                path.append(parents[path[-1]])
            if (len(path) - 1) * GRID_SIZE < direct[last] * 1.17:
                continue
            path.reverse()
            waypoints = [path[0], *(b for a, b, c in zip(path, path[1:], path[2:])
                                     if (a[0] != c[0] and a[1] != c[1])), path[-1]]
            route = [grid[key][[0, 2]] for key in waypoints]
            yaw = heading(route[1] - route[0])
            end_yaw = radians(heading(route[-1] - route[-2]))
            scenario = Scenario(
                f"{scene.lower()}-detour-{len(scenarios) + 1:02d}", Task.NAVIGATION, scene,
                tuple(poses[first]), yaw % 360, (*map(float, xz[last]), end_yaw),
            )
            if checked_starts == 6 or qualified_starts == 2:
                break
            if attempts == 100:
                return scenarios
            checked_starts += 1
            attempts += 1
            if reset_candidate(env, scenario) is None:
                continue
            shortcut = drive([route[0], route[-1]], yaw, env.config)
            blocked = navigation_rollout(env, shortcut, shortcut=True)
            if blocked is None:
                continue
            # Static meshes can report names such as StandardIslandHeight rather than an object ID.
            collider = reported_collider(blocked[1])
            if collider is None or not any(name in collider.lower() for name in FURNITURE_NAMES):
                continue
            env._reset_scenario(scenario)
            reference = drive(route, yaw, env.config)
            arrival = navigation_rollout(env, reference)
            if arrival is not None:
                scenarios.append(replace(scenario, continuous_reference=reference[:arrival[0]],
                                         blocked_reference=shortcut[:blocked[0]], obstacle_collider=collider))
                used.add(tuple(sorted((first, last))))
                qualified_starts += 1
                if len(scenarios) == count:
                    return scenarios
    return scenarios


def reaching_rollout(env, observation, start):
    steps = []
    goal = observation["desired_goal"]
    for _ in range(30):
        delta = goal - observation["achieved_goal"]
        local = world_to_base(delta, radians(start["base_yaw_deg"]))
        wrist = np.zeros(3)
        lift = 0.0
        if np.linalg.norm(local[[0, 2]]) > 0.012:
            if abs(local[1] + 0.06) > 0.012:
                lift = np.clip((local[1] + 0.06) / env.config.height_step, -1, 1)
            else:
                wrist[[0, 2]] = local[[0, 2]] / env.config.wrist_step
        else:
            lift = np.clip(local[1] / env.config.height_step, -1, 1)
        action = tuple(map(float, (*np.clip(wrist, -1, 1), lift)))
        observation, _, done, truncated, info = env.step(action)
        steps.append(action)
        if not info["action_success"] or not stationary(start, info):
            return None
        if done or truncated:
            return tuple(steps) if info["success"] else None
    return None


def stationary(before, after):
    yaw_change = (after["base_yaw_deg"] - before["base_yaw_deg"] + 180) % 360 - 180
    return (abs(yaw_change) <= 1e-3
            and np.allclose(after["base_position"], before["base_position"], rtol=0, atol=1e-4))


def qualify_reaching(env, scene, rng, count):
    poses, objects = scene_sample(env, scene)
    objects_by_id = {obj["objectId"]: obj for obj in objects}
    scenarios = []
    for index in rng.permutation(len(objects)):
        obj = objects[index]
        supports = [parent for parent in (obj.get("parentReceptacles") or [])
                    if parent in objects_by_id and objects_by_id[parent]["objectType"] in TABLES]
        size = xyz(obj["axisAlignedBoundingBox"]["size"])
        if not supports or not obj["pickupable"] or max(size[0], size[2]) > 0.28 or size[1] < 0.04:
            continue
        poses_qualified = 0
        for pose_index in rng.permutation(len(poses)):
            base = poses[pose_index]
            approach = object_goal(obj, base, env.config.hand_radius)
            if approach is None:
                continue
            goal, yaw = approach
            scenario = Scenario(
                f"{scene.lower()}-tabletop-{len(scenarios) + 1:02d}", Task.REACHING, scene,
                tuple(base), yaw, tuple(goal), arm_height=float(rng.choice((0.50, 0.57, 0.64))),
                object_id=obj["objectId"], supports=(supports[0],),
            )
            reset = reset_candidate(env, scenario)
            if reset is not None and np.linalg.norm(reset[0]["achieved_goal"] - goal) >= 0.12:
                reference = reaching_rollout(env, *reset)
                if reference is not None:
                    scenarios.append(replace(scenario, continuous_reference=reference))
                    if len(scenarios) == count:
                        return scenarios
                    poses_qualified += 1
                    if poses_qualified == 2:
                        break
    return scenarios


def generate(path, count, seed):
    splits = {name: [] for name in SCENES}
    for env_class, qualify in ((ContinuousNavigationEnv, qualify_navigation), (ObjectReachingEnv, qualify_reaching)):
        first = f"FloorPlan{SCENES['train'][0]}"
        env = env_class((Scenario("placeholder", env_class.task, first, (0, 0, 0), 0, (0, 0, 0)),))
        try:
            env.controller = ThorController(env.config, first)
            for split, scenes in SCENES.items():
                for number in scenes:
                    scene = f"FloorPlan{number}"
                    rng = np.random.default_rng(np.random.SeedSequence((seed, number, int(env.task is Task.REACHING))))
                    rows = qualify(env, scene, rng, count)
                    splits[split].extend(asdict(row) for row in rows)
                    print(f"{split} {scene} {env.task.value}: {len(rows)}/{count} qualified", flush=True)
                task_scenes = {row["scene"] for row in splits[split] if row["task"] is env.task}
                if len(task_scenes) < 2:
                    raise ValueError(f"{split}: fewer than two qualified {env.task.value} scenes")
        finally:
            env.close()
    data = {"purpose": "continuous-furniture-detours-and-tabletop-reaching", "unity_commit": UNITY_COMMIT,
            "qualification_seed": seed, "splits": splits}
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")


def verify(path):
    contact = json.loads(path.read_text(encoding="utf-8")).get("reach_success") == "target_in_hand_sphere"
    for split in SCENES:
        for task in (Task.NAVIGATION, Task.REACHING):
            env = EnvironmentFactory(task=task.value, manifest=str(path), split=split, continuous=True,
                                     require_object_contact=contact and task is Task.REACHING)(0)
            try:
                for scenario in env.scenarios:
                    observation, start = env.reset(options={"scenario_id": scenario.id})
                    if scenario.source_id:
                        yaw_delta = (start["base_yaw_deg"] - scenario.yaw_degrees + 180) % 360 - 180
                        if abs(yaw_delta) > 0.01 or not np.allclose(
                            start["base_position"], scenario.start, rtol=0, atol=0.005,
                        ):
                            raise ValueError(f"{scenario.id}: base did not spawn at its randomized pose")
                    if scenario.object_spawn_position is not None:
                        obj = env.target(env.controller.last_event.metadata)
                        if scenario.object_reset_position is None or scenario.object_reset_rotation is None:
                            raise ValueError(f"{scenario.id}: missing realized object pose")
                        yaw_delta = (xyz(obj["rotation"]) - scenario.object_reset_rotation + 180) % 360 - 180
                        if not np.allclose(xyz(obj["position"]), scenario.object_reset_position, rtol=0, atol=0.002):
                            raise ValueError(f"{scenario.id}: object did not reproduce its qualified position")
                        if np.max(np.abs(yaw_delta)) > 0.5:
                            raise ValueError(f"{scenario.id}: object did not reproduce its qualified orientation")
                        if not np.allclose(observation["desired_goal"][:3], scenario.goal, rtol=0, atol=0.002):
                            raise ValueError(f"{scenario.id}: object approach goal drifted from its qualified pose")
                    if task is Task.NAVIGATION:
                        blocked = navigation_rollout(env, scenario.blocked_reference, shortcut=True)
                        if blocked is None or not same_obstacle(scenario.obstacle_collider, blocked[1]):
                            detail = blocked[1] if blocked else "no collision detected"
                            raise ValueError(f"{scenario.id}: expected {scenario.obstacle_collider}: {detail}")
                        env.reset(options={"scenario_id": scenario.id})
                    for action in scenario.continuous_reference:
                        _, _, done, truncated, info = env.step(action)
                        if not info["action_success"] or info["collision"]:
                            raise ValueError(f"{scenario.id}: reference action failed: {info['action_error']}")
                        if task is Task.REACHING and not stationary(start, info):
                            raise ValueError(f"{scenario.id}: base moved during reaching")
                        if done or truncated:
                            break
                    if not scenario.continuous_reference or not info["success"]:
                        raise ValueError(f"{scenario.id}: reference did not achieve the goal")
                print(f"{split} {task.value}: {len(env.scenarios)} verified", flush=True)
            finally:
                env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--count", type=int, default=6, help="scenarios per scene and task")
    parser.add_argument("--seed", type=int, default=402)
    args = parser.parse_args()
    if args.verify:
        verify(args.manifest)
    elif args.count > 0 and args.seed >= 0:
        generate(args.manifest, args.count, args.seed)
    else:
        parser.error("--count must be positive and --seed must be nonnegative")


if __name__ == "__main__":
    main()
