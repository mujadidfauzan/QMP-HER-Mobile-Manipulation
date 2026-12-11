"""Build seeded, Unity-qualified training pose variants from the continuous fixtures."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np

from mobile_qmp_her.envs.factory import EnvironmentFactory
from mobile_qmp_her.envs.thor_controller import position, xyz
from mobile_qmp_her.goals import Task
from mobile_qmp_her.qualify_continuous import (
    drive, heading, increments, navigation_rollout, reaching_rollout, reset_candidate, same_obstacle,
)

START_XZ = 0.06
GOAL_XZ = 0.08
BASE_YAW = 12.0
GOAL_YAW = 12.0
OBJECT_XZ = 0.08
OBJECT_YAW = 35.0
ARM_HEIGHT = 0.035


def varied_pose(values, span, rng):
    result = np.asarray(values, dtype=np.float64).copy()
    result[[0, 2]] += rng.uniform(-span, span, 2)
    return tuple(result)


def detour_waypoints(anchor, config):
    point = np.asarray(anchor.start)[[0, 2]].copy()
    yaw = anchor.yaw_degrees
    waypoints = [point.copy()]
    moved = False
    for forward, turn in anchor.continuous_reference:
        if turn and moved:
            waypoints.append(point.copy())
            moved = False
        yaw += turn * config.yaw_step
        if forward:
            angle = np.deg2rad(yaw)
            point += forward * config.base_step * np.array([np.sin(angle), np.cos(angle)])
            moved = True
    waypoints.append(np.asarray(anchor.goal[:2]))
    return waypoints


def qualify_detour(env, candidate, anchor, rng):
    goal_xz = np.asarray(anchor.goal[:2]) + rng.uniform(-GOAL_XZ, GOAL_XZ, 2)
    goal_yaw = float(np.rad2deg(anchor.goal[2]) + rng.uniform(-GOAL_YAW, GOAL_YAW))
    candidate = replace(candidate, goal=(*map(float, goal_xz), float(np.deg2rad(goal_yaw % 360))))
    if reset_candidate(env, candidate) is None:
        return None
    goal_pose = env.controller.step(
        "TeleportFull", position=position((goal_xz[0], candidate.start[1], goal_xz[1])),
        rotation=position((0, goal_yaw % 360, 0)), horizon=0, standing=True,
    )
    if not goal_pose.metadata["lastActionSuccess"]:
        return None
    env._reset_scenario(candidate)
    start_xz = np.asarray(candidate.start)[[0, 2]]
    shortcut = drive((start_xz, goal_xz), candidate.yaw_degrees, env.config)
    blocked = navigation_rollout(env, shortcut, shortcut=True)
    if blocked is None or not same_obstacle(anchor.obstacle_collider, blocked[1]):
        return None
    env._reset_scenario(candidate)
    route = [start_xz, *detour_waypoints(anchor, env.config)[1:-1], goal_xz]
    reference = drive(route, candidate.yaw_degrees, env.config)
    angle = (goal_yaw - heading(route[-1] - route[-2]) + 180) % 360 - 180
    reference += tuple((0.0, turn) for turn in increments(angle, env.config.yaw_step))
    finish = navigation_rollout(env, reference)
    if finish is None:
        return None
    return replace(candidate, continuous_reference=reference[:finish[0]],
                   blocked_reference=shortcut[:blocked[0]])


def qualify_tabletop(env, candidate, original_object, rng):
    vertical = original_object["axisAlignedBoundingBox"]
    start_position = xyz(original_object["position"])
    spawn_at = start_position.copy()
    spawn_at[1] = vertical["center"]["y"] + vertical["size"]["y"] / 2 + 0.10
    rotation = xyz(original_object["rotation"])
    yaw_offset = rng.uniform(-OBJECT_YAW, OBJECT_YAW)
    if abs(yaw_offset) < 8:
        return None
    rotation[1] = (rotation[1] + yaw_offset) % 360
    candidate = replace(candidate, object_spawn_position=varied_pose(spawn_at, OBJECT_XZ, rng),
                        object_spawn_rotation=tuple(rotation))
    if np.linalg.norm(np.asarray(candidate.object_spawn_position)[[0, 2]] - start_position[[0, 2]]) < 0.025:
        return None
    try:
        result = reset_candidate(env, candidate)
    except ValueError as error:
        if str(error).startswith(("Tabletop placement rejected", "Randomized object left", "Randomized target is out")):
            return None
        raise
    if result is None:
        return None
    observation, _ = result
    placed = env.target(env.controller.last_event.metadata)
    actual_position, actual_rotation = xyz(placed["position"]), xyz(placed["rotation"])
    shift = (actual_position - start_position)[[0, 2]]
    yaw_shift = abs((actual_rotation[1] - original_object["rotation"]["y"] + 180) % 360 - 180)
    if np.max(np.abs(shift)) > OBJECT_XZ or np.linalg.norm(shift) < 0.025 or not 8 <= yaw_shift <= OBJECT_YAW:
        return None
    if np.linalg.norm(observation["achieved_goal"] - observation["desired_goal"]) < 0.12:
        return None
    reference = reaching_rollout(env, *result)
    if reference is None:
        return None
    return replace(
        candidate, goal=tuple(map(float, observation["desired_goal"])), continuous_reference=reference,
        object_reset_position=tuple(actual_position), object_reset_rotation=tuple(actual_rotation),
    )


def variants(env, anchor, count, rng):
    target = None
    if env.task is Task.REACHING:
        env._reset_scenario(anchor)
        target = env.target(env.controller.last_event.metadata)
    accepted = []
    for _ in range(12 * count):
        candidate = replace(
            anchor, id=f"{anchor.id}-dr{len(accepted) + 1:02d}", source_id=anchor.id,
            start=varied_pose(anchor.start, START_XZ, rng),
            yaw_degrees=float((anchor.yaw_degrees + rng.uniform(-BASE_YAW, BASE_YAW)) % 360),
            arm_height=float(np.clip(anchor.arm_height + rng.uniform(-ARM_HEIGHT, ARM_HEIGHT), 0.0, 1.0)),
            continuous_reference=(), blocked_reference=(),
        )
        row = (qualify_detour(env, candidate, anchor, rng) if target is None
               else qualify_tabletop(env, candidate, target, rng))
        if row is not None:
            accepted.append(row)
            if len(accepted) == count:
                break
    return accepted


def generate(source, output, seed, variants_per_fixture):
    manifest = json.loads(source.read_text(encoding="utf-8"))
    rng = np.random.default_rng(seed)
    rows = []
    for task in (Task.NAVIGATION, Task.REACHING):
        env = EnvironmentFactory(task=task.value, manifest=str(source), split="train", continuous=True)(0)
        coverage = Counter()
        try:
            for anchor in env.scenarios:
                accepted = variants(env, anchor, variants_per_fixture, rng)
                coverage[anchor.scene] += len(accepted)
                for row in accepted:
                    rows.append({key: value for key, value in asdict(row).items() if value is not None})
                print(f"{anchor.id}: {len(accepted)}/{variants_per_fixture} variants", flush=True)
        finally:
            env.close()
        if any(coverage[anchor.scene] < 2 for anchor in env.scenarios):
            raise ValueError(f"Incomplete scene coverage for {task.value}: {dict(coverage)}")
    manifest["splits"]["train"] = rows
    manifest["purpose"] = "continuous-pose-domain-randomization"
    manifest["randomization_seed"] = seed
    manifest["variants_per_fixture"] = variants_per_fixture
    serialized = json.dumps(manifest, indent=2)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(serialized + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=403)
    parser.add_argument("--variants-per-fixture", type=int, default=2)
    args = parser.parse_args()
    if args.seed < 0 or args.variants_per_fixture < 1:
        parser.error("--seed must be nonnegative and --variants-per-fixture must be positive")
    generate(args.source, args.output, args.seed, args.variants_per_fixture)


if __name__ == "__main__":
    main()
