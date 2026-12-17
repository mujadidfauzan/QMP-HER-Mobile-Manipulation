"""Audit strict reaching references and qualify intermediate training starts."""

import argparse
from dataclasses import asdict, replace
from itertools import zip_longest
import json
from math import atan2, degrees
from pathlib import Path

import numpy as np

from mobile_qmp_her.envs.thor_controller import lift_command, xyz
from mobile_qmp_her.goals import world_to_base
from mobile_qmp_her.qualify_continuous import reset_candidate, stationary
from mobile_qmp_her.qualify_reaching_starts import POSITION_TOLERANCE, SUFFIX, reaching_env


MID_SUFFIX = "-mid-start"
MID_RANGE = (0.15, 0.25)
YAW_OFFSETS = (6.0, -6.0, 4.0, -4.0)


def reset_pose(env, scenario):
    try:
        return reset_candidate(env, scenario)
    except RuntimeError as error:
        if str(error).startswith(("Collided with ", "InvalidOperationException: Invalid target:")):
            return None
        raise


def distance(observation):
    return float(np.linalg.norm(observation["desired_goal"][:3] - observation["achieved_goal"][:3]))


def trace(env, scenario, *, prefix=(), profile=None):
    reset = reset_pose(env, scenario)
    if reset is None:
        return {"success": False, "best_valid_distance_m": None, "reason": "reset_rejected", "actions": []}
    observation, start = reset
    initial_position = xyz(env.target(env.controller.last_event.metadata)["position"])
    result = {"success": False, "initial_distance_m": distance(observation),
              "best_valid_distance_m": distance(observation), "reason": "route_exhausted", "actions": []}
    if scenario.object_reset_position is not None and not np.allclose(
        initial_position, scenario.object_reset_position, rtol=0, atol=0.002,
    ):
        result["reason"] = "object_pose_changed_at_reset"
        return result

    def advance(action):
        nonlocal observation
        observation, _, done, timeout, info = env.step(action)
        result["actions"].append(action)
        if info["physical_failure"]:
            result["reason"] = info["physical_failure_reason"]
        elif not info["action_success"] or info["collision"]:
            result["reason"] = info["action_error"].split(" trace:")[0] or "action_rejected"
        elif not stationary(start, info):
            result["reason"] = "base_moved"
        else:
            result["best_valid_distance_m"] = min(result["best_valid_distance_m"], distance(observation))
            if info["success"]:
                result.update(success=True, reason=None)
            elif timeout:
                result["reason"] = "timeout"
            return done or timeout
        return True

    for action in prefix:
        if advance(action):
            return result
    if profile is None:
        return result

    height, side, raise_first, use_lift = profile
    goal = observation["desired_goal"][:3].astype(float)
    yaw = np.deg2rad(start["base_yaw_deg"])
    side_offset = side * np.array([np.cos(yaw), 0.0, -np.sin(yaw)])
    route = []
    if raise_first:
        raised = observation["achieved_goal"][:3].astype(float)
        raised[1] = max(raised[1], goal[1] + height)
        route.append((raised, 0.025))
    route.extend(((goal + side_offset + (0, height, 0), 0.025),
                  (goal + side_offset + (0, 0.065, 0), 0.008),
                  (goal + side_offset + (0, 0.035, 0), 0.002),
                  (goal + (0, 0.015, 0), 0.003)))
    for waypoint, limit in route:
        for _ in range(55):
            delta = world_to_base(waypoint - observation["achieved_goal"][:3], yaw)
            norm = np.linalg.norm(delta)
            if norm < 0.001:
                break
            motion = delta * min(1.0, limit / norm)
            lift = float(motion[1] / env.config.height_step) if use_lift else 0.0
            if use_lift:
                motion[1] = 0.0
            action = (*map(float, motion / env.config.wrist_step), lift)
            if advance(action):
                return result
    return result


def search(env, scenario, *, use_reference):
    profiles = []
    if use_reference:
        profiles.extend((scenario.continuous_reference, (height, side, False, lift))
                        for height, side in ((0.08, 0.0), (0.12, 0.0), (0.10, 0.025), (0.10, -0.025))
                        for lift in (False, True))
    profiles.extend(((), profile) for profile in ((0.12, 0.0, True, True), (0.12, 0.0, False, False),
                    (0.16, 0.025, True, False), (0.16, -0.025, True, False)))
    best = None
    for actions, profile in profiles:
        result = trace(env, scenario, prefix=actions, profile=profile)
        if result["success"]:
            return result
        if best is None or (result["best_valid_distance_m"] is not None and
                            (best["best_valid_distance_m"] is None or
                             result["best_valid_distance_m"] < best["best_valid_distance_m"])):
            best = result
        if result["reason"] in ("reset_rejected", "object_pose_changed_at_reset"):
            break
    return best


def intermediate_poses(env, scenario):
    reset = reset_pose(env, scenario)
    if reset is None:
        return []
    _, start = reset
    placed = tuple(env.target_start.tolist())
    poses = []
    for action in scenario.continuous_reference:
        obs, _, done, timeout, info = env.step(action)
        if done or timeout or not info["action_success"] or info["collision"] or not stationary(start, info):
            break
        error = distance(obs)
        if MID_RANGE[0] <= error <= MID_RANGE[1]:
            metadata = env.controller.last_event.metadata
            poses.append((abs(error - 0.20), replace(
                scenario, id=scenario.id + MID_SUFFIX, source_id=scenario.id, continuous_reference=(),
                arm_height=lift_command(metadata, env.config, 0.0, {})["y"],
                wrist=tuple(xyz(metadata["arm"]["joints"][-1]["rootRelativePosition"]).tolist()),
                object_reset_position=placed,
            )))
    return [pose for _, pose in sorted(poses, key=lambda item: item[0])[:2]]


def qualify_intermediate(env, scenario):
    for pose in intermediate_poses(env, scenario):
        for yaw in YAW_OFFSETS:
            candidate = replace(pose, yaw_degrees=(pose.yaw_degrees + yaw) % 360)
            reset = reset_pose(env, candidate)
            if reset is None or not MID_RANGE[0] <= distance(reset[0]) <= MID_RANGE[1]:
                continue
            result = search(env, candidate, use_reference=False)
            if result["success"]:
                return replace(candidate, continuous_reference=tuple(result["actions"]))
    return None


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")


def generate(source, output, count):
    data = json.loads(source.read_text(encoding="utf-8"))
    env = reaching_env(source)
    variants = []
    try:
        by_scene = {}
        for scenario in env.scenarios:
            if not scenario.id.endswith((SUFFIX, MID_SUFFIX)):
                by_scene.setdefault(scenario.scene, []).append(scenario)
        for group in zip_longest(*by_scene.values()):
            for scenario in group:
                if scenario is None or len(variants) == count:
                    continue
                variant = qualify_intermediate(env, scenario)
                if variant is not None:
                    variants.append(asdict(variant))
                    print(f"Qualified {variant.id}", flush=True)
            if len(variants) == count:
                break
    finally:
        env.close()
    if len(variants) != count:
        raise ValueError(f"Qualified {len(variants)}/{count} intermediate starts")
    data["intermediate_starts"] = {"distance_range_m": MID_RANGE, "yaw_offsets_deg": YAW_OFFSETS,
                                   "position_tolerance_m": POSITION_TOLERANCE}
    data["splits"]["train"].extend(variants)
    write_json(output, data)


def alternate_starts(env, scenario):
    goal = np.asarray(scenario.goal[:3])
    start = np.asarray(scenario.start)
    grid = env.reachable[scenario.scene]
    target_distances = np.linalg.norm(grid - goal[[0, 2]], axis=1)
    shifts = np.linalg.norm(grid - start[[0, 2]], axis=1)
    nearby = grid[(target_distances >= 0.60) & (target_distances <= 1.10) & (shifts > 0.001)]
    positions = sorted(nearby, key=lambda p: float(np.linalg.norm(p - start[[0, 2]])))
    for x, z in [*positions, start[[0, 2]]]:
        for arm_height in (0.67, scenario.arm_height):
            yaw = degrees(atan2(goal[0] - x, goal[2] - z)) % 360
            if np.allclose((x, z), start[[0, 2]]) and arm_height == scenario.arm_height:
                continue
            yield replace(scenario, id=scenario.id + "-qualified", source_id=scenario.id,
                          start=(float(x), float(start[1]), float(z)), yaw_degrees=yaw,
                          arm_height=arm_height, continuous_reference=())


def audit(source, output, benchmark):
    data = json.loads(source.read_text(encoding="utf-8"))
    env = reaching_env(source, "validation")
    rows = []
    qualified = {}
    try:
        for scenario in env.scenarios:
            original = search(env, scenario, use_reference=True)
            report = {"scenario": scenario.id, "normal_start": original}
            rows.append(report)
            if original["success"]:
                qualified[scenario.id] = replace(scenario, continuous_reference=tuple(original["actions"]))
            print(scenario.id, original["success"], original["best_valid_distance_m"], original["reason"], flush=True)
        if benchmark is not None:
            for scenario, report in zip(env.scenarios, rows):
                if scenario.id in qualified:
                    continue
                for candidate in alternate_starts(env, scenario):
                    if any(other.scene == candidate.scene and other.object_id == candidate.object_id
                           and other.start == candidate.start and other.arm_height == candidate.arm_height
                           and np.isclose(other.yaw_degrees, candidate.yaw_degrees) for other in qualified.values()):
                        continue
                    result = search(env, candidate, use_reference=False)
                    if result["success"] and result["initial_distance_m"] >= 0.30:
                        qualified[scenario.id] = replace(candidate, continuous_reference=tuple(result["actions"]))
                        report["replacement"] = {"scenario": candidate.id, "base_position": candidate.start,
                                                 "base_yaw_deg": candidate.yaw_degrees,
                                                 "arm_height": candidate.arm_height, **result}
                        print(f"Qualified replacement {candidate.id}", flush=True)
                        break
    finally:
        env.close()
    write_json(output, {"source_manifest": str(source), "position_tolerance_m": POSITION_TOLERANCE,
                        "results": rows})
    if benchmark is not None:
        data["validation_audit"] = {"source": str(source), "position_tolerance_m": POSITION_TOLERANCE,
                                    "verified": [scenario.id for scenario in qualified.values()],
                                    "unverified": [row["scenario"] for row in rows if row["scenario"] not in qualified]}
        data["splits"]["validation"] = [asdict(qualified[row["id"]]) if row["id"] in qualified else row
                                        for row in data["splits"]["validation"]]
        write_json(benchmark, data)
        print(f"Verified references for {len(qualified)}/{len(rows)} validation starts in {benchmark}", flush=True)


def verify(path, validation):
    if validation:
        metadata = json.loads(path.read_text(encoding="utf-8"))["validation_audit"]
        expected = set(metadata["verified"])
    env = reaching_env(path, "validation" if validation else "train")
    count = 0
    try:
        for scenario in env.scenarios:
            if validation and scenario.id not in expected:
                continue
            if not validation and not scenario.id.endswith(MID_SUFFIX):
                continue
            result = trace(env, scenario, prefix=scenario.continuous_reference)
            low, high = (0.30, float("inf")) if validation else MID_RANGE
            if not result["success"] or not low <= result["initial_distance_m"] <= high:
                raise ValueError(f"{scenario.id}: reference verification failed {result}")
            count += 1
    finally:
        env.close()
    if not count or (validation and count != len(expected)):
        raise ValueError("Manifest is missing expected reaching starts")
    print(f"Verified {count} {'validation' if validation else 'intermediate train'} reaching starts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("generate", "audit", "verify"):
        command = sub.add_parser(name)
        command.add_argument("manifest", type=Path)
        if name != "verify":
            command.add_argument("output", type=Path)
        if name == "generate":
            command.add_argument("--count", type=int, default=17)
        elif name == "audit":
            command.add_argument("--benchmark", type=Path)
        else:
            command.add_argument("--validation", action="store_true")
    args = parser.parse_args()
    if args.command == "generate":
        if args.count < 1:
            parser.error("--count must be positive")
        generate(args.manifest, args.output, args.count)
    elif args.command == "audit":
        audit(args.manifest, args.output, args.benchmark)
    else:
        verify(args.manifest, args.validation)


if __name__ == "__main__":
    main()
