"""Generate and verify train-only pregrasp starts for continuous reaching."""

import argparse
from dataclasses import asdict, replace
from itertools import zip_longest
import json
from pathlib import Path

import numpy as np

from mobile_qmp_her.envs.factory import EnvironmentFactory
from mobile_qmp_her.envs.thor_controller import lift_command, xyz
from mobile_qmp_her.goals import world_to_base
from mobile_qmp_her.qualify_continuous import reset_candidate, stationary


PREGRASP_HEIGHT = 0.08
PREGRASP_TOLERANCE = 0.005
POSITION_TOLERANCE = 0.05
SUFFIX = "-pregrasp"


def reaching_env(path, split="train"):
    return EnvironmentFactory(
        task="reaching", manifest=str(path), split=split, continuous=True,
        require_object_contact=True, reaching_position_tolerance_m=POSITION_TOLERANCE,
    )(0)


def step(env, action, start):
    observation, _, done, timeout, info = env.step(action)
    if (timeout or info["physical_failure"] or not info["action_success"] or not stationary(start, info)):
        return None
    return observation, done


def approach(env, observation, start, height, *, speed_limit, use_lift=False):
    destination = observation["desired_goal"][:3] + (0.0, height, 0.0)
    yaw = np.deg2rad(start["base_yaw_deg"])
    actions = []
    for _ in range(32):
        delta = world_to_base(destination - observation["achieved_goal"][:3], yaw)
        if np.linalg.norm(delta) < 0.002:
            return observation, actions, False
        wrist = np.clip(delta / env.config.wrist_step, -speed_limit, speed_limit)
        lift = 0.0
        if use_lift:
            lift = float(np.clip(delta[1] / env.config.height_step, -speed_limit, speed_limit))
            wrist[1] = 0.0
        action = (*wrist.tolist(), lift)
        result = step(env, action, start)
        if result is None:
            return None
        observation, done = result
        actions.append(action)
        if done:
            return observation, actions, True
    return None


def has_pregrasp_distance(observation):
    offset = observation["achieved_goal"][:3] - observation["desired_goal"][:3]
    return np.linalg.norm(offset - (0.0, PREGRASP_HEIGHT, 0.0)) <= PREGRASP_TOLERANCE


def valid_pregrasp(env, scenario, observation, info):
    target = env.target(env.controller.last_event.metadata)
    return (has_pregrasp_distance(observation) and info["target_in_range"] and not target.get("isBroken", False)
            and np.allclose(xyz(target["position"]), scenario.object_reset_position, rtol=0, atol=0.002))


def qualify(env, scenario):
    for use_lift in (False, True):
        observation, start = env.reset(options={"scenario_id": scenario.id})
        placed_position = tuple(env.target_start.tolist())
        for action in scenario.continuous_reference:
            result = step(env, action, start)
            if result is None or result[1]:
                break
            observation, _ = result
        else:
            reached = approach(env, observation, start, PREGRASP_HEIGHT, speed_limit=0.25, use_lift=use_lift)
            if reached is None or reached[2] or not has_pregrasp_distance(reached[0]):
                continue
            metadata = env.controller.last_event.metadata
            candidate = replace(
                scenario, id=f"{scenario.id}{SUFFIX}", source_id=scenario.id,
                arm_height=lift_command(metadata, env.config, 0.0, {})["y"],
                wrist=tuple(xyz(metadata["arm"]["joints"][-1]["rootRelativePosition"]).tolist()),
                object_reset_position=placed_position,
            )
            try:
                reset = reset_candidate(env, candidate)
            except RuntimeError as error:
                # The saved arm pose must also be reachable before the reset teleport.
                if str(error).startswith(("Collided with ", "InvalidOperationException: Invalid target:")):
                    continue
                raise
            if reset is None or not stationary(start, reset[1]) or not valid_pregrasp(env, candidate, *reset):
                continue
            finish = approach(env, *reset, 0.03, speed_limit=0.10, use_lift=use_lift)
            if finish is not None and finish[2]:
                return replace(candidate, continuous_reference=tuple(finish[1]))
    return None


def generate(source, output, count):
    data = json.loads(source.read_text(encoding="utf-8"))
    env = reaching_env(source)
    by_scene = {}
    try:
        for scenario in env.scenarios:
            candidate = qualify(env, scenario)
            if candidate is not None:
                by_scene.setdefault(scenario.scene, []).append(asdict(candidate))
                print(f"Qualified {candidate.id}", flush=True)
    finally:
        env.close()
    variants = [row for group in zip_longest(*by_scene.values()) for row in group if row is not None][:count]
    if len(variants) != count:
        raise ValueError(f"Qualified {len(variants)}/{count} pregrasp starts")
    data["pregrasp"] = {"height_m": PREGRASP_HEIGHT, "position_tolerance_m": POSITION_TOLERANCE}
    data["splits"]["train"].extend(variants)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(data, indent=2) + "\n")


def verify(path):
    env = reaching_env(path)
    try:
        variants = [scenario for scenario in env.scenarios if scenario.id.endswith(SUFFIX)]
        if not variants:
            raise ValueError("Manifest has no pregrasp starts")
        for scenario in variants:
            observation, start = env.reset(options={"scenario_id": scenario.id})
            if not valid_pregrasp(env, scenario, observation, start):
                raise ValueError(f"{scenario.id}: pregrasp did not reproduce after reset")
            reached = False
            for action in scenario.continuous_reference:
                result = step(env, action, start)
                if result is None:
                    break
                if result[1]:
                    reached = True
                    break
            if not reached:
                raise ValueError(f"{scenario.id}: reference did not reach the target")
        print(f"Verified {len(variants)} pregrasp starts out of {len(env.scenarios)} train reaching poses")
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--count", type=int, default=17)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify and args.output is None:
        verify(args.manifest)
    elif not args.verify and args.output is not None and args.count > 0:
        generate(args.manifest, args.output, args.count)
    else:
        parser.error("provide a source and output with positive --count, or a manifest with --verify")


if __name__ == "__main__":
    main()
