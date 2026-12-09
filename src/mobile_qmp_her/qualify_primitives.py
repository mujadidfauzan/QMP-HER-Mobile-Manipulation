"""Build or verify scene-disjoint Phase 4 manifests in the pinned simulator."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np

from mobile_qmp_her.envs.factory import EnvironmentFactory
from mobile_qmp_her.envs.navigation_env import NavigationEnv
from mobile_qmp_her.envs.reaching_env import ReachingEnv
from mobile_qmp_her.envs.task_sampler import Scenario
from mobile_qmp_her.envs.thor_controller import Action, ThorController, UNITY_COMMIT, xyz
from mobile_qmp_her.goals import Task, wrap_angle


SCENES = {
    "train": (1, 2, 3, 4, 5, 6),
    "validation": (21, 22),
    "test": (26, 27),
}
PRIMITIVES = (NavigationEnv, ReachingEnv)


def navigation_actions(rng, turns):
    move = Action.FORWARD if rng.random() < 0.8 else Action.BACKWARD
    first_leg = [move] * int(rng.integers(4, 10))
    if turns:
        turn = Action.LEFT if rng.random() < 0.5 else Action.RIGHT
        return first_leg + [turn] * int(rng.integers(2, 7)) + [move] * int(rng.integers(3, 8))
    return first_leg


def reference_rollout(env, scenario):
    _, initial = env._reset_scenario(scenario)
    for step, action in enumerate(scenario.reference_actions, 1):
        _, reward, terminated, truncated, info = env.step(action)
        if not info["action_success"] or info["collision"]:
            raise ValueError(f"{scenario.id}: reference action {step} failed: {info['action_error']}")
        if env.task is Task.REACHING and (
            not np.allclose(initial["base_position"], info["base_position"], rtol=0, atol=1e-4)
            or abs(wrap_angle(np.deg2rad(info["base_yaw_deg"] - initial["base_yaw_deg"]))) > 1e-4
        ):
            raise ValueError(f"{scenario.id}: the base moved during stationary reaching")
        if terminated and info["success"] and reward == 0:
            return step
        if terminated or truncated:
            break
    raise ValueError(f"{scenario.id}: reference rollout did not reach the goal")


def qualify_scene(env, scene, rng, count):
    env.controller.reset(scene=scene)
    positions = env.controller.step("GetReachablePositions", raise_for_failure=True).metadata["actionReturn"]
    starts = sorted(tuple(xyz(position)) for position in positions)
    if not starts:
        raise ValueError(f"{scene}: no reachable starts")
    scenarios = []
    start_goal_pairs = set()
    nav = env.task is Task.NAVIGATION
    for _ in range(100 * count):
        turns = len(scenarios) % 3 != 0
        trial = Scenario(
            id=f"{scene.lower()}-{env.task.value}-{len(scenarios) + 1:02d}",
            task=env.task, scene=scene, start=starts[rng.integers(len(starts))],
            yaw_degrees=int(rng.integers(24)) * 15, goal=(1000.0, 1000.0, 1000.0),
            arm_height=0.68 if nav else float(rng.choice((0.58, 0.68, 0.76))),
        )
        try:
            initial, _ = env._reset_scenario(trial)
        except RuntimeError as error:
            # Reachable grid poses can still fail the arm or floor checks at teleport.
            message = str(error)
            if not (message.startswith("InvalidOperationException:") and "PhysicsRemoteFPSAgentController.TeleportFull" in message):
                raise
            continue
        start = initial["achieved_goal"]
        actions = navigation_actions(rng, turns) if nav else rng.choice(env.legal_actions, size=10)
        reference = []
        for action in actions:
            observation, _, _, _, info = env.step(action)
            if not info["action_success"] or info["collision"]:
                break
            reference.append(int(action))
            goal = observation["achieved_goal"]
        if not reference:
            continue
        if nav:
            if np.linalg.norm(goal[:2] - start[:2]) < 0.36:
                continue
            if turns and (abs(wrap_angle(goal[2] - start[2])) < np.deg2rad(29) or reference[-1] >= Action.LEFT):
                continue
        elif np.linalg.norm(goal - start) < 0.11:
            continue
        key = (trial.start, trial.yaw_degrees, trial.arm_height, tuple(np.round(goal, 3)))
        if key in start_goal_pairs:
            continue
        scenario = replace(trial, goal=tuple(float(value) for value in goal), reference_actions=tuple(reference))
        length = reference_rollout(env, scenario)
        scenarios.append(replace(scenario, reference_actions=scenario.reference_actions[:length]))
        start_goal_pairs.add(key)
        if len(scenarios) == count:
            return scenarios
    raise ValueError(f"{scene}: qualified only {len(scenarios)} of {count} {env.task.value} scenarios")


def generate(path, *, count, seed):
    rng = np.random.default_rng(seed)
    first_scene = f"FloorPlan{SCENES['train'][0]}"
    splits = {name: [] for name in SCENES}
    for env_class in PRIMITIVES:
        placeholder = Scenario("qualification", env_class.task, first_scene, (0, 0, 0), 0, (0, 0, 0))
        env = env_class((placeholder,))
        env.controller = ThorController(env.config, first_scene)
        try:
            for split, scene_numbers in SCENES.items():
                for number in scene_numbers:
                    scene = f"FloorPlan{number}"
                    scenarios = qualify_scene(env, scene, rng, count)
                    splits[split].extend(asdict(scenario) for scenario in scenarios)
                    print(f"{split} {scene} {env.task.value}: {len(scenarios)} qualified", flush=True)
        finally:
            env.close()
    with path.open("x", encoding="utf-8") as stream:
        manifest = {
            "purpose": "phase4-primitives", "unity_commit": UNITY_COMMIT,
            "qualification_seed": seed, "splits": splits,
        }
        json.dump(manifest, stream, indent=2)
        stream.write("\n")


def verify(path):
    for split in SCENES:
        for env_class in PRIMITIVES:
            env = EnvironmentFactory(task=env_class.task.value, manifest=str(path), split=split)(0)
            try:
                for scenario in env.scenarios:
                    if reference_rollout(env, scenario) != len(scenario.reference_actions):
                        raise ValueError(f"{scenario.id}: reference continued after success")
                print(f"{split} {env.task.value}: {len(env.scenarios)} verified", flush=True)
            finally:
                env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--count", type=int, default=12, help="scenarios per scene and task")
    parser.add_argument("--seed", type=int, default=401)
    args = parser.parse_args()
    if args.verify:
        verify(args.manifest)
    elif args.count > 0 and args.seed >= 0:
        generate(args.manifest, count=args.count, seed=args.seed)
    else:
        parser.error("--count must be positive and --seed must be nonnegative")


if __name__ == "__main__":
    main()
