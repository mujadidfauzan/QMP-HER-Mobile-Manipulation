"""Qualify continuous reaching fixtures against Unity's target-specific hand sphere."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from mobile_qmp_her.envs.factory import EnvironmentFactory
from mobile_qmp_her.goals import world_to_base
from mobile_qmp_her.qualify_continuous import stationary


def contact_reference(env, scenario):
    for hover, use_lift in ((0.045, False), (0.08, False), (0.015, False), (0.045, True), (0.09, True)):
        obs, start = env.reset(options={"scenario_id": scenario.id})
        steps = []
        # The published approach trace gets close without disturbing the table or target.
        for action in scenario.continuous_reference:
            obs, _, done, timeout, info = env.step(action)
            steps.append(action)
            if info["success"] and info["action_success"] and stationary(start, info):
                return steps, obs["desired_goal"][:3]
            if not info["action_success"] or done or timeout:
                break
        else:
            destination = obs["desired_goal"][:3] + (0, hover, 0)
            yaw = np.deg2rad(start["base_yaw_deg"])
            for _ in range(18):
                local = world_to_base(destination - obs["achieved_goal"][:3], yaw)
                if np.linalg.norm(local) < 0.002:
                    break
                wrist = np.clip(local / env.config.wrist_step, -0.35, 0.35)
                lift = 0.0
                if use_lift:
                    lift = float(np.clip(local[1] / env.config.height_step, -0.35, 0.35))
                    wrist[1] = 0
                action = (*wrist.tolist(), lift)
                obs, _, done, timeout, info = env.step(action)
                steps.append(action)
                if info["success"] and info["action_success"] and stationary(start, info):
                    return steps, obs["desired_goal"][:3]
                if not info["action_success"] or done or timeout:
                    break
    return None


def generate(source, output):
    data = json.loads(source.read_text(encoding="utf-8"))
    qualified = deepcopy(data)
    qualified["reach_success"] = "target_in_hand_sphere"
    for split, entries in data["splits"].items():
        env = EnvironmentFactory(
            task="reaching", manifest=str(source), split=split, continuous=True, require_object_contact=True,
        )(0)
        try:
            references = {}
            for scenario in env.scenarios:
                try:
                    result = contact_reference(env, scenario)
                except ValueError as error:
                    if not str(error).endswith("starts already solved"):
                        raise
                    result = None
                if result is not None:
                    references[scenario.id] = result
                print(f"{split} {scenario.id} {'qualified' if result is not None else 'excluded'}", flush=True)
            scenes = {scenario.scene for scenario in env.scenarios if scenario.id in references}
            if len(scenes) < 2:
                raise ValueError(f"{split}: fewer than two scenes have qualified reaching fixtures")
            qualified["splits"][split] = [
                (dict(row, continuous_reference=references[row["id"]][0], goal=references[row["id"]][1].tolist())
                 if row["task"] == "reaching" else row)
                for row in entries if row["task"] != "reaching" or row["id"] in references
            ]
            print(f"{split}: {len(references)}/{len(env.scenarios)} reaching scenarios qualified", flush=True)
        finally:
            env.close()
    with output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(qualified, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    generate(args.source, args.output)


if __name__ == "__main__":
    main()
