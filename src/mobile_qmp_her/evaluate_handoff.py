"""Probe navigation, reach-and-lift, and return with a payload in one Unity scene."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from mobile_qmp_her.envs.thor_controller import Action, command_for
from mobile_qmp_her.evaluate import load_evaluation_actor
from mobile_qmp_her.goals import wrap_angle


def find_scenario(env, scenario_id):
    for scenario in env.scenarios:
        if scenario.id == scenario_id:
            return scenario
    raise ValueError(f"Unknown scenario in this split: {scenario_id}")


def navigation_goal(scenario):
    return np.array((scenario.start[0], scenario.start[2], np.deg2rad(scenario.yaw_degrees)), dtype=np.float32)


def start_navigation(nav, reach, scenario, goal):
    nav.scenario = replace(scenario, object_id=reach.scenario.object_id)
    nav.goal = goal
    nav.steps = 0
    nav.finished = False
    nav.last_action_success = reach.last_action_success
    nav.picked = nav.released = nav.stable = False
    nav.reachable = reach.reachable
    nav.controller = reach.controller


def rollout(env, actor, legal_actions=None, *, carrying=False):
    import torch

    metadata = env.controller.last_event.metadata
    observation = env.observe(metadata)
    info = env.info(metadata)
    if carrying and not info["held"]:
        raise ValueError("A payload probe must start with the target held")
    success = bool(env.goal_spec.success(observation["achieved_goal"], observation["desired_goal"]))
    steps = collisions = failed_actions = 0
    reason = None
    first_action_error = None
    actor.eval()
    if legal_actions is not None:
        legal_actions = torch.as_tensor(legal_actions, dtype=torch.long)
    with torch.inference_mode():
        while not success and steps < env.horizon:
            prediction = actor(torch.from_numpy(env.goal_spec.policy_input(observation)))
            action = (prediction.numpy() if legal_actions is None
                      else int(legal_actions[prediction[legal_actions].argmax()].item()))
            observation, _, done, truncated, info = env.step(action)
            steps += 1
            collisions += bool(info["collision"])
            failed_actions += not info["action_success"]
            if not info["action_success"] and first_action_error is None:
                first_action_error = info["action_error"].split(" trace:")[0]
            success = info["success"]
            if carrying:
                target = env.target(env.controller.last_event.metadata)
                if not info["held"] or target is None or target.get("isBroken", False):
                    success, reason = False, "payload_lost_or_broken"
                    break
            if done or truncated:
                reason = info["physical_failure_reason"] or ("timeout" if truncated else None)
                break
    return {
        "success": success, "steps": steps, "collisions": collisions, "failed_actions": failed_actions,
        "reason": reason, "held": info["held"], "base_position": info["base_position"],
        "base_yaw_deg": info["base_yaw_deg"], "first_action_error": first_action_error,
    }


def navigate(env, actor, legal_actions, *, carrying=False):
    result = rollout(env, actor, legal_actions, carrying=carrying)
    error = np.asarray(result["base_position"])[[0, 2]] - env.goal[:2]
    result["position_error_m"] = float(np.linalg.norm(error))
    result["yaw_error_deg"] = float(abs(np.rad2deg(wrap_angle(np.deg2rad(result["base_yaw_deg"]) - env.goal[2]))))
    return result


def retract_wrist(env, steps):
    controller = env.controller
    metadata = controller.last_event.metadata
    object_id = env.scenario.object_id
    for step in range(1, steps + 1):
        metadata = controller.step(command_for(Action.WRIST_Z_DOWN, metadata, env.config)).metadata
        env.last_action_success = bool(metadata["lastActionSuccess"])
        target = env.target(metadata)
        held = object_id in metadata["arm"]["heldObjects"]
        if not held or target is None or target.get("isBroken", False):
            return {"success": False, "steps": step, "held": held, "reason": "payload_lost_or_broken"}
        if not metadata["lastActionSuccess"]:
            return {"success": False, "steps": step, "held": held,
                    "reason": metadata["errorMessage"].split(" trace:")[0]}
    return {"success": True, "steps": steps, "held": True, "reason": None}


def evaluate_handoff(nav_checkpoint, reach_checkpoint, *, split, nav_scenario_id, scenario_id,
                     carry_retract_steps=0):
    if carry_retract_steps < 0:
        raise ValueError("Carry retraction steps must be nonnegative")
    nav_actor, nav_actions, nav_config = load_evaluation_actor(nav_checkpoint, "cpu")
    reach_actor, reach_actions, reach_config = load_evaluation_actor(reach_checkpoint, "cpu")
    if nav_config.task != "navigation" or reach_config.task != "reaching" or reach_config.lift_height_m is None:
        raise ValueError("Expected a navigation checkpoint followed by a reach-and-lift checkpoint")
    options = dict(split=split, backend="headless", validation_every=0)
    nav = replace(nav_config, **options).factory()(0)
    reach = replace(reach_config, **options).factory()(0)
    nav_case = find_scenario(nav, nav_scenario_id)
    reach_case = find_scenario(reach, scenario_id)
    if nav_case.scene != reach_case.scene:
        raise ValueError("Both scenarios must be in the same scene")
    goal = navigation_goal(reach_case)
    start = navigation_goal(nav_case)
    if np.linalg.norm(start[:2] - goal[:2]) <= nav.goal_spec.position_tolerance:
        raise ValueError("Choose a navigation start outside the approach tolerance")

    result = {"split": split, "scene": reach_case.scene, "navigation_start": nav_case.id,
              "approach_pose": reach_case.id, "object_id": reach_case.object_id,
              "navigation": None, "reach_lift": None, "carry_preparation": None,
              "navigation_with_payload": None, "success": False}
    try:
        # Reset Unity once at the navigation start while preparing the reaching target.
        scenario = replace(reach_case, start=nav_case.start, yaw_degrees=nav_case.yaw_degrees,
                           arm_height=nav_case.arm_height, wrist=nav_case.wrist)
        reach._reset_scenario(scenario)
        start_navigation(nav, reach, nav_case, goal)
        result["navigation"] = navigate(nav, nav_actor, nav_actions)
        if not result["navigation"]["success"]:
            return result

        reach.last_action_success = nav.last_action_success
        failure = reach.failure(reach.controller.last_event.metadata)
        if failure:
            result["reach_lift"] = {"success": False, "steps": 0, "reason": failure}
            return result
        result["reach_lift"] = rollout(reach, reach_actor, reach_actions)
        result["reach_lift"]["object_rise_m"] = reach.info(reach.controller.last_event.metadata)["object_rise_m"]
        if not result["reach_lift"]["success"]:
            return result

        if carry_retract_steps:
            result["carry_preparation"] = retract_wrist(reach, carry_retract_steps)
            if not result["carry_preparation"]["success"]:
                return result
        start_navigation(nav, reach, nav_case, start)
        result["navigation_with_payload"] = navigate(nav, nav_actor, nav_actions, carrying=True)
        result["success"] = result["navigation_with_payload"]["success"]
        return result
    finally:
        nav.controller = None  # The reaching environment owns the shared controller.
        reach.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("navigation_checkpoint", type=Path)
    parser.add_argument("reach_lift_checkpoint", type=Path)
    parser.add_argument("--split", default="test")
    parser.add_argument("--nav-scenario-id", required=True, help="source of the initial base and arm pose")
    parser.add_argument("--scenario-id", required=True, help="approach pose and target from the reaching manifest")
    parser.add_argument("--carry-retract-steps", type=int, default=0,
                        help="scripted wrist retraction steps before return navigation")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = evaluate_handoff(args.navigation_checkpoint, args.reach_lift_checkpoint, split=args.split,
                              nav_scenario_id=args.nav_scenario_id, scenario_id=args.scenario_id,
                              carry_retract_steps=args.carry_retract_steps)
    if args.output is not None:
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
