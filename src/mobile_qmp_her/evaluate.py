"""Evaluate the deterministic actor saved by the trainer."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from math import ceil
from pathlib import Path

import numpy as np

from mobile_qmp_her.goals import Task, wrap_angle


def pick_and_lift(env, height_m, *, video=None):
    from mobile_qmp_her.envs.thor_controller import Action, command_for, lift_command

    controller = env.controller
    metadata = controller.last_event.metadata
    object_id = env.scenario.object_id
    initial_y = env.target(metadata)["position"]["y"]
    result = {"attempted": True, "picked": False, "held_at_end": False, "success": False,
              "object_rise_m": 0.0, "rise_after_pickup_m": 0.0, "lift_actions": 0}

    def finish(reason):
        result.update(success=reason is None, failure_reason=reason)
        if video is not None:
            status = "LIFT SUCCESS" if result["success"] else "PICK/LIFT FAILED"
            video.capture_pick_lift(env, status, result["held_at_end"], result["object_rise_m"], finished=True)
        return result

    metadata = controller.step(command_for(Action.PICKUP, metadata, env.config, object_id)).metadata
    result["held_at_end"] = object_id in metadata["arm"]["heldObjects"]
    result["picked"] = bool(metadata["lastActionSuccess"] and result["held_at_end"])
    if not result["picked"]:
        return finish("pickup_failed")
    target = env.target(metadata)
    if target is None or target.get("isBroken", False):
        return finish("target_missing_or_broken")
    pickup_y = current_y = target["position"]["y"]
    result["object_rise_m"] = pickup_y - initial_y
    if video is not None:
        video.capture_pick_lift(env, "PICKED", True, result["object_rise_m"])

    target_y = max(initial_y, pickup_y) + height_m
    height_margin = min(0.0001, height_m / 1000)
    motion = dict(speed=1, fixedDeltaTime=env.config.physics_dt, returnToStart=True)
    max_moves = ceil((env.config.arm_max_y - env.config.arm_min_y) / env.config.height_step) + 1
    for _ in range(max_moves):
        delta = min(target_y - current_y, env.config.height_step)
        metadata = controller.step(lift_command(metadata, env.config, delta, motion)).metadata
        result["lift_actions"] += 1
        result["held_at_end"] = object_id in metadata["arm"]["heldObjects"]
        target = env.target(metadata)
        if target is None or target.get("isBroken", False):
            return finish("target_missing_or_broken")
        lifted_y = target["position"]["y"]
        result.update(object_rise_m=lifted_y - initial_y, rise_after_pickup_m=lifted_y - pickup_y)
        if not result["held_at_end"]:
            return finish("target_released")
        if not metadata["lastActionSuccess"]:
            return finish("lift_action_failed")
        # Unity poses are single precision. Allow a 0.1 mm numerical margin.
        if lifted_y >= target_y - height_margin:
            return finish(None)
        if lifted_y <= current_y + 0.000001:
            return finish("lift_stalled")
        current_y = lifted_y
        if video is not None:
            video.capture_pick_lift(env, "LIFTING", True, result["object_rise_m"])
    return finish("lift_height_not_reached")


def evaluate_actor(env, actor, legal_actions, *, episodes, seed, device, scenario_id=None, video=None,
                   pick_lift_height=None):
    import torch

    scenarios = getattr(env, "scenarios", ())
    if scenario_id is not None:
        scenarios = tuple(scenario for scenario in scenarios if scenario.id == scenario_id)
        if not scenarios:
            raise ValueError(f"Unknown scenario in the evaluation split: {scenario_id}")
        episodes = 1
    if episodes is None:
        if not scenarios:
            raise ValueError("Evaluating all scenarios requires a manifest")
        episodes = len(scenarios)
    if episodes < 1:
        raise ValueError("episodes must be positive")
    if legal_actions is not None:
        legal_actions = torch.as_tensor(legal_actions, dtype=torch.long, device=device)
    task = env.goal_spec.task
    position_dims = 2 if task is Task.NAVIGATION else 3
    was_training = actor.training
    actor.eval()
    rows = []
    try:
        for index in range(episodes):
            options = {"scenario_id": scenarios[index % len(scenarios)].id} if scenarios else None
            observation, reset_info = env.reset(seed=seed + index, options=options)
            if video is not None:
                video.start_episode(env, observation, reset_info, position_dims)
            total = 0.0
            collisions = failed_actions = simulator_calls = 0
            path_length = 0.0
            for step in range(env.horizon):
                previous = observation["achieved_goal"][:position_dims]
                inputs = env.goal_spec.policy_input(observation)
                with torch.inference_mode():
                    prediction = actor(torch.from_numpy(inputs).to(device))
                    action = (prediction.cpu().numpy() if legal_actions is None
                              else int(legal_actions[prediction[legal_actions].argmax()].item()))
                observation, reward, terminated, truncated, info = env.step(action)
                total += reward
                collisions += bool(info.get("collision"))
                failed_actions += not info.get("action_success", True)
                simulator_calls += info.get("simulator_calls", 0)
                path_length += float(np.linalg.norm(observation["achieved_goal"][:position_dims] - previous))
                if video is not None:
                    video.capture(env, observation, info, step + 1, collisions, terminated, truncated,
                                  pick_lift=pick_lift_height is not None)
                if terminated or truncated:
                    break
            error = observation["achieved_goal"] - observation["desired_goal"]
            row = {
                "scenario": reset_info["scenario_id"], "success": bool(info["success"]),
                "scene": reset_info.get("scene"), "steps": step + 1, "return": total,
                "object_id": reset_info.get("object_id"),
                "target_in_range": info.get("target_in_range"),
                "collisions": collisions, "failed_actions": failed_actions, "timeout": bool(truncated),
                "physical_failure": bool(info.get("physical_failure")),
                "physical_failure_reason": info.get("physical_failure_reason"),
                "simulator_calls": simulator_calls, "path_length_m": path_length,
                "reset_simulator_calls": reset_info.get("reset_simulator_calls", 0),
                "final_position_error_m": float(np.linalg.norm(error[:position_dims])),
            }
            if task is Task.NAVIGATION:
                row["final_yaw_error_deg"] = float(abs(np.rad2deg(wrap_angle(error[2]))))
            if task is Task.PLACEMENT:
                row.update(picked=bool(info["picked"]), released=bool(info["released"]), held_at_end=bool(info["held"]))
            if "object_rise_m" in info:
                row.update(object_rise_m=info["object_rise_m"], held_at_end=info["held"])
            if pick_lift_height is not None:
                row["pick_lift"] = pick_and_lift(env, pick_lift_height, video=video) if row["success"] else {
                    "attempted": False, "picked": False, "success": False, "failure_reason": "reach_failed",
                }
            rows.append(row)
    finally:
        actor.train(was_training)
    summary = {
        "episodes": episodes, "success_rate": float(np.mean([row["success"] for row in rows])),
        "timeout_rate": float(np.mean([row["timeout"] for row in rows])),
        "physical_failure_rate": float(np.mean([row["physical_failure"] for row in rows])),
        "collision_episode_rate": float(np.mean([row["collisions"] > 0 for row in rows])),
        "simulator_calls": sum(row["simulator_calls"] for row in rows),
        "reset_simulator_calls": sum(row["reset_simulator_calls"] for row in rows),
        **{
            f"mean_{key}": float(np.mean([row[key] for row in rows]))
            for key in ("return", "steps", "collisions", "failed_actions", "path_length_m", "final_position_error_m")
        },
        "results": rows,
    }
    if task is Task.NAVIGATION:
        summary["mean_final_yaw_error_deg"] = float(np.mean([row["final_yaw_error_deg"] for row in rows]))
    if task is Task.PLACEMENT:
        summary.update(
            pickup_rate=float(np.mean([row["picked"] for row in rows])),
            release_rate=float(np.mean([row["released"] for row in rows])),
        )
    target_range = [row["target_in_range"] for row in rows if row["target_in_range"] is not None]
    if target_range:
        summary["target_in_range_rate"] = float(np.mean(target_range))
    if "object_rise_m" in rows[0]:
        summary["mean_object_rise_m"] = float(np.mean([row["object_rise_m"] for row in rows]))
        summary["held_at_end_rate"] = float(np.mean([row["held_at_end"] for row in rows]))
    if pick_lift_height is not None:
        stages = [row["pick_lift"] for row in rows]
        successes = sum(stage["success"] for stage in stages)
        summary["pick_lift"] = {
            "requested_rise_m": pick_lift_height, "attempts": sum(stage["attempted"] for stage in stages),
            "pickups": sum(stage["picked"] for stage in stages), "successes": successes,
            "success_rate": successes / episodes,
        }
    return summary


def load_evaluation_actor(checkpoint, device):
    import torch
    from mobile_qmp_her.algorithms.discrete_sac import network
    from mobile_qmp_her.train import RunConfig

    if device == "cpu":
        torch.set_num_threads(1)
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model = saved["learner"]
    if "action_dims" in model:
        from mobile_qmp_her.algorithms.continuous_sac import GaussianActor

        actor = GaussianActor(model["input_size"], model["action_dims"], model["hidden_sizes"]).to(device)
    else:
        actor = network(model["input_size"], model["action_count"], model["hidden_sizes"]).to(device)
    actor.load_state_dict(model["actor"])
    config = RunConfig(**saved["run"]["config"])
    if config.validation_every:
        manifest_hash = sha256(Path(config.manifest).read_bytes()).hexdigest()
        if manifest_hash != saved["run"]["manifest_sha256"]:
            raise ValueError("The scenario manifest differs from the one recorded at training")
    return actor, model.get("legal_actions"), config


def evaluate(checkpoint, *, episodes=20, seed=2026, device="cpu", split=None, backend=None,
             scenario_id=None, video=None, manifest=None, pick_lift_height=None):
    actor, legal_actions, config = load_evaluation_actor(checkpoint, device)
    if pick_lift_height is not None:
        if not np.isfinite(pick_lift_height) or pick_lift_height <= 0:
            raise ValueError("Pick-and-lift height must be a positive finite distance in meters")
        if not config.require_object_contact or config.lift_height_m is not None:
            raise ValueError("Pick-and-lift evaluation requires an object-reaching checkpoint")
    if manifest is not None and config.task == "toy":
        raise ValueError("An alternate manifest requires a simulator task")
    config = replace(config, split=split or config.split, backend=backend or config.backend,
                     manifest=str(manifest) if manifest is not None else config.manifest, validation_every=0)
    if video is not None and (config.task == "toy" or config.backend == "headless"):
        raise ValueError("Video recording requires an AI2-THOR renderer (window or cloud)")
    env = config.factory()(0)
    try:
        summary = evaluate_actor(
            env, actor, legal_actions, episodes=episodes, seed=seed, device=device,
            scenario_id=scenario_id, video=video, pick_lift_height=pick_lift_height,
        )
        if manifest is not None:
            return {"split": config.split, "manifest": config.manifest,
                    "manifest_sha256": sha256(Path(config.manifest).read_bytes()).hexdigest(), **summary}
        return {"split": config.split, **summary}
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    count = parser.add_mutually_exclusive_group()
    count.add_argument("--episodes", type=int)
    count.add_argument("--all-scenarios", action="store_true")
    count.add_argument("--scenario-id", help="record or evaluate one named scenario from the split")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--split")
    parser.add_argument("--manifest", type=Path, help="explicit alternate evaluation benchmark")
    parser.add_argument("--backend", choices=("headless", "window", "cloud"))
    parser.add_argument("--pick-lift-height", type=float, metavar="METERS",
                        help="script pickup and lift by this height after reaching succeeds")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--video", type=Path, help="save evaluation frames as an MP4 using ffmpeg")
    parser.add_argument("--video-fps", type=int, default=6, help="policy steps per second in the replay")
    parser.add_argument("--camera", type=float, nargs=6, metavar="COORD",
                        help="external camera world position followed by its world look-at point")
    args = parser.parse_args()
    if args.camera and not args.video:
        parser.error("--camera requires --video")
    episodes = args.episodes if args.episodes is not None else (1 if args.video else 20)
    settings = dict(
        episodes=None if args.all_scenarios else episodes, seed=args.seed, device=args.device,
        split=args.split, backend=args.backend, scenario_id=args.scenario_id, manifest=args.manifest,
        pick_lift_height=args.pick_lift_height,
    )
    if args.video:
        from mobile_qmp_her.evaluation_video import record_video

        settings["backend"] = args.backend or "window"
        with record_video(args.video, fps=args.video_fps, camera=args.camera) as video:
            output = evaluate(args.checkpoint, video=video, **settings)
    else:
        output = evaluate(args.checkpoint, **settings)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(output, stream, indent=2)
    print(json.dumps({key: value for key, value in output.items() if key != "results"}))


if __name__ == "__main__":
    main()
