"""Evaluate the deterministic actor in an M0/M1 checkpoint."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from mobile_qmp_her.goals import Task, wrap_angle


def evaluate_actor(env, actor, legal_actions, *, episodes, seed, device, scenario_id=None, video=None):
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
                    video.capture(env, observation, info, step + 1, collisions, terminated, truncated)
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
    target_range = [row["target_in_range"] for row in rows if row["target_in_range"] is not None]
    if target_range:
        summary["target_in_range_rate"] = float(np.mean(target_range))
    return summary


def evaluate(checkpoint, *, episodes=20, seed=2026, device="cpu", split=None, backend=None,
             scenario_id=None, video=None, manifest=None):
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
    if manifest is not None and config.task == "toy":
        raise ValueError("An alternate manifest requires a simulator task")
    if config.validation_every:
        manifest_hash = sha256(Path(config.manifest).read_bytes()).hexdigest()
        if manifest_hash != saved["run"]["manifest_sha256"]:
            raise ValueError("The scenario manifest differs from the one recorded at training")
    config = replace(config, split=split or config.split, backend=backend or config.backend,
                     manifest=str(manifest) if manifest is not None else config.manifest, validation_every=0)
    if video is not None and (config.task == "toy" or config.backend == "headless"):
        raise ValueError("Video recording requires an AI2-THOR renderer (window or cloud)")
    env = config.factory()(0)
    try:
        summary = evaluate_actor(
            env, actor, model.get("legal_actions"), episodes=episodes, seed=seed, device=device,
            scenario_id=scenario_id, video=video,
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
