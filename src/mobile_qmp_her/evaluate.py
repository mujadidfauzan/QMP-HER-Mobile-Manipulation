"""Evaluate an M0/M1 checkpoint using only the target actor."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from mobile_qmp_her.train import RunConfig


def evaluate(checkpoint, *, episodes=20, seed=2026, device="cpu", split=None, backend=None):
    import torch
    from mobile_qmp_her.algorithms.discrete_sac import network

    if episodes < 1:
        raise ValueError("episodes must be positive")
    if device == "cpu":
        torch.set_num_threads(1)
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model = saved["learner"]
    actor = network(model["input_size"], model["action_count"], model["hidden_sizes"]).to(device)
    actor.load_state_dict(model["actor"])
    actor.eval()
    legal_actions = torch.as_tensor(model["legal_actions"], dtype=torch.long, device=device)
    config = RunConfig(**saved["run"]["config"])
    config = replace(config, split=split or config.split, backend=backend or config.backend)
    env = config.factory()(0)
    rows = []
    try:
        for index in range(episodes):
            options = None
            if config.task != "toy":
                options = {"scenario_id": env.scenarios[index % len(env.scenarios)].id}
            observation, reset_info = env.reset(seed=seed + index, options=options)
            total = 0.0
            for step in range(env.horizon):
                inputs = env.goal_spec.policy_input(observation)
                with torch.inference_mode():
                    logits = actor(torch.from_numpy(inputs).to(device))
                    action = int(legal_actions[logits[legal_actions].argmax()].item())
                observation, reward, terminated, truncated, info = env.step(action)
                total += reward
                if terminated or truncated:
                    break
            rows.append({
                "scenario": reset_info["scenario_id"], "success": bool(info["success"]),
                "steps": step + 1, "return": total,
            })
    finally:
        env.close()
    return {"episodes": episodes, "success_rate": float(np.mean([row["success"] for row in rows])), "results": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--split")
    parser.add_argument("--backend", choices=("headless", "window", "cloud"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = evaluate(args.checkpoint, episodes=args.episodes, seed=args.seed, device=args.device, split=args.split, backend=args.backend)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(output, stream, indent=2)
    print(json.dumps({"episodes": output["episodes"], "success_rate": output["success_rate"]}))


if __name__ == "__main__":
    main()
