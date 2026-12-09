"""A reproducible simulator trajectory using the policy action space."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from mobile_qmp_her.envs.mobile_pick_place_env import MobilePickPlaceEnv
from mobile_qmp_her.envs.task_sampler import load_scenarios
from mobile_qmp_her.envs.thor_controller import Action, ThorConfig, UNITY_COMMIT
from mobile_qmp_her.goals import Task

ACTIONS = (
    [Action.FORWARD] * 2 + [Action.WRIST_Y_DOWN] * 3 + [Action.PICKUP]
    + [Action.WRIST_Y_UP] * 3 + [Action.RIGHT] * 6 + [Action.FORWARD] * 7
    + [Action.RIGHT] * 6 + [Action.WRIST_Z_UP] + [Action.WRIST_Y_DOWN] * 3
    + [Action.RELEASE]
)


def rollout(env):
    observation, info = env.reset(seed=0)
    trace = [{"step": 0, "info": info, "observation": {k: v.tolist() for k, v in observation.items()}}]
    start = perf_counter()
    for action in ACTIONS:
        observation, reward, terminated, truncated, info = env.step(action)
        trace.append({
            "step": len(trace),
            "action": int(action),
            "action_name": action.name,
            "reward": reward,
            "terminated": terminated,
            "truncated": truncated,
            "info": info,
            "observation": {k: v.tolist() for k, v in observation.items()},
        })
        if terminated or truncated:
            break
    return trace, perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="manifests/pilot.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--backend", default="headless", choices=("headless", "window", "cloud"))
    args = parser.parse_args()
    scenarios = load_scenarios(args.manifest, Task.PLACEMENT, "pilot", unity_commit=UNITY_COMMIT)
    env = MobilePickPlaceEnv(scenarios, ThorConfig(backend=args.backend))
    try:
        trace, elapsed = rollout(env)
    finally:
        env.close()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(trace, stream, indent=2)
    last = trace[-1]
    calls = sum(entry["info"]["simulator_calls"] for entry in trace[1:])
    print(json.dumps({
        "scenario": last["info"]["scenario_id"], "success": last["info"]["success"],
        "final_achieved_goal": last["observation"]["achieved_goal"],
        "decisions": len(trace) - 1, "simulator_calls": calls,
        "seconds": elapsed, "decisions_per_second": (len(trace) - 1) / elapsed,
    }))
    if not last["info"]["success"]:
        for entry in trace[1:]:
            if not entry["info"]["action_success"] or entry["action_name"] == "RELEASE":
                print(entry["step"], entry["action_name"], entry["info"]["action_error"], entry["info"])
        raise SystemExit(1)


if __name__ == "__main__":
    main()
