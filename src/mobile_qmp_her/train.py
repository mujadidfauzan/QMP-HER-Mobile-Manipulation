"""Train SAC baselines or the M4 QMP-HER placement policy."""

import argparse
from collections import deque
from contextlib import nullcontext
from dataclasses import asdict, dataclass, fields, replace
from hashlib import sha256
import gzip
import json
from pathlib import Path
import platform
from time import perf_counter
from uuid import uuid4

import numpy as np

from mobile_qmp_her.algorithms.replay import EpisodeReplay
from mobile_qmp_her.collector import CollectorError, ParallelCollector
from mobile_qmp_her.envs.factory import EnvironmentFactory
from mobile_qmp_her.envs.thor_controller import ThorConfig, UNITY_COMMIT
from mobile_qmp_her.evaluate import evaluate_actor
from mobile_qmp_her.goals import Task

METHODS = ("M0", "M1", "M4")


@dataclass(frozen=True)
class RunConfig:
    task: str = "toy"
    method: str = "M1"
    device: str = "cpu"
    seed: int = 11
    num_envs: int = 1
    startup_batch: int = 8
    backend: str = "headless"
    manifest: str = "manifests/pilot.json"
    split: str = "pilot"
    steps: int = 1600
    horizon: int | None = None
    timeout: float = 90
    warmup: int = 64
    batch_size: int = 64
    hidden_sizes: tuple[int, ...] = (64, 64)
    replay_capacity: int = 4000
    utd: float = 0.25
    her_probability: float = 0.8
    placement_only: bool = False
    learning_rate: float = 3e-4
    gamma: float = 0.99
    alpha: float = 0.05
    tau: float = 0.005
    log_every: int = 512
    validation_every: int = 0
    action_mode: str = "discrete"
    console_format: str = "human"
    action_gain_jitter: float = 0.0
    require_object_contact: bool = False
    reaching_position_tolerance_m: float | None = None
    lift_height_m: float | None = None
    nav_checkpoint: str | None = None
    reach_checkpoint: str | None = None
    exploration_probability: float = 0.0
    primitive_until: int | None = None
    primitive_mix_until: int | None = None

    def __post_init__(self):
        if self.task not in ("toy", "navigation", "reaching", "placement") or self.method not in METHODS:
            raise ValueError("Unknown task or training method")
        if self.method == "M4" and (
            self.task != "placement" or self.action_mode != "discrete"
            or not self.nav_checkpoint or not self.reach_checkpoint
        ):
            raise ValueError("M4 requires discrete placement and both primitive checkpoints")
        if self.method != "M4" and (self.nav_checkpoint or self.reach_checkpoint):
            raise ValueError("Primitive checkpoints require method M4")
        if self.primitive_until is not None and (self.method != "M4" or self.primitive_until < 0):
            raise ValueError("Primitive cutoff requires M4 and a nonnegative transition count")
        if self.primitive_mix_until is not None and (
            self.method != "M4" or self.primitive_mix_until <= self.warmup
            or (self.primitive_until is not None and self.primitive_mix_until > self.primitive_until)
        ):
            raise ValueError("Primitive mix requires M4 and must end after warm-up and within the assistance period")
        if not 0 <= self.exploration_probability <= 1 or (self.exploration_probability and self.action_mode != "discrete"):
            raise ValueError("Post-warm-up random exploration requires discrete actions and a probability in [0, 1]")
        if min(self.steps, self.num_envs, self.batch_size, self.replay_capacity, self.log_every) < 1:
            raise ValueError("Training sizes must be positive")
        if self.seed < 0 or self.warmup < 0 or self.utd < 0 or self.alpha < 0 or not 0 < self.tau <= 1:
            raise ValueError("Invalid seed, warm-up, update ratio, entropy coefficient or tau")
        if self.placement_only and self.task != "placement":
            raise ValueError("Placement-only relabeling requires the placement task")
        if self.validation_every < 0 or (self.validation_every and (self.task == "toy" or self.split not in ("train", "pilot"))):
            raise ValueError("Periodic evaluation requires a THOR train or pilot split and a positive interval")
        if self.action_mode not in ("discrete", "continuous") or self.console_format not in ("human", "json"):
            raise ValueError("Unknown action mode or console format")
        if self.action_mode == "continuous" and (self.task not in ("navigation", "reaching") or self.alpha <= 0):
            raise ValueError("Continuous SAC requires a primitive task and positive initial alpha")
        if not 0 <= self.action_gain_jitter < 1 or (self.action_gain_jitter and self.action_mode != "continuous"):
            raise ValueError("Action gain jitter must be in [0, 1) and requires continuous actions")
        if self.require_object_contact and (self.action_mode != "continuous" or self.task != "reaching"):
            raise ValueError("Object contact requires continuous stationary reaching")

    def factory(self, output=None, *, primitive_context=False):
        log_dir = str(output / "unity") if output is not None and self.task != "toy" else None
        return EnvironmentFactory(
            task=self.task, manifest=self.manifest, split=self.split,
            simulator=ThorConfig(backend=self.backend, log_dir=log_dir), horizon=self.horizon, gamma=self.gamma,
            continuous=self.action_mode == "continuous",
            action_gain_jitter=self.action_gain_jitter if self.split == "train" else 0.0,
            require_object_contact=self.require_object_contact,
            reaching_position_tolerance_m=self.reaching_position_tolerance_m,
            lift_height_m=self.lift_height_m, primitive_context=primitive_context,
        )


def episode_metrics(episode, placement):
    steps = episode.transitions
    last = steps[-1]
    result = {
        "episode_id": episode.key, "success": last.reward == 0.0, "steps": len(steps),
        "return": sum(step.reward for step in steps), "physical_failure": last.physical_failure,
        "truncated": last.truncated,
        "scenario": last.scenario_id, "collisions": sum(step.collision for step in steps),
        "failed_actions": sum(not step.action_success for step in steps),
    }
    if last.action_gains is not None:
        result["action_gains"] = last.action_gains
    if placement:
        for kind in ("pickup", "release"):
            result[f"first_{kind}_step"] = next(
                (i for i, step in enumerate(steps, 1) if getattr(step, kind + "_event")), None
            )
        states = episode.achieved_states
        result["max_object_displacement_m"] = float(np.linalg.norm(states[:, :3] - states[0, :3], axis=1).max())
        result["first_valid_placement_step"] = next((i for i, state in enumerate(states[1:], 1) if state[4] == 1), None)
    return result


def train(config, output):
    # Spawned simulator workers import this module without importing Torch.
    import torch
    from importlib.metadata import version
    from mobile_qmp_her.train_report import report_progress, report_validation

    torch.manual_seed(config.seed)
    if config.device == "cpu":
        torch.set_num_threads(1)
    rng = np.random.default_rng(config.seed)
    mix_rng = np.random.default_rng(np.random.SeedSequence(config.seed, spawn_key=(2,)))
    factory = config.factory(output, primitive_context=config.method == "M4")
    prototype = factory(0)
    goal_spec = prototype.goal_spec
    action_shape = prototype.action_space.shape
    legal_actions = prototype.legal_actions
    input_size = prototype.observation_space["observation"].shape[0] + goal_spec.feature_size
    if config.replay_capacity < max(prototype.horizon, config.batch_size):
        raise ValueError("Replay capacity must fit one full episode and one training batch")
    prototype.close()
    validation_env = None
    evaluation_split = "pilot" if config.split == "pilot" else "validation"
    if config.validation_every:
        validation_config = replace(config, split=evaluation_split, validation_every=0)
        validation_env = validation_config.factory(output / "validation")(0)
    settings = dict(
        device=config.device, hidden_sizes=config.hidden_sizes,
        learning_rate=config.learning_rate, gamma=config.gamma, alpha=config.alpha, tau=config.tau,
    )
    if action_shape:
        from mobile_qmp_her.algorithms.continuous_sac import ContinuousSAC

        learner = ContinuousSAC(input_size, action_shape[0], **settings)
    else:
        from mobile_qmp_her.algorithms.discrete_sac import DiscreteSAC

        learner = DiscreteSAC(input_size, prototype.action_space.n, legal_actions, **settings)
    q_switch = None
    if config.method == "M4":
        from mobile_qmp_her.algorithms.q_switch import QSwitch, at_approach_pose

        q_switch = QSwitch(config.nav_checkpoint, config.reach_checkpoint, learner)
    replay = EpisodeReplay(
        goal_spec, config.replay_capacity, config.seed,
        her_probability=config.her_probability if config.method != "M0" else 0.0,
        placement_only=config.placement_only,
    )
    output.mkdir(parents=True, exist_ok=False)
    run_id = uuid4().hex
    manifest_hash = sha256(Path(config.manifest).read_bytes()).hexdigest() if config.task != "toy" else None
    provenance = {
        "run_id": run_id, "config": asdict(config), "python": platform.python_version(),
        "platform": platform.platform(), "processor": platform.processor(),
        "gpu": torch.cuda.get_device_name(learner.device) if learner.device.type == "cuda" else None,
        "versions": {name: version(name) for name in ("ai2thor", "gymnasium", "numpy", "torch")},
        "unity_commit": UNITY_COMMIT if config.task != "toy" else None,
        "manifest_sha256": manifest_hash,
    }
    if q_switch is not None:
        provenance["primitives"] = q_switch.provenance
    (output / "run.json").write_text(json.dumps(provenance, indent=2) + "\n")
    if config.console_format == "human":
        print(
            f"[setup] {config.task} | SAC {config.action_mode} | {config.method} | seed {config.seed}"
            f" | {config.num_envs} envs | {config.backend} | {learner.device}"
            + (f" | action gain ±{config.action_gain_jitter:.0%}"
               if config.split == "train" and config.action_gain_jitter else "")
            + f" | {output}",
            flush=True,
        )
    updates = complete_episodes = 0
    exploratory_transitions = 0
    q_switch_seconds = 0.0
    update_credit = 0.0
    next_log = config.log_every
    next_validation = config.validation_every
    best_validation = None
    last_losses = {}
    recent = deque(maxlen=100)
    latencies = deque(maxlen=4096)
    validation_seconds = 0.0
    startup = perf_counter()
    primitive_until = config.steps if config.primitive_until is None else config.primitive_until
    trace_context = (gzip.open(output / "action_selection.jsonl.gz", "xt", compresslevel=1, encoding="utf-8")
                     if q_switch is not None else nullcontext())
    with (
        trace_context as action_log,
        ParallelCollector(
            factory, config.num_envs, seed=config.seed, run_id=run_id,
            startup_batch=config.startup_batch, timeout=config.timeout,
        ) as collector,
        (output / "progress.jsonl").open("x", encoding="utf-8") as logs,
        (output / "episodes.jsonl").open("x", encoding="utf-8") as episode_log,
    ):
        start = perf_counter()
        while collector.accepted < config.steps:
            before = collector.accepted
            count = min(config.num_envs, config.steps - before)
            random_count = min(count, max(0, config.warmup - before))
            decisions = {}
            if action_shape:
                actions = np.empty((count, *action_shape), dtype=np.float32)
                actions[:random_count] = rng.uniform(-1, 1, size=(random_count, *action_shape))
            else:
                actions = np.empty(count, dtype=np.int64)
                actions[:random_count] = rng.choice(legal_actions, size=random_count)
            if random_count < count:
                observations = collector.observations[random_count:count]
                inputs = np.stack([goal_spec.policy_input(state) for state in observations])
                policy_actions = learner.act(inputs)
                explored = np.zeros(len(policy_actions), dtype=bool)
                if config.exploration_probability:
                    explored = rng.random(len(policy_actions)) < config.exploration_probability
                    policy_actions[explored] = rng.choice(legal_actions, size=int(explored.sum()))
                    exploratory_transitions += int(explored.sum())
                if q_switch is not None:
                    transitions = before + random_count + 1 + np.arange(len(policy_actions))
                    eligible = (transitions <= primitive_until) & ~explored
                    early = transitions <= (config.primitive_mix_until or 0)
                    early_indices = np.flatnonzero(eligible & early)
                    eligible[early_indices] = mix_rng.random(len(early_indices)) < 0.5
                    indices = np.flatnonzero(eligible)
                    if indices.size:
                        switch_start = perf_counter()
                        selected, trace = q_switch.select(
                            [observations[i] for i in indices],
                            [collector.infos[random_count + i] for i in indices],
                            inputs[indices], policy_actions[indices], primitive_only=early[indices],
                        )
                        policy_actions[indices] = selected
                        decisions.update((random_count + int(i), entry)
                                         for i, entry in zip(indices, trace))
                        q_switch_seconds += perf_counter() - switch_start
                    for i in np.flatnonzero(explored):
                        decisions[random_count + int(i)] = {"mode": "random_exploration"}
                actions[random_count:] = policy_actions
            collect_start = perf_counter()
            result = collector.collect(actions)
            latencies.append(perf_counter() - collect_start)
            if action_log is not None:
                action_log.writelines(
                    json.dumps({
                        "transition": before + i + 1, "worker": info["worker_id"],
                        "episode": info["episode_id"], "step": info["step_id"],
                        "scenario": info["scenario_id"], "action": int(actions[i]),
                        "at_source_after_step": bool(at_approach_pose(
                            np.array([info["base_position"][0], info["base_position"][2], np.deg2rad(info["base_yaw_deg"])]),
                            np.asarray(info["source_approach"]),
                        )),
                        "pickup_event": info["pickup_event"],
                        **decisions.get(i, {"mode": "warmup" if i < random_count else "target_actor"}),
                    }, separators=(",", ":")) + "\n"
                    for i, info in enumerate(result.infos)
                )
            for episode in result.episodes:
                replay.add(episode)
                complete_episodes += 1
                metrics = episode_metrics(episode, goal_spec.task is Task.PLACEMENT)
                recent.append(metrics)
                episode_log.write(json.dumps(metrics) + "\n")
            if len(replay) >= config.batch_size:
                eligible = max(0, collector.accepted - max(before, config.warmup))
                update_credit += config.utd * eligible
                while update_credit >= 1.0 - 1e-12:
                    last_losses = learner.update(replay.sample(config.batch_size))
                    if not all(np.isfinite(loss) for loss in last_losses.values()):
                        raise FloatingPointError(f"Non-finite SAC loss at step {collector.accepted}")
                    updates += 1
                    update_credit = max(0.0, update_credit - 1.0)
            if collector.accepted >= next_log or collector.accepted == config.steps:
                elapsed = perf_counter() - start
                progress = {
                    "transitions": collector.accepted, "simulator_calls": collector.simulator_calls,
                    "reset_simulator_calls": collector.reset_simulator_calls,
                    "startup_seconds": start - startup, "seconds": elapsed,
                    "steps_per_second": collector.accepted / elapsed, "updates_per_second": updates / elapsed,
                    "collection_p50_ms": float(np.percentile(latencies, 50)) * 1000,
                    "collection_p95_ms": float(np.percentile(latencies, 95)) * 1000,
                    "updates": updates, "rollout_window_episodes": len(recent),
                    "recent_success": float(np.mean([episode["success"] for episode in recent])) if recent else None,
                    "episodes": complete_episodes, "partial_transitions": sum(map(len, collector.episode_steps)),
                    "replay_transitions": len(replay), "her_requested": replay.requested,
                    "her_accepted": replay.accepted, "her_positive": replay.positive,
                    "her_unchanged_placement_goals": replay.unchanged_placement_goals,
                    "her_unique_placement_goal_bins": len(replay.placement_goal_bins), **last_losses,
                }
                progress.update({
                    f"recent_mean_{key}": float(np.mean([episode[key] for episode in recent])) if recent else None
                    for key in ("return", "steps", "collisions", "failed_actions", "truncated")
                })
                progress["validation_seconds"] = validation_seconds
                if goal_spec.task is Task.PLACEMENT:
                    for kind in ("pickup", "release"):
                        progress[f"recent_{kind}_rate"] = (float(np.mean([
                            episode[f"first_{kind}_step"] is not None for episode in recent
                        ])) if recent else None)
                if q_switch is not None or config.exploration_probability:
                    progress["exploratory_transitions"] = exploratory_transitions
                if q_switch is not None:
                    progress["q_switch"] = {**q_switch.metrics(), "seconds": q_switch_seconds}
                progress["eta_seconds"] = (config.steps - collector.accepted) / progress["steps_per_second"]
                line = json.dumps(progress)
                logs.write(line + "\n")
                logs.flush()
                if action_log is not None:
                    action_log.flush()
                report_progress(config, progress)
                next_log = (collector.accepted // config.log_every + 1) * config.log_every
            if validation_env is not None and (
                collector.accepted == config.steps or (updates and collector.accepted >= next_validation)
            ):
                validation_start = perf_counter()
                try:
                    metrics = evaluate_actor(
                        validation_env, learner.actor, learner.legal_actions, episodes=None, seed=2026, device=learner.device,
                    )
                finally:
                    validation_env.close()
                score = (
                    metrics["success_rate"], metrics["mean_return"], -metrics["mean_collisions"],
                    -metrics["mean_final_position_error_m"],
                )
                validation = {
                    "split": evaluation_split, "seed": 2026, "transitions": collector.accepted,
                    "updates": updates, "seconds": perf_counter() - validation_start,
                    "selected": best_validation is None or score > best_validation, **metrics,
                }
                validation_seconds += validation["seconds"]
                if validation["selected"]:
                    best_validation = score
                    scratch = output / "best-actor.tmp"
                    torch.save({"learner": learner.actor_checkpoint(), "run": provenance, "validation": validation}, scratch)
                    scratch.replace(output / "best-actor.pt")
                with (output / "validation.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(validation) + "\n")
                report_validation(config, validation)
                next_validation = (collector.accepted // config.validation_every + 1) * config.validation_every
    if q_switch is not None:
        q_switch.verify_frozen()
    checkpoint = {
        "learner": learner.checkpoint(), "run": provenance, "progress": progress,
        "torch_rng": torch.get_rng_state(), "numpy_rng": rng.bit_generator.state,
    }
    if learner.device.type == "cuda":
        checkpoint["cuda_rng"] = torch.cuda.get_rng_state_all()
    scratch = output / "checkpoint.tmp"
    torch.save(checkpoint, scratch)
    scratch.replace(output / "checkpoint.pt")
    if config.console_format == "human":
        print(f"[done] {config.steps:,} transitions | saved {output / 'checkpoint.pt'}", flush=True)
    return progress


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", choices=("toy", "navigation", "reaching", "placement"))
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--device")
    parser.add_argument("--manifest")
    parser.add_argument("--split")
    parser.add_argument("--backend", choices=("headless", "window", "cloud"))
    parser.add_argument("--action-mode", choices=("discrete", "continuous"))
    parser.add_argument("--console-format", choices=("human", "json"))
    for key in (
        "seed", "num_envs", "startup_batch", "steps", "horizon", "warmup", "batch_size",
        "replay_capacity", "log_every", "validation_every",
    ):
        parser.add_argument("--" + key.replace("_", "-"), type=int)
    parser.add_argument("--utd", type=float)
    parser.add_argument("--action-gain-jitter", type=float)
    parser.add_argument("--exploration-probability", type=float)
    parser.add_argument("--primitive-until", type=int, help="Last global transition eligible for Q-switch (M4)")
    parser.add_argument("--primitive-mix-until", type=int, help="Last transition of the 50:50 primitive-Q/actor phase after exploration")
    parser.add_argument("--nav-checkpoint")
    parser.add_argument("--reach-checkpoint")
    return parser.parse_args()


if __name__ == "__main__":
    args = arguments()
    settings = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
    settings.update({
        field.name: getattr(args, field.name) for field in fields(RunConfig)
        if getattr(args, field.name, None) is not None
    })
    try:
        train(RunConfig(**settings), args.output)
    except CollectorError as error:
        (args.output / "collector_error.json").write_text(json.dumps({"error": str(error)}, indent=2) + "\n")
        raise
