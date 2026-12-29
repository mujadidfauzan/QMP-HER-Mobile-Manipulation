"""Compact terminal summaries backed by the trainer's structured JSONL logs."""

import json


def percentage(value):
    return f"{value:.1%}" if value is not None else "-"


def decimal(value):
    return f"{value:.2f}" if value is not None else "-"


def duration(seconds):
    minutes, seconds = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:d}h {minutes:02d}m {seconds:02d}s" if hours else f"{minutes:d}m {seconds:02d}s"


def report_progress(config, row):
    if config.console_format == "json":
        print(json.dumps(row), flush=True)
        return
    done = row["transitions"]
    recent = row["rollout_window_episodes"]
    print(
        f"[train] {config.task} | {done:,}/{config.steps:,} transitions ({done / config.steps:.1%})"
        f" | {row['steps_per_second']:.1f} trans/s | ETA {duration(row['eta_seconds'])}\n"
        f"  rollout ({recent} ep): success {percentage(row['recent_success'])}"
        f" | return {decimal(row['recent_mean_return'])} | length {decimal(row['recent_mean_steps'])}"
        f" | collisions/ep {decimal(row['recent_mean_collisions'])}"
        f" | timeout {percentage(row['recent_mean_truncated'])}\n"
        + (f"  placement: pickup {percentage(row['recent_pickup_rate'])}"
           f" | release {percentage(row['recent_release_rate'])}\n" if "recent_pickup_rate" in row else "")
        + f"  learner: {row['updates']:,} updates | critic {decimal(row.get('critic_loss'))}"
        f" | actor {decimal(row.get('actor_loss'))} | replay {row['replay_transitions']:,}"
        + (f" | HER positive {row['her_positive'] / row['her_accepted']:.1%}" if row["her_accepted"] else "")
        + (f" | alpha {row['entropy_temperature']:.3g}" if "entropy_temperature" in row else ""),
        flush=True,
    )
    if "q_switch" in row:
        q_switch = row["q_switch"]
        print(
            f"  Q-switch: {q_switch['decisions']:,} decisions | candidate coverage {percentage(q_switch['candidate_coverage'])}"
            f" | full-action agreement {percentage(q_switch['full_greedy_agreement'])}"
            f" | random exploration {row['exploratory_transitions']:,}",
            flush=True,
        )


def report_validation(config, row):
    if config.console_format == "json":
        print(json.dumps({"validation": {key: value for key, value in row.items() if key != "results"}}), flush=True)
        return
    successes = sum(episode["success"] for episode in row["results"])
    print(
        f"[{'pilot eval' if row['split'] == 'pilot' else 'validation'}] {row['transitions']:,} transitions"
        f" | success {successes}/{row['episodes']}"
        f" ({row['success_rate']:.1%}) | return {row['mean_return']:.2f}"
        f" | collision episodes {row['collision_episode_rate']:.1%} | timeout {row['timeout_rate']:.1%}"
        f" | goal error {row['mean_final_position_error_m'] * 100:.1f} cm"
        f" | {duration(row['seconds'])}"
        + (f" | pickup {percentage(row['pickup_rate'])} | release {percentage(row['release_rate'])}"
           if "pickup_rate" in row else "")
        + (" | saved best-actor.pt" if row["selected"] else ""),
        flush=True,
    )
