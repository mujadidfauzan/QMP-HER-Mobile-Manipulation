"""Manifest-based scenarios and explicit split membership."""

from dataclasses import dataclass
from pathlib import Path
import json

from mobile_qmp_her.goals import Task


@dataclass(frozen=True)
class Scenario:
    id: str
    task: Task
    scene: str
    start: tuple[float, float, float]
    yaw_degrees: float
    goal: tuple[float, ...]
    arm_height: float = 0.68
    wrist: tuple[float, float, float] = (0.0, 0.0, 0.35)
    object_id: str | None = None
    supports: tuple[str, ...] = ()
    reference_actions: tuple[int, ...] = ()
    continuous_reference: tuple[tuple[float, ...], ...] = ()
    blocked_reference: tuple[tuple[float, ...], ...] = ()
    obstacle_collider: str | None = None
    source_id: str | None = None
    object_spawn_position: tuple[float, float, float] | None = None
    object_spawn_rotation: tuple[float, float, float] | None = None
    object_reset_position: tuple[float, float, float] | None = None
    object_reset_rotation: tuple[float, float, float] | None = None
    source_approach: tuple[float, float, float] | None = None
    destination_approach: tuple[float, float, float] | None = None


def load_scenarios(path, task, split, *, unity_commit=None):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if unity_commit is not None and data.get("unity_commit") != unity_commit:
        raise ValueError("The manifest was not qualified for the configured Unity build")
    if split not in data["splits"]:
        raise ValueError(f"Unknown split {split}")
    if not data["splits"][split]:
        raise ValueError(f"No qualified episodes in split {split}")
    ids = set()
    split_scenes = {}
    for name, entries in data["splits"].items():
        split_scenes[name] = set()
        for item in entries:
            if item["id"] in ids:
                raise ValueError(f"Duplicate scenario ID {item['id']}")
            ids.add(item["id"])
            split_scenes[name].add(item["scene"])
    for name, scenes in split_scenes.items():
        if any(scenes & other for other_name, other in split_scenes.items() if name != other_name):
            raise ValueError("The manifest shares scenes across splits")
    scenarios = []
    for item in data["splits"][split]:
        if item["task"] != task.value:
            continue
        fields = {
            key: tuple(value) if isinstance(value, list) else value
            for key, value in item.items() if key != "task"
        }
        for key in ("continuous_reference", "blocked_reference"):
            if key in fields:
                fields[key] = tuple(tuple(action) for action in fields[key])
        scenarios.append(Scenario(task=task, **fields))
    if not scenarios:
        raise ValueError(f"No qualified {task.value} episodes in split {split}")
    return tuple(scenarios)
