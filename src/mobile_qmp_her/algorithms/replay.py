"""Episode replay with same-episode future HER and explicit bootstrap semantics."""

from collections import deque
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from mobile_qmp_her.goals import Task


def snapshot(observation):
    immutable = {}
    for key, value in observation.items():
        copy = np.array(value, dtype=np.float32, copy=True)
        copy.setflags(write=False)
        immutable[key] = copy
    return immutable


@dataclass(frozen=True)
class Transition:
    observation: dict
    action: int | np.ndarray
    reward: float
    next_observation: dict
    terminated: bool
    truncated: bool
    physical_failure: bool = False
    object_id: str | None = None
    pickup_event: bool = False
    release_event: bool = False
    collision: bool = False
    action_success: bool = True
    scenario_id: str | None = None
    action_gains: tuple[float, ...] | None = None


@dataclass(frozen=True)
class Episode:
    key: tuple
    transitions: tuple[Transition, ...]

    @cached_property
    def achieved_states(self):
        states = [step.observation["achieved_goal"] for step in self.transitions]
        states.append(self.transitions[-1].next_observation["achieved_goal"])
        result = np.stack(states)
        result.setflags(write=False)
        return result


@dataclass(frozen=True)
class ReplaySample:
    observation: np.ndarray
    action: int | np.ndarray
    reward: float
    next_observation: np.ndarray
    bootstrap: bool
    relabeled: bool


def encode_transition(goal_spec, step, *, relabeled_goal=None):
    goal = step.observation["desired_goal"]
    reward, terminated = step.reward, step.terminated
    if relabeled_goal is not None:
        goal = relabeled_goal
        reward, terminated = goal_spec.outcome(
            step.next_observation["achieved_goal"], goal, physical_failure=step.physical_failure
        )
    return ReplaySample(
        goal_spec.policy_input(step.observation, goal),
        step.action,
        float(reward),
        goal_spec.policy_input(step.next_observation, goal),
        not terminated,
        relabeled_goal is not None,
    )


class EpisodeReplay:
    def __init__(self, goal_spec, capacity, seed, her_probability=0.8, *, placement_only=False):
        if capacity < 1 or not 0 <= her_probability <= 1:
            raise ValueError("Invalid replay capacity or HER probability")
        self.goal_spec = goal_spec
        self.slots = [None] * capacity
        self.rng = np.random.default_rng(seed)
        self.her_probability = her_probability
        self.placement_only = placement_only
        self.episodes = deque()
        self.keys = set()
        self.start = self.end = 0
        self.requested = self.accepted = self.positive = 0
        self.unchanged_placement_goals = 0
        self.placement_goal_bins = set()

    def __len__(self):
        return self.end - self.start

    def add(self, episode):
        steps = episode.transitions
        if not steps or len(steps) > len(self.slots):
            raise ValueError("Replay requires a complete episode that fits in capacity")
        if episode.key in self.keys:
            raise ValueError(f"Duplicate episode {episode.key}")
        if any(step.object_id != steps[0].object_id for step in steps):
            raise ValueError("Object identity changed inside the episode")
        if any(step.terminated or step.truncated for step in steps[:-1]):
            raise ValueError("An episode contains an interior boundary")
        if not (steps[-1].terminated or steps[-1].truncated):
            raise ValueError("Episode final observation is missing a boundary")
        while len(self) + len(steps) > len(self.slots):
            old_episode = self.episodes.popleft()
            self.keys.remove(old_episode.key)
            for _ in old_episode.transitions:
                self.slots[self.start % len(self.slots)] = None
                self.start += 1
        for index in range(len(steps)):
            self.slots[self.end % len(self.slots)] = episode, index
            self.end += 1
        self.episodes.append(episode)
        self.keys.add(episode.key)

    def sample_transition(self, episode, index, *, future_index=None):
        step = episode.transitions[index]
        goal = None
        if future_index is not None:
            if not index <= future_index < len(episode.transitions):
                raise ValueError("Future state must follow the action within the same episode")
            self.requested += 1
            future = episode.transitions[future_index].next_observation["achieved_goal"]
            projected = self.goal_spec.project_future(future, placement_only=self.placement_only)
            if projected is not None:
                # Skip transitions already beyond success for this counterfactual goal.
                prefix = episode.achieved_states[: index + 1]
                if not self.goal_spec.success(prefix, projected).any():
                    goal = projected
        sample = encode_transition(self.goal_spec, step, relabeled_goal=goal)
        if sample.relabeled:
            self.accepted += 1
            self.positive += int(sample.reward == 0.0)
            if self.goal_spec.task is Task.PLACEMENT:
                shifted = np.linalg.norm(goal[:3] - episode.achieved_states[0, :3])
                self.unchanged_placement_goals += int(shifted <= 0.01)
                xyz_bin = np.floor(goal[:3] / 0.10).astype(int)
                self.placement_goal_bins.add((*map(int, xyz_bin), int(goal[3])))
        return sample

    def sample(self, batch_size):
        if not len(self) or batch_size < 1:
            raise ValueError("A positive batch size and complete replay episodes are required")
        batch = []
        for slot in self.rng.integers(self.start, self.end, size=batch_size):
            episode, index = self.slots[slot % len(self.slots)]
            future = None
            if self.rng.random() < self.her_probability:
                future = self.rng.integers(index, len(episode.transitions))
            batch.append(self.sample_transition(episode, index, future_index=future))
        return {
            "observations": np.stack([item.observation for item in batch]),
            "actions": np.asarray([item.action for item in batch]),
            "rewards": np.asarray([item.reward for item in batch], dtype=np.float32),
            "next_observations": np.stack([item.next_observation for item in batch]),
            "bootstrap": np.asarray([item.bootstrap for item in batch], dtype=np.float32),
        }
