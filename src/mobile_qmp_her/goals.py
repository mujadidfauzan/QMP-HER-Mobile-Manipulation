"""Pure goal geometry and reward shared by the simulator, replay and evaluation."""

from dataclasses import dataclass
from enum import Enum

import numpy as np


class Task(str, Enum):
    NAVIGATION = "navigation"
    REACHING = "reaching"
    PLACEMENT = "placement"


def wrap_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def world_to_base(delta, yaw):
    """Rotate a Unity world displacement into x-right, y-up, z-forward."""
    x, y, z = delta
    cosine, sine = np.cos(yaw), np.sin(yaw)
    return np.asarray((cosine * x - sine * z, y, sine * x + cosine * z))


@dataclass(frozen=True)
class GoalSpec:
    task: Task
    position_tolerance: float
    yaw_tolerance: float = np.pi / 12
    support_slots: int = 2
    gamma: float = 0.99
    require_object_contact: bool = False
    reaching_position_tolerance_m: float | None = None

    def __post_init__(self):
        if not 0 < self.gamma < 1 or self.position_tolerance <= 0:
            raise ValueError("Goal tolerance must be positive and gamma must be in (0, 1)")
        if self.require_object_contact and self.task is not Task.REACHING:
            raise ValueError("Hand-sphere object goals require stationary reaching")
        if self.reaching_position_tolerance_m is not None and (
            not self.require_object_contact or not np.isfinite(self.reaching_position_tolerance_m)
            or self.reaching_position_tolerance_m <= 0
        ):
            raise ValueError("A reaching position tolerance must be positive and requires an object goal")

    @property
    def size(self):
        if self.task is Task.PLACEMENT:
            return 5
        return 4 if self.require_object_contact else 3

    @property
    def feature_size(self):
        if self.task is Task.PLACEMENT:
            return 3 + self.support_slots
        return 4 if self.task is Task.NAVIGATION or self.require_object_contact else 3

    def success(self, achieved, desired):
        achieved, desired = np.asarray(achieved), np.asarray(desired)
        if self.task is Task.NAVIGATION:
            distance = np.linalg.norm(achieved[..., :2] - desired[..., :2], axis=-1)
            angle = np.abs(wrap_angle(achieved[..., 2] - desired[..., 2]))
            return (distance <= self.position_tolerance) & (angle <= self.yaw_tolerance)
        distance = np.linalg.norm(achieved[..., :3] - desired[..., :3], axis=-1)
        close = distance <= self.position_tolerance
        if self.task is Task.PLACEMENT:
            return (
                close
                & (achieved[..., 3] >= 1)
                & (achieved[..., 3] == desired[..., 3])
                & (achieved[..., 4] == 1)
                & (desired[..., 4] == 1)
            )
        if self.require_object_contact:
            # Original object goals require overlap and can also enforce a position tolerance.
            overlap = achieved[..., 3] == 1
            if self.reaching_position_tolerance_m is not None:
                overlap = overlap & (distance < self.reaching_position_tolerance_m)
            return np.where(desired[..., 3] == 1, overlap, close)
        return close

    def outcome(self, achieved, desired, *, physical_failure=False):
        success = self.success(achieved, desired) & ~np.asarray(physical_failure, dtype=bool)
        # The horizon is an external collection limit. A physical failure incurs
        # the discounted cost of absorbing failure in the continuing task.
        reward = np.where(physical_failure, -1.0 / (1.0 - self.gamma), np.where(success, 0.0, -1.0))
        return reward, success | physical_failure

    def project_future(self, achieved, *, placement_only=False):
        goal = np.array(achieved, dtype=np.float32, copy=True)
        if not np.isfinite(goal).all():
            return None
        if self.task is Task.PLACEMENT:
            if not 1 <= goal[3] <= self.support_slots or (placement_only and not goal[4]):
                return None
            goal[4] = 1
        if self.require_object_contact:
            goal[3] = 0
        return goal

    def policy_input(self, observation, goal=None):
        state = observation["observation"]
        achieved = observation["achieved_goal"]
        desired = observation["desired_goal"] if goal is None else goal
        delta = desired[:3] - achieved[:3]
        if self.task is Task.NAVIGATION:
            # Navigation deltas start in world x/z; encode yaw difference on the circle.
            yaw = achieved[2]
            local = world_to_base((delta[0], 0.0, delta[1]), yaw)
            features = (local[0], local[2], np.sin(delta[2]), np.cos(delta[2]))
        elif self.task is Task.PLACEMENT:
            support = np.arange(1, self.support_slots + 1) == desired[3]
            features = np.concatenate((delta, support))
        elif self.require_object_contact:
            features = (*delta, desired[3])
        else:
            features = delta
        return np.concatenate((state, features), dtype=np.float32)


class ReachLiftGoalSpec(GoalSpec):
    """A fixed object-lift goal and optional spatial hindsight goals."""

    @property
    def size(self):
        return 5

    @property
    def feature_size(self):
        return super().feature_size + 2

    def success(self, achieved, desired):
        achieved, desired = np.asarray(achieved), np.asarray(desired)
        lifted = (achieved[..., 3] == 1) & (achieved[..., 4] >= desired[..., 4] - 0.0001)
        spatial = np.linalg.norm(achieved[..., :3] - desired[..., :3], axis=-1) <= self.position_tolerance
        return np.where(desired[..., 3] == 1, lifted, spatial)

    def policy_input(self, observation, goal=None):
        desired = observation["desired_goal"] if goal is None else goal
        achieved = observation["achieved_goal"]
        remaining = max(0.0, float(desired[4] - achieved[4])) if desired[3] == 1 else 0.0
        return np.concatenate((super().policy_input(observation, goal), (achieved[3], remaining)), dtype=np.float32)
