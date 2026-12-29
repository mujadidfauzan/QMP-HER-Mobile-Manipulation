"""Normalized continuous actions for the navigation and object-reaching primitives."""

from math import atan2, degrees

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from mobile_qmp_her.envs.base_env import ThorGoalEnv
from mobile_qmp_her.envs.thor_controller import Action, command_for, lift_command, position, xyz
from mobile_qmp_her.goals import ReachLiftGoalSpec, Task


def object_goal(obj, base, hand_radius):
    box = obj["axisAlignedBoundingBox"]
    center, half_size = xyz(box["center"]), xyz(box["size"]) / 2
    direction = center[[0, 2]] - np.asarray(base)[[0, 2]]
    distance = np.linalg.norm(direction)
    if not 0.70 <= distance <= 1.02:
        return None
    direction /= distance
    goal = center.copy()
    goal[[0, 2]] -= direction * (np.dot(np.abs(direction), half_size[[0, 2]]) + hand_radius + 0.04)
    goal[1] = max(center[1], center[1] - half_size[1] + hand_radius + 0.035)
    return goal, degrees(atan2(*direction)) % 360


class ContinuousPrimitiveEnv(ThorGoalEnv):
    action_dims: int

    def __init__(self, *args, action_gain_jitter=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        if not 0 <= action_gain_jitter < 1:
            raise ValueError("Action gain jitter must be in [0, 1)")
        self.action_space = spaces.Box(-1.0, 1.0, (self.action_dims,), dtype=np.float32)
        self.legal_actions = None
        self.motion = dict(speed=1, fixedDeltaTime=self.config.physics_dt, returnToStart=True)
        self.action_gain_jitter = action_gain_jitter
        self.action_gains = np.ones(self.action_dims)
        self.gain_rng = None

    def reset(self, *, seed=None, options=None):
        observation, info = super().reset(seed=seed, options=options)
        if self.action_gain_jitter:
            if seed is not None or self.gain_rng is None:
                self.gain_rng = np.random.default_rng(np.random.SeedSequence(self.np_random_seed, spawn_key=(1,)))
            self.action_gains = self.gain_rng.uniform(
                1 - self.action_gain_jitter, 1 + self.action_gain_jitter, self.action_dims,
            )
            info["action_gains"] = tuple(self.action_gains.tolist())
        return observation, info

    def step(self, action):
        if self.finished:
            raise gym.error.ResetNeeded("Reset required at an episode boundary")
        action = np.asarray(action)
        if action.shape != self.action_space.shape or not np.isfinite(action).all() or np.any(np.abs(action) > 1):
            raise ValueError(f"Expected a bounded continuous {self.task.value} action")
        controller = self.controller
        before_calls = controller.calls
        succeeded = True
        error = ""
        executed_action = action * self.action_gains if self.action_gain_jitter else action
        for command in self.commands(executed_action):
            metadata = controller.step(command).metadata
            if not metadata["lastActionSuccess"]:
                succeeded = False
                error = metadata.get("errorMessage", "")
                break
        # Preserve the real pose if the second command failed after the first succeeded.
        metadata = controller.last_event.metadata
        self.last_action_success = succeeded
        self.steps += 1
        observation = self.observe(metadata)
        failure = self.failure(metadata)
        reward, terminated = self.goal_spec.outcome(observation["achieved_goal"], self.goal, physical_failure=bool(failure))
        terminated = bool(terminated)
        truncated = not terminated and self.steps >= self.horizon
        self.finished = terminated or truncated
        info = self.info(metadata)
        info.update(
            action_success=succeeded, action_error=error, collision="collid" in error.lower(),
            physical_failure=bool(failure), physical_failure_reason=failure, success=terminated and not failure,
            timeout=truncated, simulator_calls=controller.calls - before_calls,
        )
        if self.action_gain_jitter:
            info["action_gains"] = tuple(self.action_gains.tolist())
        return observation, float(reward), terminated, truncated, info

    def failure(self, metadata):
        return None


class ContinuousNavigationEnv(ContinuousPrimitiveEnv):
    task = Task.NAVIGATION
    action_dims = 2

    def commands(self, action):
        forward, turn = map(float, action)
        if turn:
            yield dict(action="RotateAgent", degrees=turn * self.config.yaw_step, **self.motion)
        if forward:
            yield dict(action="MoveAgent", ahead=forward * self.config.base_step, **self.motion)


class ObjectReachingEnv(ContinuousPrimitiveEnv):
    task = Task.REACHING
    action_dims = 4

    def prepare_scene(self):
        if self.scenario.object_spawn_position is None:
            if self.scenario.object_spawn_rotation is not None:
                raise ValueError(f"Missing object spawn position for {self.scenario.id}")
            return
        if self.scenario.object_spawn_rotation is None:
            raise ValueError(f"Missing object spawn rotation for {self.scenario.id}")
        event = self.controller.step(
            "PlaceObjectAtPoint", objectId=self.scenario.object_id,
            position=position(self.scenario.object_spawn_position), rotation=position(self.scenario.object_spawn_rotation),
        )
        if not event.metadata["lastActionSuccess"]:
            raise ValueError(f"Tabletop placement rejected for {self.scenario.id}: {event.metadata['errorMessage']}")
        if not self.support(self.target(event.metadata)):
            raise ValueError(f"Randomized object left its support for {self.scenario.id}")

    def scenario_goal(self, metadata):
        target = self.target(metadata)
        if target is None or len(self.scenario.supports) != 1 or not self.support(target):
            raise ValueError(f"Missing tabletop object or support for {self.scenario.id}")
        self.target_start = xyz(target["position"])
        box = target["axisAlignedBoundingBox"]
        if self.goal_spec.require_object_contact:
            return (*xyz(box["center"]), 1.0)
        goal = self.scenario.goal
        if self.scenario.object_spawn_position is not None:
            approach = object_goal(target, xyz(metadata["agent"]["position"]), self.config.hand_radius)
            if approach is None:
                raise ValueError(f"Randomized target is out of approach range for {self.scenario.id}")
            goal, _ = approach
        surface_delta = np.abs(np.asarray(goal) - xyz(box["center"])) - xyz(box["size"]) / 2
        gap = np.linalg.norm(np.maximum(surface_delta, 0.0))
        if not self.config.hand_radius <= gap <= self.config.hand_radius + 0.10:
            raise ValueError(f"Goal is outside the object approach band for {self.scenario.id}")
        return goal

    def observe(self, metadata):
        observation = super().observe(metadata)
        achieved = xyz(metadata["arm"]["handSphereCenter"])
        if self.goal_spec.require_object_contact:
            achieved = (*achieved, self.target_in_range(metadata))
        observation["achieved_goal"] = np.asarray(achieved, dtype=np.float32)
        return observation

    def target_in_range(self, metadata):
        return self.scenario.object_id in metadata["arm"]["pickupableObjects"]

    def info(self, metadata):
        return {**super().info(metadata), "target_in_range": self.target_in_range(metadata)}

    def commands(self, action):
        wrist_delta = action[:3] * self.config.wrist_step
        lift = float(action[3])
        if lift:
            yield lift_command(self.controller.last_event.metadata, self.config, lift * self.config.height_step, self.motion)
        if np.any(wrist_delta):
            wrist = xyz(self.controller.last_event.metadata["arm"]["joints"][-1]["rootRelativePosition"])
            yield dict(action="MoveArm", position=position(wrist + wrist_delta), coordinateSpace="armBase",
                       restrictMovement=True, **self.motion)

    def failure(self, metadata):
        target = self.target(metadata)
        if target is None or target.get("isBroken", False) or not self.support(target):
            return "tabletop_object_missing_or_off_support"
        if np.linalg.norm(xyz(target["position"]) - self.target_start) > 0.02:
            return "tabletop_object_displaced"
        return None


class ObjectReachLiftEnv(ObjectReachingEnv):
    """Pick the target on approach and learn arm motion until the target is lifted."""

    def __init__(self, *args, lift_height_m, **kwargs):
        super().__init__(*args, **kwargs)
        self.lift_height_m = lift_height_m
        self.goal_spec = ReachLiftGoalSpec(
            self.task, self.goal_spec.position_tolerance, gamma=self.goal_spec.gamma, require_object_contact=True,
        )
        for name in ("achieved_goal", "desired_goal"):
            self.observation_space.spaces[name] = spaces.Box(-np.inf, np.inf, (self.goal_spec.size,), dtype=np.float32)

    def scenario_goal(self, metadata):
        self.pickup_y = None
        return (*super().scenario_goal(metadata), self.lift_height_m)

    def lift_state(self, metadata):
        held = self.scenario.object_id in metadata["arm"]["heldObjects"]
        if not held or self.pickup_y is None:
            return held, 0.0
        target = self.target(metadata)
        rise = target["position"]["y"] - self.pickup_y if target is not None else 0.0
        return held, rise

    def observe(self, metadata):
        observation = super().observe(metadata)
        held, rise = self.lift_state(metadata)
        observation["achieved_goal"] = np.asarray((*observation["achieved_goal"][:3], held, rise), dtype=np.float32)
        return observation

    def info(self, metadata):
        return {**super().info(metadata), "object_rise_m": self.lift_state(metadata)[1]}

    def commands(self, action):
        metadata = self.controller.last_event.metadata
        if self.pickup_y is not None or not self.target_in_range(metadata):
            yield from super().commands(action)
            metadata = self.controller.last_event.metadata
        if self.pickup_y is None and self.target_in_range(metadata) and not super().failure(metadata):
            yield command_for(Action.PICKUP, metadata, self.config, self.scenario.object_id)
            metadata = self.controller.last_event.metadata
            target = self.target(metadata)
            if target is not None and self.scenario.object_id in metadata["arm"]["heldObjects"]:
                self.pickup_y = target["position"]["y"]

    def failure(self, metadata):
        if self.pickup_y is None:
            return super().failure(metadata)
        target = self.target(metadata)
        if target is None or target.get("isBroken", False):
            return "lift_target_missing_or_broken"
        if self.scenario.object_id not in metadata["arm"]["heldObjects"]:
            return "lift_target_dropped"
        return None
