"""Exploration environments over a shared, discrete ManipulaTHOR action schema."""

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from mobile_qmp_her.envs.thor_controller import Action, LEGAL_ACTIONS, ThorConfig, ThorController, command_for, position, xyz
from mobile_qmp_her.goals import GoalSpec, Task, world_to_base

TOLERANCES = {Task.NAVIGATION: 0.20, Task.REACHING: 0.05, Task.PLACEMENT: 0.10}
HORIZONS = {Task.NAVIGATION: 150, Task.REACHING: 100, Task.PLACEMENT: 300}
DIRECTIONS = np.arange(8) * np.pi / 4
SHARED_STATE_SIZE = 30


class ThorGoalEnv(gym.Env):
    metadata = {"render_modes": []}
    task: Task

    def __init__(self, scenarios, config=ThorConfig(), *, horizon=None, gamma=0.99, require_object_contact=False,
                 reaching_position_tolerance_m=None):
        if not scenarios or any(scenario.task is not self.task for scenario in scenarios):
            raise ValueError(f"Expected at least one {self.task.value} scenario")
        self.scenarios = tuple(scenarios)
        self.config = config
        self.horizon = HORIZONS[self.task] if horizon is None else horizon
        if self.horizon < 1:
            raise ValueError("Horizon must be positive")
        self.goal_spec = GoalSpec(
            self.task, TOLERANCES[self.task], gamma=gamma, require_object_contact=require_object_contact,
            reaching_position_tolerance_m=reaching_position_tolerance_m,
        )
        self.action_space = spaces.Discrete(len(Action))
        self.legal_actions = LEGAL_ACTIONS[self.task]
        # Pose/yaw, four arm joints in root frame, wrist, height, clearance, action status.
        self.state_size = SHARED_STATE_SIZE + (10 if self.task is Task.PLACEMENT else 0)
        self.observation_space = spaces.Dict({
            "observation": spaces.Box(-np.inf, np.inf, (self.state_size,), dtype=np.float32),
            "achieved_goal": spaces.Box(-np.inf, np.inf, (self.goal_spec.size,), dtype=np.float32),
            "desired_goal": spaces.Box(-np.inf, np.inf, (self.goal_spec.size,), dtype=np.float32),
        })
        self.controller = None
        self.finished = True
        self.reachable = {}

    def close(self):
        if self.controller is not None:
            self.controller.close()
            self.controller = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options and "scenario_id" in options:
            scenario = next((s for s in self.scenarios if s.id == options["scenario_id"]), None)
            if scenario is None:
                raise ValueError(f"Unknown scenario {options['scenario_id']}")
        else:
            scenario = self.scenarios[self.np_random.integers(len(self.scenarios))]
        return self._reset_scenario(scenario)

    def _reset_scenario(self, scenario):
        self.scenario = scenario
        self.finished = False
        self.steps = 0
        self.picked = self.released = self.stable = False
        self.release_pose = None
        self.last_action_success = True
        before_calls = self.controller.calls if self.controller is not None else 0
        if self.controller is None:
            self.controller = ThorController(self.config, self.scenario.scene)
        else:
            self.controller.reset(scene=self.scenario.scene)
        controller = self.controller
        controller.step("PausePhysicsAutoSim", raise_for_failure=True)
        self.prepare_scene()
        if self.scenario.scene not in self.reachable:
            data = controller.step("GetReachablePositions", raise_for_failure=True).metadata["actionReturn"]
            self.reachable[self.scenario.scene] = np.asarray([(p["x"], p["z"]) for p in data])
        controller.step(action="SetHandSphereRadius", radius=self.config.hand_radius, raise_for_failure=True)
        motion = dict(speed=1, fixedDeltaTime=self.config.physics_dt, returnToStart=True, raise_for_failure=True)
        controller.step(action="MoveArmBase", y=self.scenario.arm_height, **motion)
        controller.step(
            action="MoveArm", position=position(self.scenario.wrist), coordinateSpace="armBase",
            restrictMovement=True, **motion,
        )
        event = controller.step(
            action="TeleportFull", position=position(self.scenario.start),
            rotation=position((0, self.scenario.yaw_degrees, 0)), horizon=0, standing=True, raise_for_failure=True,
        )
        self.goal = np.asarray(self.scenario_goal(event.metadata), dtype=np.float32)
        if self.goal.shape != (self.goal_spec.size,) or not np.isfinite(self.goal).all():
            raise ValueError(f"Malformed goal for {self.scenario.id}")
        if self.task is Task.PLACEMENT:
            if len(self.scenario.supports) != self.goal_spec.support_slots or self.goal[3] not in (1, 2) or self.goal[4] != 1:
                raise ValueError(f"Malformed placement support/validity for {self.scenario.id}")
            objects = {obj["objectId"] for obj in event.metadata["objects"]}
            if not {self.scenario.object_id, *self.scenario.supports}.issubset(objects):
                raise ValueError(f"Placement fixture not available for {self.scenario.id}")
        observation = self.observe(event.metadata)
        if self.goal_spec.success(observation["achieved_goal"], self.goal):
            raise ValueError(f"Scenario {self.scenario.id} starts already solved")
        return observation, dict(self.info(event.metadata), reset_simulator_calls=controller.calls - before_calls)

    def prepare_scene(self):
        pass

    def scenario_goal(self, metadata):
        return self.scenario.goal

    def target(self, metadata):
        return next((obj for obj in metadata["objects"] if obj["objectId"] == self.scenario.object_id), None)

    def support(self, target):
        if target is None:
            return 0
        parents = target.get("parentReceptacles") or ()
        return next((index for index, support_id in enumerate(self.scenario.supports, 1) if support_id in parents), 0)

    def clearance(self, base, yaw):
        # Static local samples of the reset-time reachable grid. Current arm/payload
        # collisions are governed by Unity, not by this approximate base feature.
        offsets = np.stack((np.sin(yaw + DIRECTIONS), np.cos(yaw + DIRECTIONS)), axis=1) * 0.35
        probes = base[[0, 2]] + offsets
        grid = self.reachable[self.scenario.scene]
        distances = np.linalg.norm(probes[:, None, :] - grid[None, :, :], axis=-1)
        return (np.min(distances, axis=1) <= 0.18).astype(np.float32)

    def observe(self, metadata):
        arm = metadata["arm"]
        joints = arm["joints"]
        base = xyz(metadata["agent"]["position"])
        yaw = np.deg2rad(metadata["agent"]["rotation"]["y"])
        wrist = xyz(joints[-1]["position"])
        target = self.target(metadata) if self.task is Task.PLACEMENT else None
        object_position = xyz(target["position"]) if target is not None else np.zeros(3)
        target_held = self.scenario.object_id in arm["heldObjects"]
        features = [
            base, [np.sin(yaw), np.cos(yaw)],
            np.concatenate([xyz(joint["rootRelativePosition"]) for joint in joints]),
            world_to_base(wrist - base, yaw), [joints[0]["position"]["y"]],
            self.clearance(base, yaw), [float(self.last_action_success)],
        ]
        if self.task is Task.NAVIGATION:
            achieved = (base[0], base[2], yaw)
        elif self.task is Task.REACHING:
            achieved = wrist
        else:
            support = 0 if target_held else self.support(target)
            achieved = (*object_position, support, self.stable)
            features.extend((
                world_to_base(object_position - base, yaw),
                world_to_base(xyz(arm["handSphereCenter"]) - base, yaw),
                [target_held, self.picked, self.released, self.stable],
            ))
        return {
            "observation": np.concatenate(features, dtype=np.float32),
            "achieved_goal": np.array(achieved, dtype=np.float32),
            "desired_goal": self.goal.copy(),
        }

    def info(self, metadata):
        arm = metadata["arm"]
        return {
            "scenario_id": self.scenario.id,
            "scene": metadata["sceneName"],
            "object_id": self.scenario.object_id,
            "base_position": tuple(xyz(metadata["agent"]["position"])),
            "base_yaw_deg": metadata["agent"]["rotation"]["y"],
            "wrist_position": tuple(xyz(arm["joints"][-1]["position"])),
            "hand_position": tuple(xyz(arm["handSphereCenter"])),
            "arm_base_y": arm["joints"][0]["position"]["y"],
            "held": self.scenario.object_id in arm["heldObjects"],
            "picked": self.picked,
            "released": self.released,
            "stable": self.stable,
        }

    def stable_pair(self, previous, current):
        if previous is None or current is None or current.get("isMoving", True):
            return False
        support = self.support(current)
        if not support or support != self.support(previous):
            return False
        delta = np.linalg.norm(xyz(current["position"]) - xyz(previous["position"]))
        angle = xyz(current["rotation"]) - xyz(previous["rotation"])
        angle = np.abs((angle + 180) % 360 - 180)
        return delta <= self.config.settle_dist and float(angle.max()) <= self.config.settle_angle_deg

    def step(self, action):
        if self.finished:
            raise gym.error.ResetNeeded("Reset required at an episode boundary")
        if not self.action_space.contains(action) or action not in self.legal_actions:
            raise ValueError(f"Action {action} is unavailable for {self.task.value}")
        action = Action(action)
        controller = self.controller
        before_calls = controller.calls
        was_held = self.scenario.object_id in controller.last_event.metadata["arm"]["heldObjects"]
        command = command_for(action, controller.last_event.metadata, self.config, self.scenario.object_id)
        event = controller.step(command)
        metadata = event.metadata
        succeeded = bool(metadata["lastActionSuccess"])
        error = metadata.get("errorMessage", "")
        held = self.scenario.object_id in metadata["arm"]["heldObjects"]
        pickup = action == Action.PICKUP and succeeded and not was_held and held
        release = action == Action.RELEASE and succeeded and self.picked and was_held and not held
        if action == Action.PICKUP:
            succeeded = pickup
        if action == Action.RELEASE:
            succeeded = release
        if pickup:
            self.picked = True
            self.released = self.stable = False
            self.release_pose = None
        if release:
            self.released = True
            previous = current = self.target(metadata)
            for _ in range(self.config.settle_samples):
                previous = current
                metadata = controller.step(
                    action="AdvancePhysicsStep", simSeconds=self.config.settle_interval,
                    timeStep=self.config.physics_dt, raise_for_failure=True,
                ).metadata
                current = self.target(metadata)
            self.stable = self.stable_pair(previous, current)
            self.release_pose = current if self.stable else None
        elif self.stable and (held or not self.stable_pair(self.release_pose, self.target(metadata))):
            self.stable = False
            self.release_pose = None
        self.last_action_success = succeeded
        self.steps += 1
        observation = self.observe(metadata)
        target = self.target(metadata) if self.task is Task.PLACEMENT else None
        physical_failure = self.task is Task.PLACEMENT and (target is None or bool(target.get("isBroken", False)))
        reward, terminated = self.goal_spec.outcome(observation["achieved_goal"], self.goal, physical_failure=physical_failure)
        terminated = bool(terminated)
        truncated = not terminated and self.steps >= self.horizon
        self.finished = terminated or truncated
        info = self.info(metadata)
        info.update(
            action_success=succeeded, action_error=error, collision=error.lower().startswith("collided"),
            pickup_event=pickup, release_event=release, physical_failure=physical_failure,
            physical_failure_reason=("missing_or_broken_object" if physical_failure else None),
            success=terminated and not physical_failure, timeout=truncated,
            simulator_calls=controller.calls - before_calls,
        )
        return observation, float(reward), terminated, truncated, info
