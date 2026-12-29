"""Pickleable environment configuration for local and spawned collectors."""

from dataclasses import dataclass, replace
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from mobile_qmp_her.envs.task_sampler import load_scenarios
from mobile_qmp_her.envs.thor_controller import ThorConfig, UNITY_COMMIT
from mobile_qmp_her.goals import GoalSpec, Task


class ToyReachEnv(gym.Env):
    """A small deterministic goal-conditioned line, useful for learner verification."""

    def __init__(self, horizon=8, gamma=0.99):
        if horizon < 1:
            raise ValueError("Horizon must be positive")
        self.goal_spec = GoalSpec(Task.REACHING, 0.05, gamma=gamma)
        self.action_space = spaces.Discrete(2)
        self.legal_actions = (0, 1)
        self.horizon = horizon
        self.observation_space = spaces.Dict({
            "observation": spaces.Box(-1.0, 1.0, (1,), np.float32),
            "achieved_goal": spaces.Box(-1.0, 1.0, (3,), np.float32),
            "desired_goal": spaces.Box(-1.0, 1.0, (3,), np.float32),
        })

    def observation(self):
        return {
            "observation": np.array([self.position / 4], dtype=np.float32),
            "achieved_goal": np.array([self.position / 4, 0, 0], dtype=np.float32),
            "desired_goal": np.array([self.goal / 4, 0, 0], dtype=np.float32),
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.position = 0
        self.goal = int(self.np_random.choice((-3, -2, 2, 3)))
        self.steps = 0
        return self.observation(), {"scenario_id": "toy-reach"}

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid toy action {action}")
        self.position = int(np.clip(self.position + (1 if action == 1 else -1), -4, 4))
        self.steps += 1
        observation = self.observation()
        reward, success = self.goal_spec.outcome(observation["achieved_goal"], observation["desired_goal"])
        return observation, float(reward), bool(success), self.steps >= self.horizon and not bool(success), {
            "success": bool(success), "simulator_calls": 0,
        }


@dataclass(frozen=True)
class EnvironmentFactory:
    task: str = "toy"
    manifest: str = "manifests/pilot.json"
    split: str = "pilot"
    simulator: ThorConfig = ThorConfig()
    horizon: int | None = None
    gamma: float = 0.99
    continuous: bool = False
    action_gain_jitter: float = 0.0
    require_object_contact: bool = False
    reaching_position_tolerance_m: float | None = None
    lift_height_m: float | None = None
    primitive_context: bool = False

    def __call__(self, worker_id):
        if self.continuous and self.task not in (Task.NAVIGATION.value, Task.REACHING.value):
            raise ValueError("Continuous actions require a navigation or reaching primitive")
        if self.require_object_contact and (not self.continuous or self.task != Task.REACHING.value):
            raise ValueError("Object contact requires continuous stationary reaching")
        if self.task == "toy":
            return ToyReachEnv(horizon=8 if self.horizon is None else self.horizon, gamma=self.gamma)

        from mobile_qmp_her.envs.mobile_pick_place_env import MobilePickPlaceEnv
        from mobile_qmp_her.envs.navigation_env import NavigationEnv
        from mobile_qmp_her.envs.reaching_env import ReachingEnv

        task = Task(self.task)
        env_class = {Task.NAVIGATION: NavigationEnv, Task.REACHING: ReachingEnv, Task.PLACEMENT: MobilePickPlaceEnv}[task]
        if self.continuous:
            from mobile_qmp_her.envs.continuous_env import ContinuousNavigationEnv, ObjectReachingEnv, ObjectReachLiftEnv

            env_class = {Task.NAVIGATION: ContinuousNavigationEnv, Task.REACHING: ObjectReachingEnv}[task]
        scenarios = load_scenarios(self.manifest, task, self.split, unity_commit=UNITY_COMMIT)
        config = self.simulator
        if config.log_dir is not None:
            config = replace(config, log_dir=str(Path(config.log_dir) / f"worker-{worker_id}"))
        options = {"action_gain_jitter": self.action_gain_jitter} if self.continuous else {}
        if task is Task.PLACEMENT:
            options["primitive_context"] = self.primitive_context
        if self.lift_height_m is not None:
            if not self.require_object_contact or self.reaching_position_tolerance_m is not None:
                raise ValueError("Reach-and-lift requires the hand-sphere reaching profile")
            if not np.isfinite(self.lift_height_m) or self.lift_height_m <= 0.0001:
                raise ValueError("Lift height must be finite and greater than 0.1 mm")
            env_class = ObjectReachLiftEnv
            options["lift_height_m"] = self.lift_height_m
        return env_class(scenarios, config, horizon=self.horizon, gamma=self.gamma,
                         require_object_contact=self.require_object_contact,
                         reaching_position_tolerance_m=self.reaching_position_tolerance_m, **options)
