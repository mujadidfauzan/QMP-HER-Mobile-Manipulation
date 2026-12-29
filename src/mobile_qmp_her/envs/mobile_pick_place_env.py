import numpy as np

from mobile_qmp_her.envs.base_env import ThorGoalEnv
from mobile_qmp_her.envs.thor_controller import xyz
from mobile_qmp_her.goals import Task


class MobilePickPlaceEnv(ThorGoalEnv):
    task = Task.PLACEMENT

    def __init__(self, *args, primitive_context=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.primitive_context = primitive_context
        if primitive_context:
            for scenario in self.scenarios:
                for approach in (scenario.source_approach, scenario.destination_approach):
                    if np.shape(approach) != (3,) or not np.isfinite(approach).all():
                        raise ValueError(f"Q-switch requires source and destination approach poses for {scenario.id}")

    def reset(self, *, seed=None, options=None):
        self.pickup_position = self.pickup_center = None
        observation, info = super().reset(seed=seed, options=options)
        if self.primitive_context:
            self.add_primitive_context(info)
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = super().step(action)
        if self.primitive_context:
            self.add_primitive_context(info)
        return observation, reward, terminated, truncated, info

    def add_primitive_context(self, info):
        target = self.target(self.controller.last_event.metadata)
        box = target.get("axisAlignedBoundingBox") if target is not None else None
        target_position = xyz(target["position"]) if target is not None else None
        target_center = xyz(box["center"]) if box is not None else target_position
        if info.get("pickup_event"):
            self.pickup_position = target_position
            self.pickup_center = target_center
        info.update(
            target_center=target_center,
            pickup_center=self.pickup_center if info["held"] else None,
            object_rise_m=(float(target_position[1] - self.pickup_position[1])
                           if info["held"] and target_position is not None and self.pickup_position is not None else 0.0),
            source_approach=self.scenario.source_approach,
            destination_approach=self.scenario.destination_approach,
        )
