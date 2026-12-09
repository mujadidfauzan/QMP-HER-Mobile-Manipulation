from mobile_qmp_her.envs.base_env import ThorGoalEnv
from mobile_qmp_her.goals import Task


class MobilePickPlaceEnv(ThorGoalEnv):
    task = Task.PLACEMENT
