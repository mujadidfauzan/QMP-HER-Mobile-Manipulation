"""Lifecycle and action vocabulary for the pinned AI2-THOR arm controller."""

from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from ai2thor.controller import Controller
from ai2thor.platform import CloudRendering

from mobile_qmp_her.goals import Task

UNITY_COMMIT = "f0825767cd50d69f666c7f282e54abfe58f1e917"


class Action(IntEnum):
    FORWARD = 0
    BACKWARD = 1
    LEFT = 2
    RIGHT = 3
    WRIST_X_UP = 4
    WRIST_X_DOWN = 5
    WRIST_Y_UP = 6
    WRIST_Y_DOWN = 7
    WRIST_Z_UP = 8
    WRIST_Z_DOWN = 9
    ARM_BASE_UP = 10
    ARM_BASE_DOWN = 11
    PICKUP = 12
    RELEASE = 13


LEGAL_ACTIONS = {
    Task.NAVIGATION: tuple(range(4)),
    Task.REACHING: tuple(range(4, 12)),
    Task.PLACEMENT: tuple(range(len(Action))),
}


def position(vector):
    return dict(zip(("x", "y", "z"), map(float, vector)))


def xyz(vector):
    return np.asarray([vector[axis] for axis in ("x", "y", "z")], dtype=np.float64)


@dataclass(frozen=True)
class ThorConfig:
    backend: str = "headless"
    local_executable: str | None = None
    log_dir: str | None = None
    timeout: float = 15
    start_timeout: float = 30
    base_step: float = 0.10
    yaw_step: float = 15.0
    wrist_step: float = 0.05
    height_step: float = 0.05
    arm_min_y: float = 0.450999
    arm_max_y: float = 1.800999
    hand_radius: float = 0.10
    physics_dt: float = 0.02
    settle_interval: float = 0.1
    settle_samples: int = 20
    settle_dist: float = 0.004
    settle_angle_deg: float = 4.0

    def __post_init__(self):
        if self.backend not in ("headless", "window", "cloud"):
            raise ValueError(f"Unknown THOR backend {self.backend}")
        if self.backend == "cloud" and self.local_executable is not None:
            raise ValueError("CloudRendering requires a CloudRendering build selection")
        if self.settle_samples < 2:
            raise ValueError("Stability requires at least two samples")
        if min(self.settle_interval, self.physics_dt, self.timeout, self.start_timeout) <= 0:
            raise ValueError("Physics timing and controller timeouts must be positive")


class ThorController(Controller):
    """Keep each Unity process's logs separate while reusing the global binary cache."""

    def __init__(self, config, scene):
        self.config = config
        self.scratch = TemporaryDirectory(prefix="mobile-qmp-thor-") if config.log_dir is None else None
        self.worker_log = Path(self.scratch.name if self.scratch else config.log_dir).resolve()
        self.worker_log.mkdir(parents=True, exist_ok=True)
        self.calls = 0
        self.closed = False
        local_executable = config.local_executable
        if local_executable is None and config.backend != "cloud":
            build = f"thor-Linux64-{UNITY_COMMIT}"
            cached = Path.home() / ".ai2thor" / "releases" / build / build
            if cached.is_file():
                local_executable = str(cached)
        try:
            super().__init__(
                scene=scene, agentMode="arm", snapToGrid=False, gridSize=0.25,
                width=640, height=480, renderDepthImage=False,
                renderInstanceSegmentation=False, headless=config.backend == "headless",
                platform=CloudRendering if config.backend == "cloud" else None,
                local_executable_path=local_executable, commit_id=UNITY_COMMIT,
                server_timeout=config.timeout, server_start_timeout=config.start_timeout,
            )
        except BaseException:
            self.close()
            raise

    @property
    def log_dir(self):
        return str(self.worker_log)

    def _start_unity_thread(self, env, width, height, server_params, image_name):
        env["XDG_CONFIG_HOME"] = str(self.worker_log / "xdg")
        return super()._start_unity_thread(env, width, height, server_params, image_name)

    def step(self, *args, **kwargs):
        self.calls += 1
        return super().step(*args, **kwargs)

    def close(self):
        if self.closed:
            return
        self.closed = True
        server = getattr(self, "server", None)
        if server is not None:
            # Initialization can fail before Controller has set unity_pid.
            process = server.unity_proc
            if process is not None and process.poll() is None:
                process.kill()
                process.wait(timeout=5)
            if hasattr(self, "_build"):
                super().stop()
            else:
                server.stop()
        if self.scratch is not None:
            self.scratch.cleanup()


def command_for(action, metadata, config, object_id=None):
    motion = dict(speed=1, fixedDeltaTime=config.physics_dt, returnToStart=True)
    if action < Action.LEFT:
        return dict(action="MoveAgent", ahead=config.base_step * (1 if action == Action.FORWARD else -1), **motion)
    if action < Action.WRIST_X_UP:
        return dict(action="RotateAgent", degrees=config.yaw_step * (1 if action == Action.RIGHT else -1), **motion)
    arm = metadata["arm"]["joints"]
    if action < Action.ARM_BASE_UP:
        wrist = xyz(arm[-1]["rootRelativePosition"])
        index = int(action) - int(Action.WRIST_X_UP)
        wrist[index // 2] += config.wrist_step * (1 if index % 2 == 0 else -1)
        return dict(action="MoveArm", position=position(wrist), coordinateSpace="armBase", restrictMovement=True, **motion)
    if action < Action.PICKUP:
        delta = config.height_step * (1 if action == Action.ARM_BASE_UP else -1)
        return lift_command(metadata, config, delta, motion)
    if action == Action.PICKUP:
        return dict(action="PickupObject", objectIdCandidates=[object_id])
    return dict(action="ReleaseObject")


def lift_command(metadata, config, delta, motion):
    current_height = metadata["arm"]["joints"][0]["position"]["y"]
    agent_height = metadata["agent"]["position"]["y"]
    # The measured endpoints correspond to an agent at y=0.900999.
    min_y = config.arm_min_y + agent_height - 0.900999
    span = config.arm_max_y - config.arm_min_y
    return dict(action="MoveArmBase", y=float(np.clip((current_height + delta - min_y) / span, 0, 1)), **motion)
