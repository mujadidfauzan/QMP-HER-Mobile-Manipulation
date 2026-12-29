"""Save actual AI2-THOR RGB frames from the evaluator, with a short result overlay."""

from contextlib import contextmanager
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mobile_qmp_her.envs.thor_controller import position


class EvaluationVideo:
    def __init__(self, path, fps, camera):
        self.path, self.fps = path, fps
        self.encoder = None
        self.camera = None
        if camera is not None:
            delta = np.subtract(camera[3:], camera[:3])
            if not np.isfinite(delta).all() or not np.any(delta):
                raise ValueError("Expected a finite camera position and a distinct look-at point")
            pitch = np.degrees(np.arctan2(-delta[1], np.linalg.norm(delta[[0, 2]])))
            yaw = np.degrees(np.arctan2(delta[0], delta[2]))
            self.camera = {"position": position(camera[:3]), "rotation": position((pitch, yaw, 0))}
        try:
            self.font = ImageFont.truetype("DejaVuSans.ttf", 16)
        except OSError:
            self.font = ImageFont.load_default()

    def start_episode(self, env, observation, info, dims):
        self.scenario = info["scenario_id"]
        if info.get("object_id"):
            self.scenario += f" | Target {info['object_id'].split('|', 1)[0]}"
        self.dims = dims
        if self.camera is not None:
            env.controller.step("AddThirdPartyCamera", **self.camera, fieldOfView=60, raise_for_failure=True)
        self._write(env, observation, "RESET", 0, 0, self.fps, info.get("target_in_range"))

    def capture(self, env, observation, info, steps, collisions, terminated, truncated, *, pick_lift=False):
        status = "TIMEOUT" if truncated else "FAILED" if terminated else "RUNNING"
        repeat = 2 * self.fps if terminated or truncated else 1
        if "object_rise_m" in info:
            status = "LIFT SUCCESS" if info["success"] else status
            self.capture_pick_lift(env, status, info["held"], info["object_rise_m"], finished=terminated or truncated)
            return
        if info["success"]:
            status = "APPROACH OK" if info.get("target_in_range") is False else "SUCCESS"
            if pick_lift:
                status, repeat = "REACH SUCCESS", self.fps
        self._write(env, observation, status, steps, collisions, repeat, info.get("target_in_range"))

    def capture_pick_lift(self, env, status, held, object_rise_m, *, finished=False):
        held_text = "YES" if held else "NO"
        caption = f"{status} | Held: {held_text} | Object rise {object_rise_m * 100:.1f} cm"
        self._write_frame(env, self.scenario, caption, (2 if finished else 1) * self.fps)

    def _write(self, env, observation, status, steps, collisions, repeat, target_in_range):
        delta = observation["achieved_goal"][:self.dims] - observation["desired_goal"][:self.dims]
        error = np.linalg.norm(delta)
        title = self.scenario
        distance = f"Goal error {error:.2f} m"
        if target_in_range is not None:
            radius_cm = float(env.controller.last_event.metadata["arm"]["handSphereRadius"]) * 100
            state = "YES" if target_in_range else "NO"
            title += f" | In {radius_cm:g} cm hand sphere: {state}"
            if env.goal_spec.require_object_contact:
                distance = f"Center distance {error * 100:.1f} cm"
            tolerance = env.goal_spec.reaching_position_tolerance_m
            if tolerance is not None:
                distance = f"EE error {error * 100:.1f} cm (<{tolerance * 100:g} cm)"
        caption = f"{status} | Step {steps} | {distance} | Collisions {collisions}"
        self._write_frame(env, title, caption, repeat)

    def _write_frame(self, env, title, caption, repeat):
        event = env.controller.last_event
        frames = event.third_party_camera_frames if self.camera is not None else [event.frame]
        if not frames or frames[0] is None:
            raise RuntimeError("Unity did not return an RGB frame for video recording")
        image = Image.fromarray(frames[0]).convert("RGB")
        width, height = image.size
        frame = Image.new("RGB", (width, height + 56), "#111827")
        frame.paste(image, (0, 0))
        draw = ImageDraw.Draw(frame)
        draw.text((12, height + 5), title, font=self.font, fill="#f1f5f9")
        draw.text((12, height + 28), caption, font=self.font, fill="#cbd5e1")
        if self.encoder is None:
            self.encoder = subprocess.Popen([
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-f", "rawvideo", "-pixel_format", "rgb24",
                "-video_size", f"{frame.width}x{frame.height}", "-framerate", str(self.fps), "-i", "pipe:0",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.path),
            ], stdin=subprocess.PIPE)
        self.encoder.stdin.write(frame.tobytes() * repeat)

    def close(self):
        if self.encoder is not None:
            try:
                self.encoder.stdin.close()
            finally:
                if self.encoder.wait() != 0:
                    raise RuntimeError("ffmpeg failed to encode the evaluation video")


@contextmanager
def record_video(output: Path, *, fps, camera):
    if not 1 <= fps <= 60 or output.suffix.lower() != ".mp4":
        raise ValueError("Expected an .mp4 output path and a frame rate between 1 and 60")
    if output.exists():
        raise FileExistsError(output)
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required for --video")
    with TemporaryDirectory(prefix=".evaluation-", dir=output.parent) as tmp:
        recording = EvaluationVideo(Path(tmp) / "clip.mp4", fps, camera)
        try:
            yield recording
        finally:
            recording.close()
        output.hardlink_to(recording.path)
