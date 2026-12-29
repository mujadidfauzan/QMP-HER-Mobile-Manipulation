"""Synchronous batched collection with private spawned simulator workers."""

from dataclasses import dataclass
import multiprocessing as mp
import os
import signal
from time import monotonic
from traceback import format_exc

import numpy as np

import numpy as np

from mobile_qmp_her.algorithms.replay import Episode, Transition, snapshot


class CollectorError(RuntimeError):
    pass


def worker_loop(connection, factory, worker_id):
    env = None
    if os.name == "posix":
        os.setsid()
    try:
        env = factory(worker_id)
        while True:
            command, value = connection.recv()
            if command == "close":
                return
            if command == "reset":
                result = env.reset(seed=value)
            elif command == "step":
                result = env.step(value)
            else:
                raise ValueError(f"Unknown worker command {command}")
            connection.send((True, result))
    except EOFError:
        pass
    except Exception:
        try:
            connection.send((False, format_exc()))
        except (BrokenPipeError, OSError):
            pass
    finally:
        if env is not None:
            env.close()
        connection.close()


@dataclass(frozen=True)
class Collection:
    episodes: tuple
    accepted: int
    simulator_calls: int
    infos: tuple


class ParallelCollector:
    def __init__(self, factory, count, *, seed, run_id, startup_batch=8, timeout=90):
        if min(count, startup_batch, timeout) <= 0:
            raise ValueError("Worker count, startup batch and timeout must be positive")
        self.run_id, self.timeout = run_id, timeout
        self.connections, self.processes = [], []
        self.observations, self.episode_steps = [], [[] for _ in range(count)]
        self.infos = []
        self.episode_ids = [0] * count
        self.accepted = self.simulator_calls = self.reset_simulator_calls = self.worker_errors = 0
        self.closed = False
        context = mp.get_context("spawn")
        seeds = np.random.SeedSequence(seed).generate_state(count)
        try:
            for start in range(0, count, startup_batch):
                end = min(start + startup_batch, count)
                for worker_id in range(start, end):
                    parent, child = context.Pipe()
                    process = context.Process(target=worker_loop, args=(child, factory, worker_id))
                    process.start()
                    child.close()
                    self.connections.append(parent)
                    self.processes.append(process)
                results = self.request([(i, "reset", int(seeds[i])) for i in range(start, end)])
                self.observations.extend(snapshot(obs) for obs, _ in results)
                self.infos.extend(info for _, info in results)
                self.reset_simulator_calls += sum(info.get("reset_simulator_calls", 0) for _, info in results)
        except BaseException:
            self.close()
            raise

    def request(self, commands):
        deadline = monotonic() + self.timeout
        try:
            for worker_id, command, value in commands:
                self.connections[worker_id].send((command, value))
            results = []
            for worker_id, command, _ in commands:
                connection = self.connections[worker_id]
                if not connection.poll(max(0.0, deadline - monotonic())):
                    raise CollectorError(f"Worker {worker_id} timed out during {command}")
                ok, payload = connection.recv()
                if not ok:
                    raise CollectorError(f"Worker {worker_id} failed during {command}\n{payload}")
                results.append(payload)
            return results
        except (OSError, EOFError) as error:
            self.worker_errors += 1
            raise CollectorError(f"Worker {worker_id} lost IPC during {command}") from error
        except CollectorError:
            self.worker_errors += 1
            raise

    def collect(self, actions):
        if self.closed or not 0 < len(actions) <= len(self.observations):
            raise ValueError("Collector requires a non-empty batch within its worker count")
        actions = tuple(np.asarray(action, dtype=np.float32).copy() if np.ndim(action) else int(action)
                        for action in actions)
        results = self.request([(i, "step", action) for i, action in enumerate(actions)])
        finished, episodes, infos = [], [], []
        calls = 0
        for worker_id, (action, result) in enumerate(zip(actions, results)):
            observation, reward, terminated, truncated, info = result
            next_state = snapshot(observation)
            steps = self.episode_steps[worker_id]
            steps.append(Transition(
                self.observations[worker_id], action, reward, next_state,
                bool(terminated), bool(truncated), bool(info.get("physical_failure", False)),
                object_id=info.get("object_id"), pickup_event=bool(info.get("pickup_event", False)),
                release_event=bool(info.get("release_event", False)),
                collision=bool(info.get("collision", False)), action_success=bool(info.get("action_success", True)),
                scenario_id=info.get("scenario_id"), action_gains=info.get("action_gains"),
            ))
            self.observations[worker_id] = next_state
            calls += info.get("simulator_calls", 0)
            info = dict(info, worker_id=worker_id, episode_id=self.episode_ids[worker_id], step_id=len(steps))
            infos.append(info)
            self.infos[worker_id] = info
            if terminated or truncated:
                key = (self.run_id, worker_id, self.episode_ids[worker_id])
                episodes.append(Episode(key, tuple(steps)))
                finished.append(worker_id)
        self.accepted += len(results)
        self.simulator_calls += calls
        if finished:
            results = self.request([(i, "reset", None) for i in finished])
            for worker_id, (observation, info) in zip(finished, results):
                self.reset_simulator_calls += info.get("reset_simulator_calls", 0)
                self.episode_steps[worker_id] = []
                self.episode_ids[worker_id] += 1
                self.observations[worker_id] = snapshot(observation)
                self.infos[worker_id] = info
        return Collection(tuple(episodes), len(actions), calls, tuple(infos))

    def close(self):
        if self.closed:
            return
        self.closed = True
        for connection in self.connections:
            try:
                connection.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
            connection.close()
        deadline = monotonic() + 5
        for process in self.processes:
            process.join(timeout=max(0.0, deadline - monotonic()))
        for process in self.processes:
            if process.is_alive():
                self.stop_process(process, signal.SIGTERM)
        for process in self.processes:
            process.join(timeout=2)
            if process.is_alive():
                self.stop_process(process, signal.SIGKILL)
                process.join(timeout=2)
            process.close()

    @staticmethod
    def stop_process(process, sig):
        try:
            if os.name == "posix" and os.getpgid(process.pid) == process.pid:
                os.killpg(process.pid, sig)
            elif sig == signal.SIGTERM:
                process.terminate()
            else:
                process.kill()
        except ProcessLookupError:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
