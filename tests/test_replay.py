from dataclasses import replace
import pickle
import unittest

import numpy as np

from mobile_qmp_her.algorithms.replay import Episode, EpisodeReplay, Transition, encode_transition, snapshot
from mobile_qmp_her.goals import GoalSpec, Task


def observation(achieved, desired):
    return snapshot({"observation": [0], "achieved_goal": achieved, "desired_goal": desired})


class ReplayTests(unittest.TestCase):
    def test_future_her_preserves_continuous_action_vector(self):
        spec = GoalSpec(Task.REACHING, 0.05)
        action = np.array([0.4, -0.15, 0.2, 0.0], dtype=np.float32)
        start = observation([0, 0, 0], [1, 0, 0])
        end = observation([0.3, 0, 0], [1, 0, 0])
        replay = EpisodeReplay(spec, 4, seed=1, her_probability=1.0)
        replay.add(Episode(("run", 0, 0), (Transition(start, action, -1, end, False, True),)))
        batch = replay.sample(2)
        np.testing.assert_array_equal(batch["actions"], np.stack([action, action]))
        np.testing.assert_array_equal(batch["rewards"], [0, 0])
        np.testing.assert_array_equal(batch["bootstrap"], [0, 0])

    def test_original_terminal_is_bootstrapped_under_different_goal(self):
        spec = GoalSpec(Task.REACHING, 0.05)
        start = observation([0, 0, 0], [1, 0, 0])
        end = observation([1, 0, 0], [1, 0, 0])
        step = Transition(start, 4, 0.0, end, True, False)
        self.assertFalse(encode_transition(spec, step).bootstrap)
        altered = encode_transition(spec, step, relabeled_goal=[2, 0, 0])
        self.assertTrue(altered.bootstrap)
        self.assertEqual(altered.reward, -1)
        np.testing.assert_array_equal(altered.observation[1:], [2, 0, 0])
        np.testing.assert_array_equal(altered.next_observation[1:], [1, 0, 0])
        failure = encode_transition(spec, replace(step, physical_failure=True), relabeled_goal=[1, 0, 0])
        self.assertFalse(failure.bootstrap)
        self.assertLess(failure.reward, -1)

    def test_future_index_timeout_and_earlier_success(self):
        spec = GoalSpec(Task.REACHING, 0.05)
        states = [observation([x, 0, 0], [3, 0, 0]) for x in (0, 1, 0, 1)]
        steps = tuple(Transition(states[i], 0, -1.0, states[i + 1], False, i == 2) for i in range(3))
        episode = Episode(("run", 0, 0), steps)
        replay = EpisodeReplay(spec, 3, seed=3)
        replay.add(episode)
        self.assertTrue(replay.sample_transition(episode, 2).bootstrap)
        self.assertFalse(replay.sample_transition(episode, 2, future_index=2).relabeled)
        earlier = replay.sample_transition(episode, 0, future_index=2)
        self.assertEqual(earlier.reward, 0)
        self.assertFalse(earlier.bootstrap)
        with self.assertRaises(ValueError):
            replay.sample_transition(episode, 1, future_index=0)
        with self.assertRaises(ValueError):
            replay.sample_transition(episode, 0, future_index=3)

    def test_main_compatible_projection_and_episode_eviction(self):
        spec = GoalSpec(Task.PLACEMENT, 0.10)
        goal = [1, 1, 0, 2, 1]
        untouched = observation([0, 1, 0, 1, 0], goal)
        held = observation([1, 1, 0, 0, 0], goal)
        placed = observation([1, 1, 0, 1, 1], goal)
        steps = (
            Transition(untouched, 12, -1, held, False, False, object_id="apple"),
            Transition(held, 13, -1, placed, False, True, object_id="apple"),
        )
        episode = Episode(("run", 0, 0), steps)
        replay = EpisodeReplay(spec, 3, seed=2)
        replay.add(episode)
        self.assertFalse(replay.sample_transition(episode, 0, future_index=0).relabeled)
        self.assertEqual(replay.sample_transition(episode, 0, future_index=1).reward, -1)
        self.assertEqual(replay.sample_transition(episode, 1, future_index=1).reward, 0)
        with self.assertRaises(ValueError):
            replay.add(episode)
        with self.assertRaises(ValueError):
            replay.add(Episode(("run", 1, 0), (steps[0], replace(steps[1], object_id="pear"))))
        copy = pickle.loads(pickle.dumps(replay))
        self.assertEqual(copy.sample_transition(copy.episodes[0], 1, future_index=1).reward, 0)
        replay.add(replace(episode, key=("run", 1, 0)))
        self.assertEqual(len(replay), 2)
        self.assertEqual(replay.episodes[0].key, ("run", 1, 0))
        np.testing.assert_array_equal(untouched["desired_goal"], goal)
        with self.assertRaises(ValueError):
            untouched["desired_goal"][0] = 2

    def test_untouched_supported_object_is_never_a_placement_success(self):
        spec = GoalSpec(Task.PLACEMENT, 0.1)
        untouched = observation([0, 1, 0, 1, 0], [1, 1, 0, 2, 1])
        episode = Episode(("run", 0, 0), (Transition(untouched, 0, -1, untouched, False, True),))
        ordinary = EpisodeReplay(spec, 2, seed=1)
        relabeled = ordinary.sample_transition(episode, 0, future_index=0)
        self.assertTrue(relabeled.relabeled)
        self.assertEqual(relabeled.reward, -1)
        strict = EpisodeReplay(spec, 2, seed=1, placement_only=True)
        self.assertFalse(strict.sample_transition(episode, 0, future_index=0).relabeled)
