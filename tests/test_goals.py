import unittest

import numpy as np

from mobile_qmp_her.goals import GoalSpec, ReachLiftGoalSpec, Task, world_to_base


class GoalTests(unittest.TestCase):
    def test_object_lift_requires_held_target_and_measured_rise(self):
        spec = ReachLiftGoalSpec(Task.REACHING, 0.05, require_object_contact=True)
        goal = [0, 0, 0, 1, 0.10]
        self.assertEqual(spec.outcome([0, 0.10, 0, 0, 0.10], goal), (-1, False))
        self.assertEqual(spec.outcome([0, 0.10, 0, 1, 0.04], goal), (-1, False))
        self.assertEqual(spec.outcome([0, 0.10, 0, 1, 0.10], goal), (0, True))
        hindsight = spec.project_future([0, 0.10, 0, 0, 0])
        self.assertEqual(hindsight[3], 0)
        self.assertEqual(spec.outcome([0, 0.12, 0, 0, 0], hindsight), (0, True))

    def test_reaching_rewards_require_strict_position_tolerance_with_contact(self):
        spec = GoalSpec(Task.REACHING, 0.05, require_object_contact=True, reaching_position_tolerance_m=0.02)
        desired = [0, 0, 0, 1]
        for distance, in_range, expected in ((0.019, 1, True), (0.02, 1, False), (0.021, 1, False), (0.019, 0, False)):
            self.assertEqual(spec.outcome([distance, 0, 0, in_range], desired), (0, True) if expected else (-1, False))
        relabeled = [0, 0, 0, 0]
        self.assertEqual(spec.outcome([0.03, 0, 0, 0], relabeled), (0, True))
        self.assertEqual(spec.outcome([0.05, 0, 0, 0], relabeled), (0, True))
        self.assertEqual(spec.outcome([0.051, 0, 0, 0], relabeled), (-1, False))
        legacy = GoalSpec(Task.REACHING, 0.05, require_object_contact=True)
        self.assertEqual(legacy.outcome([0.12, 0, 0, 1], desired), (0, True))

    def test_object_reaching_separates_real_overlap_from_spatial_her(self):
        spec = GoalSpec(Task.REACHING, 0.05, require_object_contact=True)
        original = [1, 2, 3, 1]
        approach = [1, 2, 3, 0]
        overlap = [1.10, 2, 3, 1]
        self.assertEqual(spec.outcome(approach, original), (-1, False))
        self.assertEqual(spec.outcome(overlap, original), (0, True))
        reward, terminal = spec.outcome(overlap, original, physical_failure=True)
        self.assertLess(reward, -1)
        self.assertTrue(terminal)
        hindsight = spec.project_future(overlap)
        np.testing.assert_allclose(hindsight, [1.10, 2, 3, 0])
        self.assertTrue(spec.success([1.10, 2, 3, 0], hindsight))
        observation = {
            "observation": np.array([0]), "achieved_goal": np.asarray(approach), "desired_goal": np.asarray(original),
        }
        self.assertEqual(spec.policy_input(observation)[-1], 1)
        self.assertEqual(spec.policy_input(observation, hindsight)[-1], 0)

    def test_coordinate_frame_and_wrapping(self):
        np.testing.assert_allclose(world_to_base([1, 0, 0], np.pi / 2), [0, 0, 1], atol=1e-8)
        spec = GoalSpec(Task.NAVIGATION, 0.2)
        self.assertTrue(spec.success([0, 0.09, np.deg2rad(359)], [0, 0, np.deg2rad(1)]))
        self.assertFalse(spec.success([0, 0, np.deg2rad(20)], [0, 0, 0]))

    def test_release_required_and_correct_support(self):
        spec = GoalSpec(Task.PLACEMENT, 0.1)
        goal = [0, 1, 0, 2, 1]
        cases = np.array([
            [0, 1, 0, 2, 0],  # untouched, unsettled or accidental release
            [0, 1, 0, 0, 0],  # still held / no support
            [0, 1, 0, 1, 1],  # valid placement on a different support
            [0, 1, 0, 2, 1],
            [0.11, 1, 0, 2, 1],
        ])
        expected = [False, False, False, True, False]
        np.testing.assert_array_equal(spec.success(cases, goal), expected)
        np.testing.assert_array_equal([spec.success(state, goal) for state in cases], expected)

    def test_absorbing_cost_and_failure_precedence(self):
        spec = GoalSpec(Task.REACHING, 0.05)
        reward, terminal = spec.outcome([0, 0, 0], [0, 0, 0], physical_failure=True)
        self.assertTrue(terminal)
        for time in (0, 30, 149):
            prefix = -sum(spec.gamma**i for i in range(time))
            self.assertAlmostEqual(prefix + spec.gamma**time * reward, -1 / (1 - spec.gamma))
