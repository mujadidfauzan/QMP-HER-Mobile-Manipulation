import unittest

import numpy as np

from mobile_qmp_her.goals import GoalSpec, Task, world_to_base


class GoalTests(unittest.TestCase):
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
