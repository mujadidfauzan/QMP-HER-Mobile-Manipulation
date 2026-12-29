import unittest

import numpy as np

from mobile_qmp_her.algorithms.q_switch import quantize_arm_action, rank_candidates
from mobile_qmp_her.envs.thor_controller import Action


class QSwitchTests(unittest.TestCase):
    def test_candidate_ranking_and_full_action_equivalence(self):
        scores = np.array([-1.0, 7.0, 4.0, 4.0, 3.0])
        legal = (0, 2, 3, 4)
        self.assertEqual(rank_candidates(scores, (0, 0, 1, 4), legal), (4, 2))
        self.assertEqual(rank_candidates(scores, (4, 3, 2, 2, 0), legal), (2, 2))
        self.assertEqual(rank_candidates(scores, (0,), legal), (0, 2))

    def test_quantization_preserves_axis_sign_and_action_schema(self):
        self.assertIsNone(quantize_arm_action(np.zeros(4)))
        for axis in range(4):
            for sign in (1, -1):
                delta = np.full(4, 0.1)
                delta[axis] = sign * 0.9
                self.assertEqual(quantize_arm_action(delta), Action.WRIST_X_UP + 2 * axis + (sign < 0))
