from dataclasses import asdict
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from mobile_qmp_her.algorithms.discrete_sac import DiscreteSAC
from mobile_qmp_her.evaluate import evaluate
from mobile_qmp_her.train import RunConfig


class SACTests(unittest.TestCase):
    def test_updates_and_legal_global_actions(self):
        torch.manual_seed(3)
        torch.set_num_threads(1)
        learner = DiscreteSAC(3, np.int64(14), (4, 11), hidden_sizes=(8,))
        initial = [p.detach().clone() for p in learner.actor.parameters()]
        batch = {
            "observations": np.ones((4, 3), dtype=np.float32),
            "next_observations": np.zeros((4, 3), dtype=np.float32),
            "actions": np.array([4, 11, 4, 11]),
            "rewards": np.array([0, -1, -1, 0], dtype=np.float32),
            "bootstrap": np.array([0, 1, 1, 0], dtype=np.float32),
        }
        losses = learner.update(batch)
        self.assertTrue(all(np.isfinite(loss) for loss in losses.values()))
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(initial, learner.actor.parameters())))
        for deterministic in (True, False):
            actions = learner.act(batch["observations"], deterministic=deterministic)
            self.assertTrue(set(actions).issubset({4, 11}))
        checkpoint = BytesIO()
        torch.save(learner.checkpoint(), checkpoint)
        checkpoint.seek(0)
        restored = torch.load(checkpoint, weights_only=True)
        self.assertEqual(restored["action_count"], 14)

    def test_evaluate_from_actor_only_checkpoint(self):
        learner = DiscreteSAC(4, 2, (0, 1), hidden_sizes=(8,))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "actor.pt"
            torch.save({
                "learner": learner.actor_checkpoint(),
                "run": {"config": asdict(RunConfig())},
            }, path)
            result = evaluate(path, episodes=2)
        self.assertEqual(result["episodes"], 2)
        self.assertEqual(result["results"][0]["scenario"], "toy-reach")
        self.assertEqual(result["collision_episode_rate"], 0.0)
        self.assertGreaterEqual(result["results"][0]["final_position_error_m"], 0)
