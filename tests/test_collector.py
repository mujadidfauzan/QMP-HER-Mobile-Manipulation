import unittest

from mobile_qmp_her.collector import CollectorError, ParallelCollector
from mobile_qmp_her.envs.factory import EnvironmentFactory, ToyReachEnv


class FailingToy(ToyReachEnv):
    def step(self, action):
        raise RuntimeError("intentional worker test failure")


def failing_worker(worker_id):
    return FailingToy(horizon=1) if worker_id else ToyReachEnv(horizon=1)


class CollectorTests(unittest.TestCase):
    def test_episode_boundaries_and_exact_transition_count(self):
        factory = EnvironmentFactory(horizon=1)
        with ParallelCollector(factory, 2, seed=38, run_id="test", startup_batch=1) as collector:
            records = collector.collect([0, 1])
            self.assertEqual(records.accepted, 2)
            self.assertNotEqual(records.episodes[0].key, records.episodes[1].key)
            self.assertEqual(records.infos[0]["step_id"], 1)
            last = records.episodes[1].transitions[-1]
            self.assertTrue(last.truncated)
            self.assertEqual(float(last.next_observation["achieved_goal"][0]), 0.25)
            self.assertEqual(float(collector.observations[1]["achieved_goal"][0]), 0.0)
            self.assertEqual(collector.infos[1], {"scenario_id": "toy-reach"})
            next_batch = collector.collect([0])
            self.assertEqual(next_batch.episodes[0].key, ("test", 0, 1))
            self.assertEqual(collector.accepted, 3)

    def test_worker_failure_does_not_invent_a_transition(self):
        with ParallelCollector(failing_worker, 2, seed=38, run_id="test") as collector:
            with self.assertRaisesRegex(CollectorError, "intentional worker test failure"):
                collector.collect([0, 1])
            self.assertEqual(collector.accepted, 0)
            self.assertEqual(collector.worker_errors, 1)
