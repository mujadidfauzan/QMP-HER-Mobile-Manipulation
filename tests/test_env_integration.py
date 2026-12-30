import json
import os
from pathlib import Path
import unittest

import numpy as np

from mobile_qmp_her.algorithms.replay import Episode, EpisodeReplay, Transition, snapshot
from mobile_qmp_her.envs.factory import EnvironmentFactory
from mobile_qmp_her.envs.task_sampler import load_scenarios
from mobile_qmp_her.envs.thor_controller import Action, LEGAL_ACTIONS, UNITY_COMMIT, command_for
from mobile_qmp_her.evaluate import pick_and_lift
from mobile_qmp_her.goals import Task, wrap_angle
from mobile_qmp_her.qualify_continuous import same_obstacle
from mobile_qmp_her.scripted_demo import ACTIONS, rollout

MANIFEST = Path(__file__).resolve().parents[1] / "manifests" / "pilot.json"


class PrimitiveManifestTests(unittest.TestCase):
    def test_intermediate_starts_preserve_comparison_splits(self):
        source = json.loads(MANIFEST.with_name("phase4-reach-pregrasp.json").read_text())
        path = MANIFEST.with_name("phase4-reach-curriculum.json")
        curriculum = json.loads(path.read_text())
        for split in ("validation", "test"):
            self.assertEqual(curriculum["splits"][split], source["splits"][split])

        anchors = {row["id"]: row for row in source["splits"]["train"]}
        self.assertEqual(curriculum["splits"]["train"][:len(anchors)], list(anchors.values()))
        train = load_scenarios(path, Task.REACHING, "train", unity_commit=UNITY_COMMIT)
        variants = [scenario for scenario in train if scenario.id.endswith("-mid-start")]
        self.assertEqual(len(train), 86)
        self.assertEqual(len(variants), 17)
        for scenario in variants:
            anchor = anchors[scenario.source_id]
            self.assertEqual(scenario.scene, anchor["scene"])
            self.assertEqual(scenario.object_id, anchor["object_id"])
            self.assertEqual(scenario.start, tuple(anchor["start"]))
            delta = (scenario.yaw_degrees - anchor["yaw_degrees"] + 180) % 360 - 180
            self.assertIn(round(delta, 6), (-6.0, -4.0, 4.0, 6.0))
            self.assertTrue(scenario.continuous_reference)

    def test_alternate_validation_preserves_targets_and_records_coverage(self):
        source = json.loads(MANIFEST.with_name("phase4-reach-pregrasp.json").read_text())
        path = MANIFEST.with_name("phase4-reach-validation-v2.json")
        benchmark = json.loads(path.read_text())
        for split in ("train", "test"):
            self.assertEqual(benchmark["splits"][split], source["splits"][split])

        scenarios = load_scenarios(path, Task.REACHING, "validation", unity_commit=UNITY_COMMIT)
        verified = set(benchmark["validation_audit"]["verified"])
        unverified = set(benchmark["validation_audit"]["unverified"])
        self.assertEqual(len(scenarios), 9)
        self.assertTrue(verified.isdisjoint(unverified))
        self.assertEqual(verified | unverified, {scenario.id for scenario in scenarios})
        anchors = {row["id"]: row for row in source["splits"]["validation"]}
        for scenario in scenarios:
            anchor = anchors[scenario.source_id or scenario.id]
            self.assertEqual(scenario.scene, anchor["scene"])
            self.assertEqual(scenario.object_id, anchor["object_id"])
            self.assertEqual(scenario.supports, tuple(anchor["supports"]))

    def test_pregrasp_starts_extend_only_the_reaching_train_split(self):
        source = json.loads(MANIFEST.with_name("phase4-reach-contact.json").read_text())
        path = MANIFEST.with_name("phase4-reach-pregrasp.json")
        pregrasp = json.loads(path.read_text())
        for split in ("validation", "test"):
            self.assertEqual(pregrasp["splits"][split], source["splits"][split])

        anchors = {row["id"]: row for row in source["splits"]["train"]}
        train = load_scenarios(path, Task.REACHING, "train", unity_commit=UNITY_COMMIT)
        variants = [scenario for scenario in train if scenario.id.endswith("-pregrasp")]
        self.assertEqual(len(train), 69)
        self.assertEqual(len(variants), 17)
        self.assertEqual(pregrasp["splits"]["train"][:len(anchors)], list(anchors.values()))
        for scenario in variants:
            anchor = anchors[scenario.source_id]
            self.assertEqual(scenario.scene, anchor["scene"])
            self.assertEqual(scenario.object_id, anchor["object_id"])
            self.assertEqual(scenario.start, tuple(anchor["start"]))
            self.assertNotEqual(scenario.wrist, tuple(anchor["wrist"]))
            self.assertTrue(scenario.continuous_reference)

    def test_oven_door_colliders_share_obstacle_without_matching_other_ovens(self):
        collision = "Collided with static structure in scene: 'OVENDOORBOTTOM.000', could not reach target"
        self.assertTrue(same_obstacle("OVENDOOR.000", collision))
        self.assertFalse(same_obstacle("OVENDOOR.001", collision))
        self.assertFalse(same_obstacle("DiningTable", collision))

    def test_randomized_training_manifest_preserves_held_out_fixtures(self):
        source = json.loads(MANIFEST.with_name("phase4-continuous.json").read_text())
        randomized = json.loads(MANIFEST.with_name("phase4-randomized.json").read_text())
        for split in ("validation", "test"):
            self.assertEqual(randomized["splits"][split], source["splits"][split])
        anchors = {row["id"]: row for row in source["splits"]["train"]}
        for row in randomized["splits"]["train"]:
            anchor = anchors[row["source_id"]]
            self.assertEqual(row["scene"], anchor["scene"])
            self.assertNotEqual(row["start"], anchor["start"])
            self.assertNotEqual(row["yaw_degrees"], anchor["yaw_degrees"])
            if row["task"] == "navigation":
                self.assertNotEqual(row["goal"], anchor["goal"])
                self.assertTrue(row["blocked_reference"])
            else:
                self.assertEqual(row["object_id"], anchor["object_id"])
                self.assertEqual(row["supports"], anchor["supports"])
                self.assertEqual(len(row["object_spawn_position"]), 3)
                self.assertEqual(len(row["object_spawn_rotation"]), 3)
                self.assertEqual(len(row["object_reset_position"]), 3)
                self.assertEqual(len(row["object_reset_rotation"]), 3)

    def test_phase4_continuous_requires_qualified_detours_and_tabletop_objects(self):
        manifest = MANIFEST.with_name("phase4-continuous.json")
        for task, action_dims in ((Task.NAVIGATION, 2), (Task.REACHING, 4)):
            for split in ("train", "validation", "test"):
                scenarios = load_scenarios(manifest, task, split, unity_commit=UNITY_COMMIT)
                self.assertGreaterEqual(len({scenario.scene for scenario in scenarios}), 2)
                for scenario in scenarios:
                    actions = np.asarray(scenario.continuous_reference, dtype=np.float32)
                    self.assertGreater(len(actions), 0)
                    self.assertEqual(actions.shape[1], action_dims)
                    self.assertTrue(np.all(np.abs(actions) <= 1))
                    if task is Task.NAVIGATION:
                        self.assertTrue(scenario.blocked_reference)
                        self.assertTrue(scenario.obstacle_collider)
                    else:
                        self.assertTrue(scenario.object_id)
                        self.assertEqual(len(scenario.supports), 1)

    def test_phase4_has_disjoint_scene_coverage_and_legal_reference_actions(self):
        manifest = MANIFEST.with_name("phase4-primitives.json")
        for task in (Task.NAVIGATION, Task.REACHING):
            seen_scenes = set()
            for split in ("train", "validation", "test"):
                scenarios = load_scenarios(manifest, task, split, unity_commit=UNITY_COMMIT)
                scenes = {scenario.scene for scenario in scenarios}
                self.assertTrue(seen_scenes.isdisjoint(scenes))
                self.assertGreaterEqual(len(scenes), 2)
                for scenario in scenarios:
                    self.assertTrue(scenario.reference_actions)
                    self.assertTrue(set(scenario.reference_actions).issubset(LEGAL_ACTIONS[task]))
                seen_scenes.update(scenes)


@unittest.skipUnless(os.environ.get("RUN_THOR") == "1", "requires the pinned Unity build")
class ThorIntegrationTests(unittest.TestCase):
    def test_distant_placement_starts_and_island_detour(self):
        env = EnvironmentFactory("placement", str(MANIFEST.with_name("phase6-placement-distant.json")),
                                 primitive_context=True)(0)
        try:
            for scenario in env.scenarios:
                with self.subTest(scenario=scenario.id):
                    options = {"scenario_id": scenario.id}
                    observation, _ = env.reset(seed=11, options=options)
                    metadata = env.controller.last_event.metadata
                    self.assertNotIn(scenario.object_id, metadata["arm"]["pickupableObjects"])
                    distance = np.linalg.norm(observation["achieved_goal"][[0, 2]] - np.asarray(scenario.start)[[0, 2]])
                    self.assertGreater(distance, 1.0)
                    if scenario.id.endswith("island-detour"):
                        for _ in range(7):
                            _, _, _, _, info = env.step(Action.FORWARD)
                        self.assertIn("StandardIslandHeight", info["action_error"])
                        env.reset(seed=11, options=options)
                    for index, action in enumerate(scenario.reference_actions, 1):
                        _, _, terminated, truncated, info = env.step(action)
                        self.assertTrue(info["action_success"], info["action_error"])
                        self.assertFalse(truncated)
                        self.assertEqual(terminated, index == len(scenario.reference_actions))
                    self.assertTrue(info["success"] and info["release_event"])
        finally:
            env.close()

    def test_q_switch_inputs_follow_the_scripted_placement_state(self):
        from mobile_qmp_her.algorithms.q_switch import RELEASE_CLEARANCE_M, primitive_inputs

        env = EnvironmentFactory("placement", str(MANIFEST.with_name("phase6-placement-pilot.json")),
                                 primitive_context=True)(0)
        try:
            state, info = env.reset(seed=11)
            proposals = {name: data for name, _, data in primitive_inputs(state, info, 0.10)}
            self.assertEqual(set(proposals), {"source_approach", "destination_approach", "reach"})
            np.testing.assert_allclose(proposals["reach"][-6:-3],
                                       info["target_center"] - info["hand_position"], atol=1e-6)
            for action in ACTIONS:
                if action in (Action.PICKUP, Action.RELEASE):
                    approach = info["source_approach" if action == Action.PICKUP else "destination_approach"]
                    base_x, _, base_z = info["base_position"]
                    np.testing.assert_allclose((base_x, base_z, np.deg2rad(info["base_yaw_deg"])), approach, atol=1e-4)
                if action == Action.RELEASE:
                    proposals = {name: data for name, _, data in primitive_inputs(state, info, 0.10)}
                    np.testing.assert_allclose(proposals["place"][-6:-3],
                                               env.goal[:3] - state["achieved_goal"][:3] + (0, RELEASE_CLEARANCE_M, 0),
                                               atol=1e-6)
                state, _, _, _, info = env.step(action)
                if action == Action.PICKUP:
                    self.assertTrue(info["pickup_event"])
                    self.assertAlmostEqual(info["object_rise_m"], 0.0)
                    proposals = {name: data for name, _, data in primitive_inputs(state, info, 0.10)}
                    np.testing.assert_allclose(proposals["lift"][-3:], (1.0, 1.0, 0.10), atol=1e-6)
            self.assertTrue(info["success"] and info["release_event"])
            self.assertIsNone(info["pickup_center"])
            _, info = env.reset(seed=11)
            self.assertIsNone(info["pickup_center"])
        finally:
            env.close()

    def test_reach_lift_continues_through_pickup_and_requires_object_rise(self):
        manifest = MANIFEST.with_name("phase4-reach-contact.json")
        env = EnvironmentFactory("reaching", str(manifest), split="test", continuous=True,
                                 require_object_contact=True, lift_height_m=0.10)(0)
        try:
            observation, _ = env.reset(options={"scenario_id": "floorplan30-tabletop-01"})
            np.testing.assert_allclose(observation["desired_goal"][4], 0.10)
            for action in env.scenario.continuous_reference:
                observation, reward, terminated, truncated, info = env.step(action)
                if info["held"]:
                    break
            self.assertTrue(info["held"])
            self.assertFalse(terminated or truncated)
            self.assertEqual(reward, -1)
            self.assertAlmostEqual(info["object_rise_m"], 0.0)
            _, reward, terminated, _, info = env.step((0.0, 0.0, 0.0, 1.0))
            self.assertFalse(terminated)
            self.assertEqual(reward, -1)
            _, reward, terminated, _, info = env.step((0.0, 0.0, 0.0, 1.0))
            self.assertTrue(terminated and info["success"] and info["held"])
            self.assertEqual(reward, 0)
            self.assertAlmostEqual(info["object_rise_m"], 0.10, places=4)
        finally:
            env.close()

    def test_pick_and_lift_raises_the_held_target(self):
        env = EnvironmentFactory("placement", str(MANIFEST))(0)
        try:
            _, start = env.reset(seed=0)
            for action in ACTIONS[:ACTIONS.index(Action.PICKUP)]:
                env.step(action)
            initial_y = env.target(env.controller.last_event.metadata)["position"]["y"]
            result = pick_and_lift(env, 0.10)
            self.assertTrue(result["success"], result)
            metadata = env.controller.last_event.metadata
            self.assertIn(start["object_id"], metadata["arm"]["heldObjects"])
            self.assertAlmostEqual(env.target(metadata)["position"]["y"] - initial_y, 0.10, places=3)
        finally:
            env.close()

    def test_seeded_action_gains_scale_continuous_motion(self):
        factory = EnvironmentFactory("navigation", str(MANIFEST), continuous=True, action_gain_jitter=0.1)
        env = factory(0)
        try:
            options = {"scenario_id": "floorplan1-nav-straight"}
            before, first = env.reset(seed=7, options=options)
            _, again = env.reset(seed=7, options=options)
            self.assertEqual(first["action_gains"], again["action_gains"])
            after, _, _, _, step = env.step(np.array([0.4, 0.5], np.float32))
            self.assertEqual(again["action_gains"], step["action_gains"])
            delta = after["achieved_goal"] - before["achieved_goal"]
            np.testing.assert_allclose(np.linalg.norm(delta[:2]), 0.04 * first["action_gains"][0], atol=1e-4)
            np.testing.assert_allclose(np.rad2deg(wrap_angle(delta[2])), 7.5 * first["action_gains"][1], atol=1e-3)
            _, later = env.reset(seed=8, options=options)
            self.assertNotEqual(again["action_gains"], later["action_gains"])
            nominal_rng = np.random.default_rng(29)
            for seed in (29, None, None):
                _, info = env.reset(seed=seed)
                self.assertEqual(info["scenario_id"], env.scenarios[nominal_rng.integers(len(env.scenarios))].id)
        finally:
            env.close()

    def test_navigation_and_wrist_actions(self):
        nav = EnvironmentFactory("navigation", str(MANIFEST))(0)
        try:
            options = {"scenario_id": "floorplan1-nav-straight"}
            first, info = nav.reset(seed=2, options=options)
            self.assertTrue(nav.observation_space.contains(first))
            with self.assertRaises(ValueError):
                nav.step(Action.PICKUP)
            for _ in range(5):
                _, reward, terminated, _, info = nav.step(Action.FORWARD)
                if terminated:
                    break
            self.assertTrue(info["success"])
            self.assertEqual(reward, 0)
            again, _ = nav.reset(seed=2, options=options)
            for key in first:
                np.testing.assert_allclose(first[key], again[key], atol=0.001)
        finally:
            nav.close()

        reach = EnvironmentFactory("reaching", str(MANIFEST))(0)
        try:
            first, info = reach.reset(seed=2)
            self.assertTrue(reach.observation_space.contains(first))
            first_height = info["arm_base_y"]
            after, _, _, _, info = reach.step(Action.ARM_BASE_UP)
            self.assertAlmostEqual(info["arm_base_y"] - first_height, 0.05, places=3)
            self.assertAlmostEqual(float(after["achieved_goal"][1] - first["achieved_goal"][1]), 0.05, places=3)
            motion = command_for(Action.BACKWARD, reach.controller.last_event.metadata, reach.config)
            self.assertEqual(motion["ahead"], -0.10)
            for _ in range(3):
                _, _, terminated, _, info = reach.step(Action.WRIST_Y_UP)
                if terminated:
                    break
            self.assertTrue(info["success"])
        finally:
            reach.close()

    def test_pickup_release_history_and_offline_replay(self):
        env = EnvironmentFactory("placement", str(MANIFEST))(0)
        try:
            _, _ = env.reset(seed=2)
            _, reward, _, _, info = env.step(Action.RELEASE)
            self.assertEqual(reward, -1)
            self.assertFalse(info["release_event"])
            _, reward, _, _, info = env.step(Action.PICKUP)
            self.assertEqual(reward, -1)
            self.assertFalse(info["pickup_event"])
            trace, _ = rollout(env)
            self.assertTrue(trace[-1]["info"]["success"])
            self.assertTrue(trace[-1]["info"]["stable"])
            self.assertEqual(trace[-1]["observation"]["achieved_goal"][3], 2)
            self.assertFalse(trace[-1]["info"]["held"])
            self.assertTrue(any(row["info"].get("pickup_event") for row in trace))
            self.assertTrue(trace[-1]["info"]["release_event"])
            self.assertNotEqual(trace[0]["info"]["base_position"], trace[-1]["info"]["base_position"])
            states = [snapshot(row["observation"]) for row in trace]
            steps = []
            for index, entry in enumerate(trace[1:]):
                reward, terminated = env.goal_spec.outcome(
                    states[index + 1]["achieved_goal"], states[index]["desired_goal"],
                    physical_failure=entry["info"]["physical_failure"],
                )
                self.assertEqual(float(reward), entry["reward"])
                self.assertEqual(bool(terminated), entry["terminated"])
                steps.append(Transition(
                    states[index], entry["action"], entry["reward"], states[index + 1],
                    entry["terminated"], entry["truncated"], object_id=entry["info"]["object_id"],
                ))
            episode = Episode(("simulator", 0, 0), tuple(steps))
            replay = EpisodeReplay(env.goal_spec, 100, seed=1)
            replay.add(episode)
            relabeled = replay.sample_transition(episode, len(steps) - 1, future_index=len(steps) - 1)
            self.assertTrue(relabeled.relabeled)
            self.assertEqual(relabeled.reward, 0.0)
            self.assertFalse(relabeled.bootstrap)
        finally:
            env.close()
