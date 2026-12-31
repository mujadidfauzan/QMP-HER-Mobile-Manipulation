"""Frozen primitive proposals for discrete SAC placement collection."""

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from mobile_qmp_her.envs.base_env import SHARED_STATE_SIZE, TOLERANCES
from mobile_qmp_her.envs.thor_controller import Action, LEGAL_ACTIONS
from mobile_qmp_her.goals import GoalSpec, ReachLiftGoalSpec, Task, world_to_base, wrap_angle


NAVIGATION = GoalSpec(Task.NAVIGATION, TOLERANCES[Task.NAVIGATION])
REACH_LIFT = ReachLiftGoalSpec(Task.REACHING, TOLERANCES[Task.REACHING], require_object_contact=True)
RELEASE_CLEARANCE_M = 0.15


def quantize_arm_action(action):
    """Use the sign and strongest normalized component in the wrist XYZ/lift order."""
    axis = int(np.abs(action).argmax())
    if action[axis] == 0:
        return None
    return int(Action.WRIST_X_UP) + 2 * axis + int(action[axis] < 0)


def rank_candidates(scores, candidates, legal_actions):
    """Deduplicate by action and break equal Q scores by ascending global index."""
    legal = sorted(legal_actions)
    proposed = sorted(set(candidates).intersection(legal))
    return max(proposed, key=scores.__getitem__), max(legal, key=scores.__getitem__)


def at_approach_pose(base_pose, goal):
    return (np.linalg.norm(goal[:2] - base_pose[:2]) <= 0.05
            and abs(wrap_angle(goal[2] - base_pose[2])) <= np.deg2rad(7.5))


def primitive_inputs(observation, info, lift_height):
    """Produce primitive policy inputs from the current placement state, in their native frames."""
    state = observation["observation"][:SHARED_STATE_SIZE]
    base = np.asarray(info["base_position"])
    yaw = np.deg2rad(info["base_yaw_deg"])
    base_pose = np.asarray((base[0], base[2], yaw))
    for source in ("source_approach", "destination_approach"):
        goal = np.asarray(info[source])
        if not at_approach_pose(base_pose, goal):
            yield source, NAVIGATION, NAVIGATION.policy_input({
                "observation": state, "achieved_goal": base_pose, "desired_goal": goal,
            })

    if info["target_center"] is None:
        return
    held = info["held"]
    hand = np.asarray(info["hand_position"])
    rise = info["object_rise_m"]
    if held:
        goals = []
        if info["pickup_center"] is not None and rise < lift_height:
            goals.append(("lift", info["pickup_center"], 1.0, lift_height))
        object_offset = observation["achieved_goal"][:3] - hand
        placement_hand = observation["desired_goal"][:3] - object_offset + (0, RELEASE_CLEARANCE_M, 0)
        goals.append(("place", placement_hand, 0.0, 0.0))
    else:
        goals = [("reach", info["target_center"], 1.0, lift_height)]

    for source, goal, contact, desired_rise in goals:
        local = world_to_base(goal - base, yaw)
        # Coarse forward workspace filter. Unity remains responsible for collision checks.
        if (not np.isfinite(local).all() or abs(local[0]) > 0.65 or not 0.10 <= local[2] <= 1.05
                or not -0.25 <= local[1] <= 1.10 or np.linalg.norm(goal - hand) > 0.60):
            continue
        yield source, REACH_LIFT, REACH_LIFT.policy_input({
            "observation": state, "achieved_goal": np.asarray((*hand, held, rise)),
            "desired_goal": np.asarray((*goal, contact, desired_rise)),
        })


def parameter_hash(actor):
    digest = sha256()
    for name, value in actor.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


class QSwitch:
    def __init__(self, nav_checkpoint, reach_checkpoint, learner):
        from mobile_qmp_her.evaluate import load_evaluation_actor

        self.learner = learner
        self.device = learner.device
        self.legal_actions = tuple(learner.legal_actions.tolist())
        with torch.random.fork_rng(devices=[]):
            nav, nav_actions, nav_config = load_evaluation_actor(nav_checkpoint, self.device)
            reach, reach_actions, reach_config = load_evaluation_actor(reach_checkpoint, self.device)
        if (nav_config.task != "navigation" or nav_config.action_mode != "discrete"
                or tuple(nav_actions or ()) != LEGAL_ACTIONS[Task.NAVIGATION]):
            raise ValueError("Q-switch expects the discrete Navigation checkpoint with global action indices")
        if (reach_config.task != "reaching" or reach_config.action_mode != "continuous"
                or reach_actions is not None or reach_config.lift_height_m is None):
            raise ValueError("Q-switch expects the continuous Reach-and-Lift checkpoint")
        self.lift_height = reach_config.lift_height_m
        self.nav_indices = torch.as_tensor(nav_actions, device=self.device)
        self.actors = {Task.NAVIGATION: nav, Task.REACHING: reach}
        self.provenance = {}
        with torch.inference_mode():
            for spec, path, expected in ((NAVIGATION, nav_checkpoint, len(Action)), (REACH_LIFT, reach_checkpoint, 4)):
                actor = self.actors[spec.task].eval().requires_grad_(False)
                probe = torch.zeros((1, SHARED_STATE_SIZE + spec.feature_size), device=self.device)
                if actor(probe).shape != (1, expected):
                    raise ValueError(f"Incompatible {spec.task.value} checkpoint output")
                self.provenance[spec.task.value] = {
                    "checkpoint_sha256": sha256(Path(path).read_bytes()).hexdigest(),
                    "parameters_sha256": parameter_hash(actor),
                }
        self.proposed = Counter()
        self.selected = Counter()
        self.counts = Counter()
        self.score_gap = 0.0

    @torch.inference_mode()
    def select(self, observations, infos, inputs, target_actions, *, primitive_only):
        candidates = [{} if only else {int(action): ["target"]}
                      for action, only in zip(target_actions, primitive_only)]
        proposals = defaultdict(list)
        for i, (observation, info) in enumerate(zip(observations, infos)):
            for source, spec, features in primitive_inputs(observation, info, self.lift_height):
                proposals[spec.task].append((i, source, features))

        for task, rows in proposals.items():
            batch = torch.as_tensor(np.stack([features for _, _, features in rows]), device=self.device)
            output = self.actors[task](batch)
            if task is Task.NAVIGATION:
                actions = self.nav_indices[output.index_select(1, self.nav_indices).argmax(dim=1)].cpu().tolist()
            else:
                actions = [quantize_arm_action(action) for action in output.cpu().numpy()]
            for (i, source, _), action in zip(rows, actions):
                if action is not None:
                    candidates[i].setdefault(action, []).append(source)
                    self.proposed[source] += 1

        batch = torch.as_tensor(inputs, device=self.device)
        scores = torch.minimum(*(critic(batch) for critic in self.learner.targets)).cpu().numpy()
        if not np.isfinite(scores).all():
            raise FloatingPointError("Q-switch critic scores must be finite")
        chosen, decisions = [], []
        for scores_i, pool, info, target, only in zip(scores, candidates, infos, target_actions, primitive_only):
            if not pool:
                chosen.append(int(target))
                decisions.append({"mode": "target_actor_fallback", "selected_sources": ["target"], "candidates": []})
                continue
            action, full_greedy = rank_candidates(scores_i, pool, self.legal_actions)
            chosen.append(action)
            decisions.append({
                "mode": "primitive_q_switch" if only else "q_switch",
                "selected_sources": pool[action],
                "candidates": [
                    {"action": candidate, "sources": sources, "score": float(scores_i[candidate])}
                    for candidate, sources in sorted(pool.items())
                ],
            })
            self.counts["decisions"] += 1
            self.counts["unique_candidates"] += len(pool)
            self.counts["duplicates"] += sum(map(len, pool.values())) - len(pool)
            self.counts["greedy_agreements"] += action == full_greedy
            self.counts["score_ties"] += int(sum(scores_i[candidate] == scores_i[action] for candidate in pool) > 1)
            self.score_gap += float(scores_i[full_greedy] - scores_i[action])
            state = "held" if info["held"] else "free"
            for source in pool[action]:
                self.selected[f"{state}/{source}"] += 1 / len(pool[action])
        return np.asarray(chosen, dtype=np.int64), decisions

    def metrics(self):
        decisions = self.counts["decisions"]
        return {
            "decisions": decisions,
            "candidate_coverage": self.counts["unique_candidates"] / (decisions * len(self.legal_actions)) if decisions else None,
            "duplicate_proposals": self.counts["duplicates"],
            "score_ties": self.counts["score_ties"],
            "full_greedy_agreement": self.counts["greedy_agreements"] / decisions if decisions else None,
            "mean_full_greedy_q_gap": self.score_gap / decisions if decisions else None,
            "primitive_proposals": dict(self.proposed),
            "selected_credit_by_state": dict(self.selected),
        }

    def verify_frozen(self):
        for task, actor in self.actors.items():
            if parameter_hash(actor) != self.provenance[task.value]["parameters_sha256"]:
                raise RuntimeError(f"Frozen {task.value} policy parameters changed")
