"""Discrete SAC with a categorical actor, two critics and target critics."""

from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def network(input_size, action_count, hidden_sizes):
    layers = []
    for hidden_size in hidden_sizes:
        layers.extend((nn.Linear(input_size, hidden_size), nn.ReLU()))
        input_size = hidden_size
    layers.append(nn.Linear(input_size, action_count))
    return nn.Sequential(*layers)


class DiscreteSAC:
    def __init__(
        self, input_size, action_count, legal_actions, *, device="cpu", hidden_sizes=(256, 256),
        learning_rate=3e-4, gamma=0.99, alpha=0.05, tau=0.005,
    ):
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but PyTorch cannot access a CUDA device")
        self.legal_actions = torch.as_tensor(legal_actions, dtype=torch.long, device=self.device)
        self.input_size, self.action_count = int(input_size), int(action_count)
        self.hidden_sizes = tuple(map(int, hidden_sizes))
        self.gamma, self.alpha, self.tau = gamma, alpha, tau
        self.actor = network(self.input_size, self.action_count, self.hidden_sizes).to(self.device)
        self.critics = nn.ModuleList(
            [network(self.input_size, self.action_count, self.hidden_sizes) for _ in range(2)]
        ).to(self.device)
        self.targets = deepcopy(self.critics).requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=learning_rate)
        self.critic_optimizer = torch.optim.Adam(self.critics.parameters(), lr=learning_rate)

    def distribution(self, observations):
        logits = self.actor(observations).index_select(1, self.legal_actions)
        log_probabilities = torch.log_softmax(logits, dim=1)
        return log_probabilities.exp(), log_probabilities

    @torch.no_grad()
    def act(self, observations, *, deterministic=False):
        tensor = torch.as_tensor(np.atleast_2d(observations), dtype=torch.float32, device=self.device)
        probabilities, _ = self.distribution(tensor)
        indices = probabilities.argmax(dim=1) if deterministic else torch.multinomial(probabilities, 1).squeeze(1)
        return self.legal_actions[indices].cpu().numpy()

    def update(self, batch):
        data = {key: torch.as_tensor(value, device=self.device) for key, value in batch.items()}
        observations, actions = data["observations"], data["actions"].long().unsqueeze(1)
        with torch.no_grad():
            probabilities, log_probabilities = self.distribution(data["next_observations"])
            q = torch.minimum(*(critic(data["next_observations"]) for critic in self.targets))
            soft_value = (probabilities * (q.index_select(1, self.legal_actions) - self.alpha * log_probabilities)).sum(1)
            target = data["rewards"] + self.gamma * data["bootstrap"] * soft_value

        critic_loss = sum(
            F.mse_loss(critic(observations).gather(1, actions).squeeze(1), target) for critic in self.critics
        )
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        with torch.no_grad():
            q = torch.minimum(*(critic(observations) for critic in self.critics)).index_select(1, self.legal_actions)
        probabilities, log_probabilities = self.distribution(observations)
        actor_loss = (probabilities * (self.alpha * log_probabilities - q)).sum(1).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        with torch.no_grad():
            for target_parameter, parameter in zip(self.targets.parameters(), self.critics.parameters()):
                target_parameter.lerp_(parameter, self.tau)
        return {"critic_loss": critic_loss.item(), "actor_loss": actor_loss.item()}

    def actor_checkpoint(self):
        return {
            "input_size": self.input_size,
            "action_count": self.action_count,
            "legal_actions": self.legal_actions.tolist(),
            "hidden_sizes": self.hidden_sizes,
            "actor": self.actor.state_dict(),
        }

    def checkpoint(self):
        return {
            **self.actor_checkpoint(),
            "gamma": self.gamma,
            "alpha": self.alpha,
            "tau": self.tau,
            "critics": self.critics.state_dict(),
            "targets": self.targets.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
        }
