"""Soft Actor-Critic with a squashed Gaussian policy and learned temperature."""

from copy import deepcopy
import math

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F

from mobile_qmp_her.algorithms.discrete_sac import network


class GaussianActor(nn.Module):
    def __init__(self, input_size, action_dims, hidden_sizes):
        super().__init__()
        self.policy = network(input_size, 2 * action_dims, hidden_sizes)

    def forward(self, observations):
        mean, _ = self.policy(observations).chunk(2, dim=-1)
        return mean.tanh()

    def sample(self, observations):
        mean, log_std = self.policy(observations).chunk(2, dim=-1)
        distribution = Normal(mean, log_std.clamp(-20, 2).exp())
        raw = distribution.rsample()
        log_jacobian = 2 * (math.log(2) - raw - F.softplus(-2 * raw))
        return raw.tanh(), (distribution.log_prob(raw) - log_jacobian).sum(dim=-1)


class ContinuousSAC:
    def __init__(self, input_size, action_dims, *, device, hidden_sizes, learning_rate, gamma, alpha, tau):
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but PyTorch cannot access a CUDA device")
        self.input_size = int(input_size)
        self.action_dims = int(action_dims)
        self.hidden_sizes = tuple(map(int, hidden_sizes))
        self.legal_actions = None
        self.gamma, self.tau = gamma, tau
        self.target_entropy = -self.action_dims
        self.actor = GaussianActor(input_size, self.action_dims, self.hidden_sizes).to(self.device)
        self.critics = nn.ModuleList(
            [network(input_size + self.action_dims, 1, self.hidden_sizes) for _ in range(2)]
        ).to(self.device)
        self.targets = deepcopy(self.critics).requires_grad_(False)
        self.log_alpha = torch.tensor(math.log(alpha), device=self.device, requires_grad=True)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=learning_rate)
        self.critic_optimizer = torch.optim.Adam(self.critics.parameters(), lr=learning_rate)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=learning_rate)

    @torch.no_grad()
    def act(self, observations, *, deterministic=False):
        tensor = torch.as_tensor(np.atleast_2d(observations), dtype=torch.float32, device=self.device)
        action = self.actor(tensor) if deterministic else self.actor.sample(tensor)[0]
        return action.cpu().numpy()

    def update(self, batch):
        data = {key: torch.as_tensor(value, device=self.device) for key, value in batch.items()}
        observations, actions = data["observations"], data["actions"].float()
        alpha = self.log_alpha.detach().exp()
        with torch.no_grad():
            next_actions, next_log_prob = self.actor.sample(data["next_observations"])
            next_inputs = torch.cat((data["next_observations"], next_actions), dim=1)
            minimum_q = torch.minimum(*(critic(next_inputs).squeeze(-1) for critic in self.targets))
            target = data["rewards"] + self.gamma * data["bootstrap"] * (minimum_q - alpha * next_log_prob)

        critic_inputs = torch.cat((observations, actions), dim=1)
        critic_loss = sum(F.mse_loss(critic(critic_inputs).squeeze(-1), target) for critic in self.critics)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        self.critics.requires_grad_(False)
        sampled, log_prob = self.actor.sample(observations)
        policy_inputs = torch.cat((observations, sampled), dim=1)
        policy_q = torch.minimum(*(critic(policy_inputs).squeeze(-1) for critic in self.critics))
        actor_loss = (alpha * log_prob - policy_q).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        self.critics.requires_grad_(True)

        alpha_loss = -(self.log_alpha * (log_prob.detach() + self.target_entropy)).mean()
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()
        with torch.no_grad():
            for target_parameter, parameter in zip(self.targets.parameters(), self.critics.parameters()):
                target_parameter.lerp_(parameter, self.tau)
        return {
            "critic_loss": critic_loss.item(), "actor_loss": actor_loss.item(),
            "entropy_temperature": self.log_alpha.detach().exp().item(), "policy_entropy": -log_prob.detach().mean().item(),
        }

    def actor_checkpoint(self):
        return {
            "input_size": self.input_size, "action_dims": self.action_dims, "hidden_sizes": self.hidden_sizes,
            "actor": self.actor.state_dict(),
        }

    def checkpoint(self):
        return {
            **self.actor_checkpoint(), "gamma": self.gamma, "tau": self.tau, "log_alpha": self.log_alpha.detach(),
            "critics": self.critics.state_dict(), "targets": self.targets.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(), "critic_optimizer": self.critic_optimizer.state_dict(),
            "alpha_optimizer": self.alpha_optimizer.state_dict(),
        }
