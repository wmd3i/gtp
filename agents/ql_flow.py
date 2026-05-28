# Implementation of Flow Q-Learning (FQL)
# https://arxiv.org/abs/2502.02538

import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR

from agents.flow import FlowMatching
from agents.model import VectorFieldMLP
from agents.vision import create_encoder
from agents.helpers import EMA


def build_mlp(input_dim, output_dim, hidden_dim=512, num_layers=4, layer_norm=False):
    layers = []
    in_dim = input_dim
    for _ in range(num_layers):
        layers.append(nn.Linear(in_dim, hidden_dim))
        if layer_norm:
            layers.append(nn.LayerNorm(hidden_dim))
        layers.append(nn.GELU())
        in_dim = hidden_dim
    layers.append(nn.Linear(in_dim, output_dim))
    return nn.Sequential(*layers)


class EncodedVectorFieldMLP(nn.Module):
    def __init__(self, observation_shape, action_dim, encoder_name, device, hidden_dim=512, num_layers=4):
        super().__init__()
        self.device = device
        self.encoder = create_encoder(encoder_name, observation_shape)
        self.net = build_mlp(self.encoder.output_dim + action_dim + 1, action_dim, hidden_dim=hidden_dim, num_layers=num_layers)

    def encode_state(self, state):
        return self.encoder(state)

    def forward(self, x, time, state, encoded_state=False):
        if len(time.shape) == 1:
            time = time.unsqueeze(-1)
        if not encoded_state:
            state = self.encode_state(state)
        inputs = torch.cat([state, x, time], dim=-1)
        return self.net(inputs)


class OneStepPolicy(nn.Module):
    """
    One-step policy π_ω(s, z) that maps noise to action in a single step.
    """

    def __init__(self, state_dim, action_dim, hidden_dim=512, encoder=None):
        super().__init__()
        self.encoder = encoder
        feature_dim = self.encoder.output_dim if self.encoder is not None else state_dim
        if feature_dim is None:
            raise ValueError("state_dim must be provided when encoder is None")
        self.net = build_mlp(feature_dim + action_dim, action_dim, hidden_dim=hidden_dim, num_layers=4)

    def encode_state(self, state):
        if self.encoder is None:
            return state
        return self.encoder(state)

    def forward(self, state, z, encoded_state=False):
        if not encoded_state:
            state = self.encode_state(state)
        x = torch.cat([state, z], dim=-1)
        return self.net(x)


class Critic(nn.Module):
    """Twin Q-network for critic with optional visual encoder."""

    def __init__(self, state_dim, action_dim, hidden_dim=512, layer_norm=True, encoder=None):
        super().__init__()
        self.encoder = encoder
        feature_dim = self.encoder.output_dim if self.encoder is not None else state_dim
        if feature_dim is None:
            raise ValueError("state_dim must be provided when encoder is None")
        self.q1_model = build_mlp(feature_dim + action_dim, 1, hidden_dim=hidden_dim, num_layers=4, layer_norm=layer_norm)
        self.q2_model = build_mlp(feature_dim + action_dim, 1, hidden_dim=hidden_dim, num_layers=4, layer_norm=layer_norm)

    def encode_state(self, state):
        if self.encoder is None:
            return state
        return self.encoder(state)

    def forward(self, state, action, encoded_state=False):
        if not encoded_state:
            state = self.encode_state(state)
        x = torch.cat([state, action], dim=-1)
        return self.q1_model(x), self.q2_model(x)

    def q1(self, state, action, encoded_state=False):
        if not encoded_state:
            state = self.encode_state(state)
        x = torch.cat([state, action], dim=-1)
        return self.q1_model(x)

    def q_min(self, state, action, encoded_state=False):
        q1, q2 = self.forward(state, action, encoded_state=encoded_state)
        return torch.min(q1, q2)


class Flow_QL(object):
    def __init__(
        self,
        state_dim,
        action_dim,
        max_action,
        device,
        discount,
        tau,
        max_q_backup=False,
        eta=1.0,
        alpha=1.0,
        normalize_q_loss=False,
        layer_norm=True,
        q_agg='mean',
        n_timesteps=10,
        ema_decay=0.995,
        step_start_ema=1000,
        update_ema_every=5,
        lr=3e-4,
        lr_decay=False,
        lr_maxt=1000,
        grad_norm=1.0,
        observation_shape=None,
        encoder=None,
    ):
        self.device = device
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.max_action = max_action
        self.discount = discount
        self.tau = tau
        self.eta = eta
        self.alpha = alpha
        self.normalize_q_loss = normalize_q_loss
        self.layer_norm = layer_norm
        self.q_agg = q_agg
        self.max_q_backup = max_q_backup
        self.n_timesteps = n_timesteps
        self.grad_norm = grad_norm
        self.encoder_name = encoder
        self.observation_shape = tuple(observation_shape) if observation_shape is not None else None
        self.is_visual = self.encoder_name is not None

        if self.is_visual:
            if self.observation_shape is None:
                raise ValueError("observation_shape is required when using a visual encoder")
            self.flow_model = EncodedVectorFieldMLP(
                observation_shape=self.observation_shape,
                action_dim=action_dim,
                encoder_name=self.encoder_name,
                device=device,
            )
            self.one_step_policy = OneStepPolicy(
                state_dim=None,
                action_dim=action_dim,
                encoder=create_encoder(self.encoder_name, self.observation_shape),
            ).to(device)
            self.critic = Critic(
                state_dim=None,
                action_dim=action_dim,
                layer_norm=layer_norm,
                encoder=create_encoder(self.encoder_name, self.observation_shape),
            ).to(device)
        else:
            self.flow_model = VectorFieldMLP(state_dim=state_dim, action_dim=action_dim, device=device)
            self.one_step_policy = OneStepPolicy(state_dim=state_dim, action_dim=action_dim).to(device)
            self.critic = Critic(state_dim=state_dim, action_dim=action_dim, layer_norm=layer_norm).to(device)

        self.flow_policy = FlowMatching(
            state_dim=state_dim,
            action_dim=action_dim,
            model=self.flow_model,
            max_action=max_action,
            n_timesteps=n_timesteps,
        ).to(device)
        self.flow_optimizer = torch.optim.Adam(self.flow_policy.parameters(), lr=lr)

        self.one_step_optimizer = torch.optim.Adam(self.one_step_policy.parameters(), lr=lr)
        self.critic_target = copy.deepcopy(self.critic)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=lr)

        self.step = 0
        self.step_start_ema = step_start_ema
        self.ema = EMA(ema_decay)
        self.ema_flow_policy = copy.deepcopy(self.flow_policy)
        self.update_ema_every = update_ema_every

        self.lr_decay = lr_decay
        if lr_decay:
            self.flow_lr_scheduler = CosineAnnealingLR(self.flow_optimizer, T_max=lr_maxt, eta_min=0.0)
            self.one_step_lr_scheduler = CosineAnnealingLR(self.one_step_optimizer, T_max=lr_maxt, eta_min=0.0)
            self.critic_lr_scheduler = CosineAnnealingLR(self.critic_optimizer, T_max=lr_maxt, eta_min=0.0)

    def _state_tensor(self, state):
        state = np.asarray(state)
        if self.is_visual:
            if state.shape == self.observation_shape:
                state = state[None, ...]
            return torch.as_tensor(state, device=self.device)
        state = state.astype(np.float32, copy=False).reshape(1, -1)
        return torch.as_tensor(state, device=self.device)

    def _repeat_state(self, state, repeats):
        if self.is_visual:
            return state.repeat(repeats, 1, 1, 1)
        return torch.repeat_interleave(state, repeats=repeats, dim=0)

    def step_ema(self):
        if self.step < self.step_start_ema:
            return
        self.ema.update_model_average(self.ema_flow_policy, self.flow_policy)

    def train(self, replay_buffer, iterations, batch_size=100, log_writer=None):
        metric = {
            'flow_loss': [],
            'ql_loss': [],
            'distill_loss': [],
            'one_step_loss': [],
            'critic_loss': [],
        }

        for _ in range(iterations):
            state, action, next_state, reward, not_done = replay_buffer.sample(batch_size)

            current_q1, current_q2 = self.critic(state, action)

            with torch.no_grad():
                if self.max_q_backup:
                    next_state_rpt = self._repeat_state(next_state, 10)
                    z_rpt = torch.randn(next_state_rpt.shape[0], self.action_dim, device=self.device)
                    next_action_rpt = self.one_step_policy(next_state_rpt, z_rpt)
                    next_action_rpt = next_action_rpt.clamp(-self.max_action, self.max_action)
                    target_q1, target_q2 = self.critic_target(next_state_rpt, next_action_rpt)
                    target_q1 = target_q1.view(batch_size, 10).max(dim=1, keepdim=True)[0]
                    target_q2 = target_q2.view(batch_size, 10).max(dim=1, keepdim=True)[0]
                    target_q = torch.min(target_q1, target_q2)
                else:
                    z = torch.randn(batch_size, self.action_dim, device=self.device)
                    next_action = self.one_step_policy(next_state, z)
                    next_action = next_action.clamp(-self.max_action, self.max_action)
                    target_q1, target_q2 = self.critic_target(next_state, next_action)
                    if self.q_agg == 'min':
                        target_q = torch.min(target_q1, target_q2)
                    else:
                        target_q = (target_q1 + target_q2) / 2

                target_q = reward + not_done * self.discount * target_q

            critic_loss = (F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)) / 2

            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            if self.grad_norm > 0:
                nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=self.grad_norm)
            self.critic_optimizer.step()

            flow_loss = self.flow_policy.loss(action, state)

            self.flow_optimizer.zero_grad()
            flow_loss.backward()
            if self.grad_norm > 0:
                nn.utils.clip_grad_norm_(self.flow_policy.parameters(), max_norm=self.grad_norm)
            self.flow_optimizer.step()

            z = torch.randn(batch_size, self.action_dim, device=self.device)
            a_pi = self.one_step_policy(state, z)
            a_pi_clipped = a_pi.clamp(-self.max_action, self.max_action)

            with torch.no_grad():
                a_flow = self.flow_policy.sample_from_noise(state, z)

            q1_pi, q2_pi = self.critic(state, a_pi_clipped)
            q_pi = (q1_pi + q2_pi) / 2
            q_loss = -q_pi.mean()
            if self.normalize_q_loss:
                lam = 1.0 / q_pi.abs().mean().detach()
                q_loss = lam * q_loss

            distill_loss = F.mse_loss(a_pi, a_flow)
            one_step_loss = self.alpha * distill_loss + self.eta * q_loss

            self.one_step_optimizer.zero_grad()
            one_step_loss.backward()
            if self.grad_norm > 0:
                nn.utils.clip_grad_norm_(self.one_step_policy.parameters(), max_norm=self.grad_norm)
            self.one_step_optimizer.step()

            if self.step % self.update_ema_every == 0:
                self.step_ema()

            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

            self.step += 1

            if log_writer is not None:
                log_writer.add_scalar('Flow Loss', flow_loss.item(), self.step)
                log_writer.add_scalar('QL Loss', q_loss.item(), self.step)
                log_writer.add_scalar('Distill Loss', distill_loss.item(), self.step)
                log_writer.add_scalar('One-Step Loss', one_step_loss.item(), self.step)
                log_writer.add_scalar('Critic Loss', critic_loss.item(), self.step)

            metric['flow_loss'].append(flow_loss.item())
            metric['ql_loss'].append(q_loss.item())
            metric['distill_loss'].append(distill_loss.item())
            metric['one_step_loss'].append(one_step_loss.item())
            metric['critic_loss'].append(critic_loss.item())

        if self.lr_decay:
            self.flow_lr_scheduler.step()
            self.one_step_lr_scheduler.step()
            self.critic_lr_scheduler.step()

        return metric

    def sample_action(self, state):
        state = self._state_tensor(state)
        with torch.no_grad():
            z = torch.randn(state.shape[0], self.action_dim, device=self.device)
            action = self.one_step_policy(state, z)
            action = action.clamp(-self.max_action, self.max_action)
        return action[0].cpu().data.numpy().flatten()

    def sample_action_best_of_n(self, state, n=50):
        state = self._state_tensor(state)
        state_rpt = self._repeat_state(state, n)

        with torch.no_grad():
            z = torch.randn(state_rpt.shape[0], self.action_dim, device=self.device)
            action = self.one_step_policy(state_rpt, z)
            action = action.clamp(-self.max_action, self.max_action)
            q_value = self.critic_target.q_min(state_rpt, action).flatten()
            idx = torch.multinomial(F.softmax(q_value, dim=0), 1)

        return action[idx].cpu().data.numpy().flatten()

    def sample_action_deterministic(self, state):
        state = self._state_tensor(state)
        with torch.no_grad():
            z = torch.zeros(state.shape[0], self.action_dim, device=self.device)
            action = self.one_step_policy(state, z)
            action = action.clamp(-self.max_action, self.max_action)
        return action[0].cpu().data.numpy().flatten()

    def save_model(self, dir, id=None):
        if id is not None:
            torch.save(self.flow_policy.state_dict(), f'{dir}/flow_{id}.pth')
            torch.save(self.one_step_policy.state_dict(), f'{dir}/one_step_{id}.pth')
            torch.save(self.critic.state_dict(), f'{dir}/critic_{id}.pth')
        else:
            torch.save(self.flow_policy.state_dict(), f'{dir}/flow.pth')
            torch.save(self.one_step_policy.state_dict(), f'{dir}/one_step.pth')
            torch.save(self.critic.state_dict(), f'{dir}/critic.pth')

    def load_model(self, dir, id=None, map_location=None):
        if id is not None:
            self.flow_policy.load_state_dict(torch.load(f'{dir}/flow_{id}.pth', map_location=map_location))
            self.one_step_policy.load_state_dict(torch.load(f'{dir}/one_step_{id}.pth', map_location=map_location))
            self.critic.load_state_dict(torch.load(f'{dir}/critic_{id}.pth', map_location=map_location))
        else:
            self.flow_policy.load_state_dict(torch.load(f'{dir}/flow.pth', map_location=map_location))
            self.one_step_policy.load_state_dict(torch.load(f'{dir}/one_step.pth', map_location=map_location))
            self.critic.load_state_dict(torch.load(f'{dir}/critic.pth', map_location=map_location))
