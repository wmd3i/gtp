import numpy as np
import torch

from utils.utils import preprocess_observation_batch


def build_not_done(data):
    if 'masks' in data:
        # OGBench standard offline RL datasets use `masks` for Bellman backups.
        return torch.from_numpy(np.asarray(data['masks'], dtype=np.float32)).view(-1, 1)
    return 1.0 - torch.from_numpy(np.asarray(data['terminals'], dtype=np.float32)).view(-1, 1)


def tune_reward(reward, reward_tune, not_done):
    if reward_tune == 'normalize':
        reward = (reward - reward.mean()) / reward.std()
    elif reward_tune == 'iql_antmaze':
        reward = reward - 1.0
    elif reward_tune == 'iql_locomotion':
        reward = iql_normalize(reward, not_done)
    elif reward_tune == 'cql_antmaze':
        reward = (reward - 0.5) * 4.0
    elif reward_tune == 'antmaze':
        reward = (reward - 0.25) * 2.0
    return reward


class Data_Sampler(object):
    def __init__(self, data, device, reward_tune='no'):
        observations = np.asarray(data['observations'])
        next_observations = np.asarray(data['next_observations'])
        self.is_visual = observations.ndim > 2

        if self.is_visual:
            self.state = self._prepare_visual_observations(observations)
            self.next_state = self._prepare_visual_observations(next_observations)
            self.state_dim = int(np.prod(self.state.shape[1:]))
        else:
            self.state = torch.from_numpy(preprocess_observation_batch(observations)).float()
            self.next_state = torch.from_numpy(preprocess_observation_batch(next_observations)).float()
            self.state_dim = self.state.shape[1]

        self.action = torch.from_numpy(np.asarray(data['actions'], dtype=np.float32))
        self.not_done = build_not_done(data)
        reward = torch.from_numpy(np.asarray(data['rewards'], dtype=np.float32)).view(-1, 1)

        self.size = self.state.shape[0]
        self.action_dim = self.action.shape[1]
        self.device = device
        self.reward = tune_reward(reward, reward_tune, self.not_done)

    def _prepare_visual_observations(self, observations):
        observations = np.asarray(observations)
        if observations.dtype.kind in 'iu':
            return torch.from_numpy(observations)
        return torch.from_numpy(observations.astype(np.float32, copy=False)).float()

    def _sample_visual_batch(self, observations, idxs):
        batch = observations[idxs]
        if not batch.dtype.is_floating_point:
            batch = batch.float().div_(255.0)
        else:
            batch = batch.float()
        return batch.reshape(batch.shape[0], -1)

    def sample(self, batch_size):
        idxs = torch.randint(0, self.size, size=(batch_size,))
        if self.is_visual:
            state = self._sample_visual_batch(self.state, idxs)
            next_state = self._sample_visual_batch(self.next_state, idxs)
        else:
            state = self.state[idxs]
            next_state = self.next_state[idxs]
        return (
            state.to(self.device),
            self.action[idxs].to(self.device),
            next_state.to(self.device),
            self.reward[idxs].to(self.device),
            self.not_done[idxs].to(self.device),
        )


def iql_normalize(reward, not_done):
    trajs_rt = []
    episode_return = 0.0
    for i in range(len(reward)):
        episode_return += reward[i]
        if not not_done[i]:
            trajs_rt.append(episode_return)
            episode_return = 0.0
    rt_max, rt_min = torch.max(torch.tensor(trajs_rt)), torch.min(torch.tensor(trajs_rt))
    reward /= (rt_max - rt_min)
    reward *= 1000.0
    return reward
