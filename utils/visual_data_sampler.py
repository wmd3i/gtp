import numpy as np
import torch
import torch.nn.functional as F

from utils.data_sampler import build_not_done, tune_reward


class VisualDataSampler(object):
    def __init__(self, data, device, reward_tune='no', frame_stack=None, p_aug=None):
        self.frame_stack = frame_stack if frame_stack and frame_stack > 1 else None
        self.p_aug = p_aug if p_aug and p_aug > 0 else None

        self.state = self._prepare_images(data['observations'])
        self.action = torch.from_numpy(np.asarray(data['actions'], dtype=np.float32))
        self.next_state = self._prepare_images(data['next_observations'])
        self.not_done = build_not_done(data)
        reward = torch.from_numpy(np.asarray(data['rewards'], dtype=np.float32)).view(-1, 1)

        terminals = np.asarray(data['terminals']).reshape(-1)
        self.size = self.state.shape[0]
        self.observation_shape = tuple(self.state.shape[1:])
        self.state_dim = int(np.prod(self.observation_shape))
        self.action_dim = self.action.shape[1]
        self.device = device
        self.reward = tune_reward(reward, reward_tune, self.not_done)

        self.terminal_locs = np.nonzero(terminals > 0)[0]
        if len(self.terminal_locs) > 0:
            self.initial_locs = np.concatenate([[0], self.terminal_locs[:-1] + 1])
        else:
            self.initial_locs = np.array([0])

    def _prepare_images(self, observations):
        observations = np.asarray(observations)
        if observations.dtype.kind in 'iu':
            return torch.from_numpy(observations.copy())
        return torch.from_numpy(observations.astype(np.float32, copy=False)).float()

    def _stack_frames(self, idxs):
        initial_state_idxs = self.initial_locs[np.searchsorted(self.initial_locs, idxs, side='right') - 1]
        obs = []
        next_obs = []
        for i in reversed(range(self.frame_stack)):
            cur_idxs = np.maximum(idxs - i, initial_state_idxs)
            obs.append(self.state[cur_idxs])
            if i != self.frame_stack - 1:
                next_obs.append(self.state[cur_idxs])
        next_obs.append(self.next_state[idxs])
        return torch.cat(obs, dim=-1), torch.cat(next_obs, dim=-1)

    def _random_crop(self, images, padding=3):
        batch_size, height, width, _ = images.shape
        images = images.permute(0, 3, 1, 2).float()
        images = F.pad(images, (padding, padding, padding, padding), mode='replicate')
        crop_from = torch.randint(0, 2 * padding + 1, (batch_size, 2))
        cropped = [
            images[i, :, y:y + height, x:x + width]
            for i, (y, x) in enumerate(crop_from.tolist())
        ]
        return torch.stack(cropped, dim=0).permute(0, 2, 3, 1).contiguous()

    def sample(self, batch_size):
        idxs = np.random.randint(self.size, size=batch_size)

        if self.frame_stack is not None:
            state, next_state = self._stack_frames(idxs)
        else:
            state = self.state[idxs]
            next_state = self.next_state[idxs]

        if self.p_aug is not None and np.random.rand() < self.p_aug:
            state = self._random_crop(state)
            next_state = self._random_crop(next_state)

        return (
            state.to(self.device),
            self.action[idxs].to(self.device),
            next_state.to(self.device),
            self.reward[idxs].to(self.device),
            self.not_done[idxs].to(self.device),
        )
