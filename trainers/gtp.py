import argparse
import collections
import json
import os
import pickle
import time

import numpy as np
import torch
from gymnasium.spaces import Box

torch.set_float32_matmul_precision('high')

from utils import utils
from utils.data_sampler import Data_Sampler
from utils.visual_data_sampler import VisualDataSampler
from utils.logger import logger, setup_logger
from utils.wandb_logger import create_wandb_logger

gtp_hyperparameters = {
    'halfcheetah-medium-v2':         {'lr': 3e-4, 'eta': 5.0,   'T': 5,   'q_norm': False,   'max_q_backup': False,  'reward_tune': 'no',          'eval_freq': 50, 'num_epochs': 2000, 'gn': 9.0,  'top_k': 1},
    'hopper-medium-v2':              {'lr': 3e-4, 'eta': 1.0,   'T': 5,   'q_norm': False,   'max_q_backup': False,  'reward_tune': 'no',          'eval_freq': 50, 'num_epochs': 2000, 'gn': 9.0,  'top_k': 2},
    'walker2d-medium-v2':            {'lr': 3e-4, 'eta': 5.0,   'T': 5,   'q_norm': False,   'max_q_backup': False,  'reward_tune': 'no',          'eval_freq': 50, 'num_epochs': 2000, 'gn': 1.0,  'top_k': 1},
    'halfcheetah-medium-replay-v2':  {'lr': 3e-4, 'eta': 5.0,   'T': 5,   'q_norm': False,   'max_q_backup': False,  'reward_tune': 'no',          'eval_freq': 50, 'num_epochs': 2000, 'gn': 2.0,  'top_k': 0},
    'hopper-medium-replay-v2':       {'lr': 3e-4, 'eta': 5.0,   'T': 5,   'q_norm': False,   'max_q_backup': False,  'reward_tune': 'no',          'eval_freq': 50, 'num_epochs': 2000, 'gn': 4.0,  'top_k': 2},
    'walker2d-medium-replay-v2':     {'lr': 3e-4, 'eta': 5.0,   'T': 5,   'q_norm': False,   'max_q_backup': False,  'reward_tune': 'no',          'eval_freq': 50, 'num_epochs': 2000, 'gn': 4.0,  'top_k': 1},
    'halfcheetah-medium-expert-v2':  {'lr': 3e-4, 'eta': 5.0,   'T': 5,   'q_norm': False,   'max_q_backup': False,  'reward_tune': 'no',          'eval_freq': 50, 'num_epochs': 2000, 'gn': 7.0,  'top_k': 0},
    'hopper-medium-expert-v2':       {'lr': 3e-4, 'eta': 5.0,   'T': 5,   'q_norm': False,   'max_q_backup': False,  'reward_tune': 'no',          'eval_freq': 50, 'num_epochs': 2000, 'gn': 5.0,  'top_k': 2},
    'walker2d-medium-expert-v2':     {'lr': 3e-4, 'eta': 5.0,   'T': 5,   'q_norm': False,   'max_q_backup': False,  'reward_tune': 'no',          'eval_freq': 50, 'num_epochs': 2000, 'gn': 5.0,  'top_k': 1},
    'antmaze-umaze-v0':              {'lr': 3e-4, 'eta': 5.0,   'T': 5,   'q_norm': False,   'max_q_backup': False,  'reward_tune': 'cql_antmaze', 'eval_freq': 50, 'num_epochs': 1000, 'gn': 2.0,  'top_k': 2},
    'antmaze-umaze-diverse-v0':      {'lr': 3e-4, 'eta': 5.0,   'T': 5,   'q_norm': False,   'max_q_backup': True,   'reward_tune': 'cql_antmaze', 'eval_freq': 50, 'num_epochs': 1000, 'gn': 3.0,  'top_k': 2},
    'antmaze-medium-play-v0':        {'lr': 1e-3, 'eta': 5.0,   'T': 5,   'q_norm': False,   'max_q_backup': True,   'reward_tune': 'cql_antmaze', 'eval_freq': 50, 'num_epochs': 1000, 'gn': 2.0,  'top_k': 1},
    'antmaze-medium-diverse-v0':     {'lr': 3e-4, 'eta': 5.0,   'T': 5,   'q_norm': False,   'max_q_backup': True,   'reward_tune': 'cql_antmaze', 'eval_freq': 50, 'num_epochs': 1000, 'gn': 1.0,  'top_k': 1},
    'antmaze-large-play-v0':         {'lr': 3e-4, 'eta': 5.0,   'T': 5,   'q_norm': False,   'max_q_backup': True,   'reward_tune': 'cql_antmaze', 'eval_freq': 50, 'num_epochs': 1000, 'gn': 10.0, 'top_k': 2},
    'antmaze-large-diverse-v0':      {'lr': 3e-4, 'eta': 5.0,   'T': 5,   'q_norm': False,   'max_q_backup': True,   'reward_tune': 'cql_antmaze', 'eval_freq': 50, 'num_epochs': 1000, 'gn': 7.0,  'top_k': 1},
    'pen-human-v1':                  {'lr': 3e-5, 'eta': 2.0,  'T': 5,   'q_norm': False,   'max_q_backup': False,  'reward_tune': 'normalize',   'eval_freq': 50, 'num_epochs': 1000, 'gn': 7.0,  'top_k': 2},
    'pen-cloned-v1':                 {'lr': 3e-5, 'eta': 2.0,   'T': 5,   'q_norm': False,   'max_q_backup': False,  'reward_tune': 'normalize',   'eval_freq': 50, 'num_epochs': 1000, 'gn': 8.0,  'top_k': 2},
    'kitchen-complete-v0':           {'lr': 3e-4, 'eta': 2.0, 'T': 5,   'q_norm': False,   'max_q_backup': False,  'reward_tune': 'no', 'eval_freq': 50, 'num_epochs': 1500 , 'gn': 9.0,  'top_k': 2},
    'kitchen-partial-v0':            {'lr': 3e-4, 'eta': 1.0, 'T': 5,   'q_norm': False,   'max_q_backup': False,  'reward_tune': 'no', 'eval_freq': 50, 'num_epochs': 1500, 'gn': 10.0, 'top_k': 2},
    'kitchen-mixed-v0':              {'lr': 3e-4, 'eta': 1.0, 'T': 5,   'q_norm': False,   'max_q_backup': False,  'reward_tune': 'no', 'eval_freq': 50,'num_epochs': 1500, 'gn': 10.0, 'top_k': 0},
    'cube-single-play-singletask-v0': {'lr': 3e-4, 'eta': 1.0, 'T': 5, 'q_norm': False, 'max_q_backup': False, 'reward_tune': 'no', 'eval_freq': 50, 'num_epochs': 1000, 'gn': 2.0, 'top_k': 0},
    'cube-single-play-singletask-task1-v0': {'lr': 3e-4, 'eta': 1.0, 'T': 5, 'q_norm': False, 'max_q_backup': False, 'reward_tune': 'no', 'eval_freq': 50, 'num_epochs': 1000, 'gn': 2.0, 'top_k': 0},
    'cube-single-play-singletask-task2-v0': {'lr': 3e-4, 'eta': 1.0, 'T': 5, 'q_norm': False, 'max_q_backup': False, 'reward_tune': 'no', 'eval_freq': 50, 'num_epochs': 1000, 'gn': 2.0, 'top_k': 0},
    'cube-single-play-singletask-task3-v0': {'lr': 3e-4, 'eta': 1.0, 'T': 5, 'q_norm': False, 'max_q_backup': False, 'reward_tune': 'no', 'eval_freq': 50, 'num_epochs': 1000, 'gn': 2.0, 'top_k': 0},
    'cube-single-play-singletask-task4-v0': {'lr': 3e-4, 'eta': 1.0, 'T': 5, 'q_norm': False, 'max_q_backup': False, 'reward_tune': 'no', 'eval_freq': 50, 'num_epochs': 1000, 'gn': 2.0, 'top_k': 0},
    'cube-single-play-singletask-task5-v0': {'lr': 3e-4, 'eta': 1.0, 'T': 5, 'q_norm': False, 'max_q_backup': False, 'reward_tune': 'no', 'eval_freq': 50, 'num_epochs': 1000, 'gn': 2.0, 'top_k': 0},
    'cube-double-play-singletask-v0': {'lr': 3e-4, 'eta': 1.0, 'T': 5, 'q_norm': False, 'max_q_backup': False, 'reward_tune': 'no', 'eval_freq': 50, 'num_epochs': 1000, 'gn': 2.0, 'top_k': 0},
    'cube-double-play-singletask-task1-v0': {'lr': 3e-4, 'eta': 1.0, 'T': 5, 'q_norm': False, 'max_q_backup': False, 'reward_tune': 'no', 'eval_freq': 50, 'num_epochs': 1000, 'gn': 2.0, 'top_k': 0},
    'cube-double-play-singletask-task2-v0': {'lr': 3e-4, 'eta': 1.0, 'T': 5, 'q_norm': False, 'max_q_backup': False, 'reward_tune': 'no', 'eval_freq': 50, 'num_epochs': 1000, 'gn': 2.0, 'top_k': 0},
    'cube-double-play-singletask-task3-v0': {'lr': 3e-4, 'eta': 1.0, 'T': 5, 'q_norm': False, 'max_q_backup': False, 'reward_tune': 'no', 'eval_freq': 50, 'num_epochs': 1000, 'gn': 2.0, 'top_k': 0},
    'cube-double-play-singletask-task4-v0': {'lr': 3e-4, 'eta': 1.0, 'T': 5, 'q_norm': False, 'max_q_backup': False, 'reward_tune': 'no', 'eval_freq': 50, 'num_epochs': 1000, 'gn': 2.0, 'top_k': 0},
    'cube-double-play-singletask-task5-v0': {'lr': 3e-4, 'eta': 1.0, 'T': 5, 'q_norm': False, 'max_q_backup': False, 'reward_tune': 'no', 'eval_freq': 50, 'num_epochs': 1000, 'gn': 2.0, 'top_k': 0},
}

# OGBench locomaze single-task datasets use the dataset token (e.g. `navigate`) in the CLI name.
for task_suffix in ('', '-task1', '-task2', '-task3', '-task4', '-task5'):
    gtp_hyperparameters[f'antmaze-large-navigate-singletask{task_suffix}-v0'] = dict(
        gtp_hyperparameters['antmaze-large-play-v0']
    )

# Pixel-based cube runs reuse the corresponding state-based cube hyperparameters,
# but switch to the official FQL-style visual pipeline.
for variant in ('single', 'double'):
    reference_env_name = f'cube-{variant}-play-singletask-v0'
    for task_suffix in ('-task1', '-task2', '-task3', '-task4', '-task5'):
        visual_defaults = dict(gtp_hyperparameters[reference_env_name])
        visual_defaults.update(
            encoder='impala_small',
            frame_stack=3,
            p_aug=0.5,
        )
        gtp_hyperparameters[f'visual-cube-{variant}-play-singletask{task_suffix}-v0'] = visual_defaults


OGBENCH_PREFIXES = (
    'pointmaze-',
    'humanoidmaze-',
    'antsoccer-',
    'cube-',
    'scene-',
    'puzzle-',
    'powderworld-',
    'visual-',
)


class FrameStackWrapper(object):
    def __init__(self, env, num_stack):
        self.env = env
        self.num_stack = num_stack
        self.frames = collections.deque(maxlen=num_stack)

        low = np.concatenate([self.env.observation_space.low] * num_stack, axis=-1)
        high = np.concatenate([self.env.observation_space.high] * num_stack, axis=-1)
        self.observation_space = Box(low=low, high=high, dtype=self.env.observation_space.dtype)
        self.action_space = self.env.action_space

    def __getattr__(self, name):
        return getattr(self.env, name)

    def get_observation(self):
        assert len(self.frames) == self.num_stack
        return np.concatenate(list(self.frames), axis=-1)

    def reset(self, **kwargs):
        out = self.env.reset(**kwargs)
        if isinstance(out, tuple):
            ob, info = out
        else:
            ob, info = out, {}
        for _ in range(self.num_stack):
            self.frames.append(ob)
        if isinstance(info, dict) and 'goal' in info:
            info = dict(info)
            info['goal'] = np.concatenate([info['goal']] * self.num_stack, axis=-1)
        return self.get_observation(), info

    def step(self, action):
        ob, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(ob)
        return self.get_observation(), reward, terminated, truncated, info


def is_ogbench_env(env_name):
    return env_name.startswith(OGBENCH_PREFIXES) or (
        env_name.startswith('antmaze-') and ('navigate' in env_name or 'singletask' in env_name)
    )


def prepare_observation(observation, flatten=True):
    if flatten:
        return utils.preprocess_observation(observation)
    observation = np.asarray(observation)
    if observation.dtype.kind in 'iu':
        return observation
    return observation.astype(np.float32, copy=False)


def load_dataset(env_name, args):
    if args.dataset_backend == 'ogbench' or (args.dataset_backend == 'auto' and is_ogbench_env(env_name)):
        try:
            import ogbench
        except ImportError as exc:
            raise ImportError(
                "OGBench backend requested, but `ogbench` is not installed in the current Python environment."
            ) from exc

        env, train_dataset, _ = ogbench.make_env_and_datasets(
            env_name,
            dataset_dir=args.dataset_dir,
            compact_dataset=False,
        )
        if args.frame_stack is not None:
            env = FrameStackWrapper(env, args.frame_stack)
            env.reset()
        return env, train_dataset, 'ogbench'

    try:
        import gym
    except ImportError as exc:
        raise ImportError("D4RL backend requested, but `gym` is not installed in the current Python environment.") from exc

    try:
        import d4rl  # noqa: F401
    except ImportError as exc:
        raise ImportError("D4RL backend requested, but `d4rl` is not installed in the current Python environment.")
    

    env = gym.make(env_name)
    with open(f'dataset/{env_name}.pkl', 'rb') as f:
        dataset = pickle.load(f)
    return env, dataset, 'd4rl'


def seed_env(env, seed):
    try:
        env.reset(seed=seed)
    except TypeError:
        if hasattr(env, 'seed'):
            env.seed(seed)


def reset_env(env, seed=None, flatten=True):
    if seed is not None:
        try:
            out = env.reset(seed=seed)
        except TypeError:
            if hasattr(env, 'seed'):
                env.seed(seed)
            out = env.reset()
    else:
        out = env.reset()

    if isinstance(out, tuple):
        return prepare_observation(out[0], flatten=flatten), out[1]
    return prepare_observation(out, flatten=flatten), {}


def step_env(env, action, flatten=True):
    out = env.step(action)
    if len(out) == 5:
        next_state, reward, terminated, truncated, info = out
        done = terminated or truncated
    else:
        next_state, reward, done, info = out
    return prepare_observation(next_state, flatten=flatten), reward, done, info


def close_env(env):
    owners = []
    for candidate in (env, getattr(env, 'unwrapped', None)):
        if candidate is not None and candidate not in owners:
            owners.append(candidate)

    for owner in owners:
        close_passive_viewer = getattr(owner, 'close_passive_viewer', None)
        if callable(close_passive_viewer):
            try:
                close_passive_viewer()
            except Exception:
                pass

        renderer = getattr(owner, '_renderer', None)
        if renderer is not None:
            close_renderer = getattr(renderer, 'close', None)
            if callable(close_renderer):
                try:
                    close_renderer()
                except Exception:
                    pass
            try:
                owner._renderer = None
            except Exception:
                pass

    close = getattr(env, 'close', None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


def get_normalized_score(env, avg_reward, scores, successes=None):
    if hasattr(env, 'get_normalized_score'):
        normalized_scores = [env.get_normalized_score(s) for s in scores]
        return env.get_normalized_score(avg_reward), np.std(normalized_scores)

    if successes is not None and len(successes) > 0:
        return np.mean(successes), np.std(successes)

    return avg_reward, np.std(scores)


def train_agent(env, env_name, dataset, state_dim, observation_shape, action_dim, max_action, device, output_dir, writer, args):
    if args.encoder is not None:
        data_sampler = VisualDataSampler(
            dataset,
            device,
            args.reward_tune,
            frame_stack=args.frame_stack,
            p_aug=args.p_aug,
        )
    else:
        data_sampler = Data_Sampler(dataset, device, args.reward_tune)
    utils.print_banner('Loaded buffer')

    from agents.agent import Agent
    agent = Agent(
        state_dim=state_dim,
        observation_shape=observation_shape,
        action_dim=action_dim,
        max_action=max_action,
        device=device,
        discount=args.discount,
        tau=args.tau,
        max_q_backup=args.max_q_backup,
        eta=args.eta,
        n_time_steps=args.T,
        ema_decay=args.ema_decay,
        lr=args.lr,
        lr_decay=args.lr_decay,
        lr_maxt=1000,
        grad_norm=args.gn,
        q_norm=args.q_norm,
        step_start_ema=args.num_steps_per_epoch,
        improved=True,
        use_compile=args.use_compile,
        encoder=args.encoder,
    )

    if args.resume:
        checkpoint_files = [f for f in os.listdir(output_dir) if f.startswith('actor_') and f.endswith('.pth')]
        if checkpoint_files:
            latest_id = max(int(f.replace('actor_', '').replace('.pth', '')) for f in checkpoint_files)
            print(f"Loading model from checkpoint: epoch {latest_id}")
            agent.load_model(output_dir, id=latest_id, map_location=device)
        else:
            latest_id = 0
            print("No saved checkpoints found. Starting from scratch.")

    early_stop = False
    stop_check = utils.EarlyStopping(tolerance=1, min_delta=0.)

    evaluations = []
    training_iters = latest_id * args.num_steps_per_epoch if args.resume else 0
    max_timesteps = args.num_epochs * args.num_steps_per_epoch
    metric = 100.
    utils.print_banner(f"Training Start", separator="*", num_star=90)
    start_time = time.time()
    if args.save_best_model:
        agent.save_model(output_dir, '0')
    while (training_iters < max_timesteps) and (not early_stop):
        iterations = int(args.eval_freq * args.num_steps_per_epoch)
        loss_metric = agent.train(
            data_sampler,
            iterations=iterations,
            batch_size=args.batch_size,
            log_writer=writer,
        )
        training_iters += iterations
        curr_epoch = int(training_iters // int(args.num_steps_per_epoch))
        curr_time = time.time()

        gtp_loss = np.mean(loss_metric['gtp_loss'])
        dsm_loss = np.mean(loss_metric['dsm_loss'])
        mean_q_weights = np.mean(loss_metric['mean_q_weights'])
        actor_loss = np.mean(loss_metric['actor_loss'])
        critic_loss = np.mean(loss_metric['critic_loss'])
        used_time = curr_time - start_time

        # Logging
        utils.print_banner(f"Train step: {training_iters}", separator="*", num_star=90)
        logger.record_tabular('Trained Epochs', curr_epoch)
        logger.record_tabular('GTP Loss', gtp_loss)
        logger.record_tabular('DSM Loss', dsm_loss)
        logger.record_tabular('Mean Q Weights', mean_q_weights)
        logger.record_tabular('Actor Loss', actor_loss)
        logger.record_tabular('Critic Loss', critic_loss)
        logger.record_tabular('Time', used_time)

        writer.add_scalar(f"charts/time", used_time, training_iters)


         # Evaluation
        eval_res, eval_res_std, eval_norm_res, eval_norm_res_std = eval_policy(
            agent,
            args.env_name,
            args.seed,
            eval_episodes=args.eval_episodes,
            frame_stack=args.frame_stack,
        )
        evaluations.append([eval_res, eval_res_std, eval_norm_res, eval_norm_res_std,
                            gtp_loss, dsm_loss, mean_q_weights, actor_loss, critic_loss, curr_epoch])
        np.save(os.path.join(output_dir, "eval"), evaluations)
        logger.record_tabular('Average Episodic Reward', eval_res)
        logger.record_tabular('Average Episodic Reward Std', eval_res_std)
        logger.record_tabular('Average Episodic N-Reward', eval_norm_res)
        logger.record_tabular('Average Episodic N-Reward Std', eval_norm_res_std)
        logger.dump_tabular()

        writer.add_scalar(f"eval_charts/gtp_loss", gtp_loss, training_iters)
        writer.add_scalar(f"eval_charts/dsm_loss", dsm_loss, training_iters)
        writer.add_scalar(f"eval_charts/mean_q_weights", mean_q_weights, training_iters)
        writer.add_scalar(f"eval_charts/actor_loss", actor_loss, training_iters)
        writer.add_scalar(f"eval_charts/critic_loss", critic_loss, training_iters)
        writer.add_scalar(f"eval_charts/eval_reward", eval_res, training_iters)
        writer.add_scalar(f"eval_charts/eval_reward_std", eval_res_std, training_iters)
        writer.add_scalar(f"eval_charts/eval_norm_reward", eval_norm_res, training_iters)
        writer.add_scalar(f"eval_charts/eval_norm_reward_std", eval_norm_res_std, training_iters)

        if args.early_stop:
            early_stop = stop_check(metric, gtp_loss)
        
        metric = gtp_loss

        if args.save_best_model:
            agent.save_model(output_dir, curr_epoch)
    
    # Save the best score
    scores = np.array(evaluations)
    raw_rewards = scores[:, 0]
    best_raw_id = np.argmax(raw_rewards)


    best_res = {'epoch': scores[best_raw_id][-1],
                'best normalized score avg': scores[best_raw_id][2],
                    'best normalized score std': scores[best_raw_id][3],
                    'best raw score avg': scores[best_raw_id][0],
                    'best raw score std': scores[best_raw_id][1]}

    with open(os.path.join(output_dir, f"best_score.txt"), 'w') as f:
            f.write(json.dumps(best_res))

    writer.close()

    if args.save_best_model:
        # Clean up other pth files except for the selected ones
        # Create a dictionary of old and new filenames
        mapping = {
            f"actor_{int(scores[best_raw_id, -1])}.pth": f"actor_offline.pth",
            f"critic_{int(scores[best_raw_id, -1])}.pth": f"critic_offline.pth",
        }

        for file_name in os.listdir(output_dir):
            # Check if the file is in the mapping dictionary
            # only for file end with .pth
            if file_name.endswith(".pth"):
                if file_name in mapping.keys():
                        # Rename the old file name to the new file name
                    os.rename(os.path.join(output_dir, file_name), os.path.join(output_dir, mapping[file_name]))
                else:
                    if file_name not in mapping.values():
                        # Delete any files not in the mapping dictionary
                        os.remove(os.path.join(output_dir, file_name))
    
    writer.close()


# Runs policy for X episodes and returns average reward
# A fixed seed is used for the eval environment
def eval_policy(policy, env_name, seed, eval_episodes=10, frame_stack=None):
    if is_ogbench_env(env_name):
        try:
            import ogbench

            eval_env = ogbench.make_env_and_datasets(env_name, env_only=True)
            if isinstance(eval_env, tuple):
                eval_env = eval_env[0]
            if frame_stack is not None:
                eval_env = FrameStackWrapper(eval_env, frame_stack)
                eval_env.reset()
        except ImportError as exc:
            raise ImportError(
                "Evaluation requested for an OGBench environment, but its dependencies are not installed."
            ) from exc
    else:
        try:
            import gym
        except ImportError as exc:
            raise ImportError("Evaluation requested for a D4RL environment, but `gym` is not installed.") from exc
        eval_env = gym.make(env_name)

    seed_env(eval_env, seed + 100)
    flatten_observation = not getattr(policy, 'is_visual', False)

    policy.model.eval()
    policy.actor.eval()

    try:
        scores = []
        successes = []
        for _ in range(eval_episodes):
            traj_return = 0.
            state, info = reset_env(eval_env, flatten=flatten_observation)
            done = False
            while not done:
                action = policy.sample_action(np.array(state))
                state, reward, done, info = step_env(eval_env, action, flatten=flatten_observation)
                traj_return += reward
            scores.append(traj_return)
            if isinstance(info, dict) and 'success' in info:
                successes.append(float(info['success']))

        avg_reward = np.mean(scores)
        std_reward = np.std(scores)
        avg_norm_score, std_norm_score = get_normalized_score(eval_env, avg_reward, scores, successes)
    finally:
        close_env(eval_env)
        policy.model.train()
        policy.actor.train()

    utils.print_banner(f"Evaluation over {eval_episodes} episodes: {avg_reward:.2f} {avg_norm_score:.2f}")
    return avg_reward, std_reward, avg_norm_score, std_norm_score


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    ### Experiment Setups ###
    parser.add_argument("--exp", default='exp_1', type=str)                    # Experiment ID
    parser.add_argument('--device', default=0, type=int)                       # device, {"cpu", "cuda", "cuda:0", "cuda:1"}, etc
    parser.add_argument("--env_name", default="walker2d-medium-expert-v2", type=str)  # OpenAI gym environment name
    parser.add_argument("--dir", default="results", type=str)                    # Logging directory
    parser.add_argument("--seed", default=0, type=int)                         # Sets Gym, PyTorch and Numpy seeds
    parser.add_argument("--num_steps_per_epoch", default=1000, type=int)
    parser.add_argument("--resume", action='store_true', help="Resume training from a checkpoint")
    parser.add_argument("--dataset_backend", default="auto", choices=["auto", "d4rl", "ogbench"], type=str)
    parser.add_argument("--dataset_dir", default=os.path.expanduser("~/.ogbench/data"), type=str)

    ### Optimization Setups ###
    parser.add_argument("--batch_size", default=256, type=int)
    parser.add_argument("--lr_decay", action='store_true')
    parser.add_argument('--early_stop', action='store_true')
    parser.add_argument('--save_best_model', action='store_true')
    parser.add_argument('--use_compile', action='store_true')

    ### RL Parameters ###
    parser.add_argument("--discount", default=0.99, type=float)
    parser.add_argument("--tau", default=0.005, type=float)

    ### Diffusion Setting ###
    parser.add_argument("--T", default=-1, type=int)
    parser.add_argument("--schedule", default='cosine', type=str)
    ### Algo Choice ###
    # parser.add_argument("--algo", default="ql", type=str)  # ['bc', 'ql']
    # parser.add_argument("--model", default="diffusion", type=str)  # ['diffusion', 'consistency']
    # parser.add_argument("--ms", default='offline', type=str, help="['online', 'offline']")

    parser.add_argument("--lr", default=-1.0, type=float)
    parser.add_argument("--eta", default=-1.0, type=float)
    parser.add_argument("--num_epochs", default=-1, type=int)
    parser.add_argument("--eval_freq", default=-1, type=int)
    parser.add_argument("--eval_episodes", default=-1, type=int)

    parser.add_argument("--gn", default=-1.0, type=float)
    parser.add_argument("--ema_decay", default=0.999, type=float)
    parser.add_argument("--encoder", default=None, type=str)
    parser.add_argument("--frame_stack", default=0, type=int)
    parser.add_argument("--p_aug", default=-1.0, type=float)

    args = parser.parse_args()
    args.device = f"cuda:{args.device}" if torch.cuda.is_available() else "cpu"
    args.output_dir = f'{args.dir}'
    hyperparameters = gtp_hyperparameters[args.env_name]

    if args.num_epochs == -1:
        args.num_epochs = hyperparameters['num_epochs']
    if args.eval_freq == -1:
        args.eval_freq = hyperparameters['eval_freq']
    if args.eval_episodes == -1:
        args.eval_episodes = 10 if 'v2' in args.env_name else 100
    if args.T == -1:
        args.T = hyperparameters['T']

    if args.lr == -1.:
        args.lr = hyperparameters['lr']
    if args.eta == -1.:
        args.eta = hyperparameters['eta']
    args.max_q_backup = hyperparameters['max_q_backup']
    args.q_norm = hyperparameters['q_norm']
    args.reward_tune = hyperparameters['reward_tune']
    if args.gn == -1.:
        args.gn = hyperparameters['gn']
    args.top_k = hyperparameters['top_k']
    if args.encoder is None:
        args.encoder = hyperparameters.get('encoder')
    if args.frame_stack <= 0:
        args.frame_stack = hyperparameters.get('frame_stack')
    if args.frame_stack is not None and args.frame_stack <= 1:
        args.frame_stack = None
    if args.p_aug < 0:
        args.p_aug = hyperparameters.get('p_aug')
    
    # Setup Logging
    file_name = f"{args.env_name}|{args.exp}|T-{args.T}"
    if args.lr_decay:
        file_name += "|lr_decay"
    
    results_dir = os.path.join(args.output_dir, file_name)
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
    utils.print_banner(f"Saving location: {results_dir}")
    if os.path.exists(os.path.join(results_dir, 'variant.json')):
        if not args.resume:
            raise AssertionError("Experiment under this setting has been done!")
        else:
            print("Resuming the experiment...")
    writer = create_wandb_logger(
        args,
        default_project="gtp",
        run_name=f"{args.env_name}_{args.exp}",
        output_dir=results_dir,
    )
    writer.add_text(
        "gtp_hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )
    variant = vars(args)

    env, train_dataset, resolved_backend = load_dataset(args.env_name, args)
    args.dataset_backend = resolved_backend

    seed_env(env, args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    observation_shape = tuple(env.observation_space.shape)
    state_dim = int(np.prod(observation_shape))
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])

    variant.update(observation_shape=observation_shape)
    variant.update(state_dim=state_dim)
    variant.update(action_dim=action_dim)
    variant.update(max_action=max_action)
    setup_logger(os.path.basename(results_dir), variant=variant, log_dir=results_dir)
    if args.encoder is not None:
        utils.print_banner(f"Env: {args.env_name}, observation_shape: {observation_shape}, action_dim: {action_dim}")
    else:
        utils.print_banner(f"Env: {args.env_name}, state_dim: {state_dim}, action_dim: {action_dim}")

    os.environ["TORCH_COMPILE_DEBUG"] = "0"

    try:
        train_agent(
            env,
            args.env_name, 
            train_dataset,
            state_dim, 
            observation_shape,
            action_dim, 
            max_action,
            args.device,
            results_dir,
            writer, 
            args
            )
    finally:
        close_env(env)
