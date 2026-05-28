import argparse
import collections
import json
import os
import pickle
import time

import numpy as np
import torch

torch.set_float32_matmul_precision('high')

from gymnasium.spaces import Box

from utils import utils
from utils.data_sampler import Data_Sampler
from utils.visual_data_sampler import VisualDataSampler
from utils.logger import logger, setup_logger
from utils.wandb_logger import create_wandb_logger


fql_hyperparameters = {
    'halfcheetah-medium-v2':         {'lr': 3e-4, 'eta': 1.0, 'alpha': 10.0, 'T': 10, 'max_q_backup': False, 'reward_tune': 'no', 'eval_freq': 50, 'num_epochs': 2000, 'gn': 9.0},
    'hopper-medium-v2':              {'lr': 3e-4, 'eta': 1.0, 'alpha': 10.0, 'T': 10, 'max_q_backup': False, 'reward_tune': 'no', 'eval_freq': 50, 'num_epochs': 2000, 'gn': 9.0},
    'walker2d-medium-v2':            {'lr': 3e-4, 'eta': 1.0, 'alpha': 10.0, 'T': 10, 'max_q_backup': False, 'reward_tune': 'no', 'eval_freq': 50, 'num_epochs': 2000, 'gn': 1.0},
    'halfcheetah-medium-replay-v2':  {'lr': 3e-4, 'eta': 1.0, 'alpha': 10.0, 'T': 10, 'max_q_backup': False, 'reward_tune': 'no', 'eval_freq': 50, 'num_epochs': 2000, 'gn': 2.0},
    'hopper-medium-replay-v2':       {'lr': 3e-4, 'eta': 1.0, 'alpha': 10.0, 'T': 10, 'max_q_backup': False, 'reward_tune': 'no', 'eval_freq': 50, 'num_epochs': 2000, 'gn': 4.0},
    'walker2d-medium-replay-v2':     {'lr': 3e-4, 'eta': 1.0, 'alpha': 10.0, 'T': 10, 'max_q_backup': False, 'reward_tune': 'no', 'eval_freq': 50, 'num_epochs': 2000, 'gn': 4.0},
    'halfcheetah-medium-expert-v2':  {'lr': 3e-4, 'eta': 1.0, 'alpha': 10.0, 'T': 10, 'max_q_backup': False, 'reward_tune': 'no', 'eval_freq': 50, 'num_epochs': 2000, 'gn': 7.0},
    'hopper-medium-expert-v2':       {'lr': 3e-4, 'eta': 1.0, 'alpha': 10.0, 'T': 10, 'max_q_backup': False, 'reward_tune': 'no', 'eval_freq': 50, 'num_epochs': 2000, 'gn': 5.0},
    'walker2d-medium-expert-v2':     {'lr': 3e-4, 'eta': 1.0, 'alpha': 10.0, 'T': 10, 'max_q_backup': False, 'reward_tune': 'no', 'eval_freq': 50, 'num_epochs': 2000, 'gn': 5.0},
    'antmaze-umaze-v0':              {'lr': 3e-4, 'eta': 1.0, 'alpha': 10.0, 'T': 10, 'max_q_backup': False, 'reward_tune': 'cql_antmaze', 'eval_freq': 50, 'num_epochs': 1000, 'gn': 2.0},
    'antmaze-umaze-diverse-v0':      {'lr': 3e-4, 'eta': 1.0, 'alpha': 10.0, 'T': 10, 'max_q_backup': True, 'reward_tune': 'cql_antmaze', 'eval_freq': 50, 'num_epochs': 1000, 'gn': 3.0},
    'antmaze-medium-play-v0':        {'lr': 1e-3, 'eta': 1.0, 'alpha': 10.0, 'T': 10, 'max_q_backup': True, 'reward_tune': 'cql_antmaze', 'eval_freq': 50, 'num_epochs': 1000, 'gn': 2.0},
    'antmaze-medium-diverse-v0':     {'lr': 3e-4, 'eta': 1.0, 'alpha': 10.0, 'T': 10, 'max_q_backup': True, 'reward_tune': 'cql_antmaze', 'eval_freq': 50, 'num_epochs': 1000, 'gn': 1.0},
    'antmaze-large-play-v0':         {'lr': 3e-4, 'eta': 1.0, 'alpha': 3.0, 'T': 10, 'max_q_backup': True, 'reward_tune': 'cql_antmaze', 'eval_freq': 50, 'num_epochs': 1000, 'gn': 10.0},
    'antmaze-large-diverse-v0':      {'lr': 3e-4, 'eta': 1.0, 'alpha': 3.0, 'T': 10, 'max_q_backup': True, 'reward_tune': 'cql_antmaze', 'eval_freq': 50, 'num_epochs': 1000, 'gn': 7.0},
    'pen-human-v1':                  {'lr': 3e-5, 'eta': 1.0, 'alpha': 1.0, 'T': 10, 'max_q_backup': False, 'reward_tune': 'normalize', 'eval_freq': 50, 'num_epochs': 1000, 'gn': 7.0},
    'pen-cloned-v1':                 {'lr': 3e-5, 'eta': 1.0, 'alpha': 1.0, 'T': 10, 'max_q_backup': False, 'reward_tune': 'normalize', 'eval_freq': 50, 'num_epochs': 1000, 'gn': 8.0},
    'kitchen-complete-v0':           {'lr': 3e-4, 'eta': 1.0, 'alpha': 1.0, 'T': 10, 'max_q_backup': False, 'reward_tune': 'no', 'eval_freq': 50, 'num_epochs': 1500, 'gn': 9.0},
    'kitchen-partial-v0':            {'lr': 3e-4, 'eta': 1.0, 'alpha': 1.0, 'T': 10, 'max_q_backup': False, 'reward_tune': 'no', 'eval_freq': 50, 'num_epochs': 1500, 'gn': 10.0},
    'kitchen-mixed-v0':              {'lr': 3e-4, 'eta': 1.0, 'alpha': 1.0, 'T': 10, 'max_q_backup': False, 'reward_tune': 'no', 'eval_freq': 50, 'num_epochs': 1500, 'gn': 10.0},
}

# OGBench locomaze single-task datasets use the dataset token (e.g. `navigate`) in the CLI name.
for task_suffix in ('', '-task1', '-task2', '-task3', '-task4', '-task5'):
    fql_hyperparameters[f'antmaze-large-navigate-singletask{task_suffix}-v0'] = dict(
        fql_hyperparameters['antmaze-large-play-v0']
    )

for variant, alpha in (('single', 300.0), ('double', 100.0)):
    visual_defaults = {
        'lr': 3e-4,
        'eta': 1.0,
        'alpha': alpha,
        'T': 10,
        'max_q_backup': False,
        'reward_tune': 'no',
        'eval_freq': 100,
        'num_epochs': 500,
        'gn': 2.0,
        'encoder': 'impala_small',
        'frame_stack': 3,
        'p_aug': 0.5,
    }
    for task_suffix in ('-task1', '-task2', '-task3', '-task4', '-task5'):
        fql_hyperparameters[f'visual-cube-{variant}-play-singletask{task_suffix}-v0'] = dict(visual_defaults)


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


def prepare_observation(observation):
    observation = np.asarray(observation)
    if observation.dtype.kind in 'iu':
        return observation
    return observation.astype(np.float32, copy=False)


def clip_dataset_actions(dataset, action_clip_eps):
    if action_clip_eps is None:
        return dataset
    clipped = dict(dataset)
    clipped['actions'] = np.clip(clipped['actions'], -1 + action_clip_eps, 1 - action_clip_eps)
    return clipped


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
        train_dataset = clip_dataset_actions(train_dataset, args.action_clip_eps)
        return env, train_dataset, 'ogbench'

    try:
        import gym
    except ImportError as exc:
        raise ImportError("D4RL backend requested, but `gym` is not installed in the current Python environment.") from exc

    try:
        import d4rl  # noqa: F401
    except ImportError as exc:
        raise ImportError("D4RL backend requested, but `d4rl` is not installed in the current Python environment.") from exc

    env = gym.make(env_name)
    with open(f'dataset/{env_name}.pkl', 'rb') as f:
        dataset = pickle.load(f)
    dataset = clip_dataset_actions(dataset, args.action_clip_eps)
    return env, dataset, 'd4rl'


def seed_env(env, seed):
    try:
        env.reset(seed=seed)
    except TypeError:
        if hasattr(env, 'seed'):
            env.seed(seed)


def reset_env(env, seed=None):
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
        return prepare_observation(out[0]), out[1]
    return prepare_observation(out), {}


def step_env(env, action):
    out = env.step(action)
    if len(out) == 5:
        next_state, reward, terminated, truncated, info = out
        done = terminated or truncated
    else:
        next_state, reward, done, info = out
    return prepare_observation(next_state), reward, done, info


def get_normalized_score(env, avg_reward, scores, successes=None):
    if hasattr(env, 'get_normalized_score'):
        normalized_scores = [env.get_normalized_score(s) for s in scores]
        return env.get_normalized_score(avg_reward), np.std(normalized_scores)

    if successes is not None and len(successes) > 0:
        return np.mean(successes), np.std(successes)

    return avg_reward, np.std(scores)


def train_agent(env, env_name, dataset, state_dim, observation_shape, action_dim, max_action, device, output_dir, writer, args):
    data_sampler = VisualDataSampler(
        dataset,
        device,
        args.reward_tune,
        frame_stack=args.frame_stack,
        p_aug=args.p_aug,
    )
    utils.print_banner('Loaded buffer')

    from agents.ql_flow import Flow_QL

    agent = Flow_QL(
        state_dim=state_dim,
        observation_shape=observation_shape,
        action_dim=action_dim,
        max_action=max_action,
        device=device,
        discount=args.discount,
        tau=args.tau,
        max_q_backup=args.max_q_backup,
        eta=args.eta,
        alpha=args.alpha,
        normalize_q_loss=args.normalize_q_loss,
        layer_norm=args.layer_norm,
        q_agg=args.q_agg,
        n_timesteps=args.T,
        ema_decay=args.ema_decay,
        lr=args.lr,
        lr_decay=args.lr_decay,
        lr_maxt=1000,
        grad_norm=args.gn,
        step_start_ema=args.num_steps_per_epoch,
        encoder=args.encoder,
    )

    latest_id = 0
    if args.resume:
        checkpoint_files = [f for f in os.listdir(output_dir) if f.startswith('flow_') and f.endswith('.pth')]
        if checkpoint_files:
            latest_id = max(int(f.replace('flow_', '').replace('.pth', '')) for f in checkpoint_files)
            print(f"Loading model from checkpoint: epoch {latest_id}")
            agent.load_model(output_dir, id=latest_id, map_location=device)
        else:
            print("No saved checkpoints found. Starting from scratch.")

    early_stop = False
    stop_check = utils.EarlyStopping(tolerance=1, min_delta=0.0)

    evaluations = []
    training_iters = latest_id * args.num_steps_per_epoch if args.resume else 0
    max_timesteps = args.num_epochs * args.num_steps_per_epoch
    metric = 100.0
    utils.print_banner("Training Start", separator="*", num_star=90)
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

        flow_loss = np.mean(loss_metric['flow_loss'])
        ql_loss = np.mean(loss_metric['ql_loss'])
        distill_loss = np.mean(loss_metric['distill_loss'])
        one_step_loss = np.mean(loss_metric['one_step_loss'])
        critic_loss = np.mean(loss_metric['critic_loss'])
        used_time = curr_time - start_time

        utils.print_banner(f"Train step: {training_iters}", separator="*", num_star=90)
        logger.record_tabular('Trained Epochs', curr_epoch)
        logger.record_tabular('Flow Loss', flow_loss)
        logger.record_tabular('QL Loss', ql_loss)
        logger.record_tabular('Distill Loss', distill_loss)
        logger.record_tabular('One-Step Loss', one_step_loss)
        logger.record_tabular('Critic Loss', critic_loss)
        logger.record_tabular('Time', used_time)

        writer.add_scalar("charts/time", used_time, training_iters)

        eval_res, eval_res_std, eval_norm_res, eval_norm_res_std = eval_policy(
            agent,
            args.env_name,
            args.seed,
            args,
            eval_episodes=args.eval_episodes,
        )
        evaluations.append([
            eval_res,
            eval_res_std,
            eval_norm_res,
            eval_norm_res_std,
            flow_loss,
            ql_loss,
            distill_loss,
            one_step_loss,
            critic_loss,
            curr_epoch,
        ])
        np.save(os.path.join(output_dir, "eval"), evaluations)
        logger.record_tabular('Average Episodic Reward', eval_res)
        logger.record_tabular('Average Episodic Reward Std', eval_res_std)
        logger.record_tabular('Average Episodic N-Reward', eval_norm_res)
        logger.record_tabular('Average Episodic N-Reward Std', eval_norm_res_std)
        logger.dump_tabular()

        writer.add_scalar("eval_charts/flow_loss", flow_loss, training_iters)
        writer.add_scalar("eval_charts/ql_loss", ql_loss, training_iters)
        writer.add_scalar("eval_charts/distill_loss", distill_loss, training_iters)
        writer.add_scalar("eval_charts/one_step_loss", one_step_loss, training_iters)
        writer.add_scalar("eval_charts/critic_loss", critic_loss, training_iters)
        writer.add_scalar("eval_charts/eval_reward", eval_res, training_iters)
        writer.add_scalar("eval_charts/eval_reward_std", eval_res_std, training_iters)
        writer.add_scalar("eval_charts/eval_norm_reward", eval_norm_res, training_iters)
        writer.add_scalar("eval_charts/eval_norm_reward_std", eval_norm_res_std, training_iters)

        if args.early_stop:
            early_stop = stop_check(metric, flow_loss)

        metric = flow_loss

        if args.save_best_model:
            agent.save_model(output_dir, curr_epoch)

    scores = np.array(evaluations)
    raw_rewards = scores[:, 0]
    best_raw_id = np.argmax(raw_rewards)

    best_res = {
        'epoch': scores[best_raw_id][-1],
        'best normalized score avg': scores[best_raw_id][2],
        'best normalized score std': scores[best_raw_id][3],
        'best raw score avg': scores[best_raw_id][0],
        'best raw score std': scores[best_raw_id][1],
    }

    with open(os.path.join(output_dir, "best_score.txt"), 'w') as f:
        f.write(json.dumps(best_res))

    writer.close()

    if args.save_best_model:
        mapping = {
            f"flow_{int(scores[best_raw_id, -1])}.pth": "flow_offline.pth",
            f"one_step_{int(scores[best_raw_id, -1])}.pth": "one_step_offline.pth",
            f"critic_{int(scores[best_raw_id, -1])}.pth": "critic_offline.pth",
        }

        for file_name in os.listdir(output_dir):
            if file_name.endswith(".pth"):
                if file_name in mapping:
                    os.rename(os.path.join(output_dir, file_name), os.path.join(output_dir, mapping[file_name]))
                elif file_name not in mapping.values():
                    os.remove(os.path.join(output_dir, file_name))

    writer.close()


def eval_policy(policy, env_name, seed, args, eval_episodes=10):
    if args.dataset_backend == 'ogbench' or (args.dataset_backend == 'auto' and is_ogbench_env(env_name)):
        import ogbench

        eval_env = ogbench.make_env_and_datasets(
            env_name,
            env_only=True,
            dataset_dir=args.dataset_dir,
        )
        if isinstance(eval_env, tuple):
            eval_env = eval_env[0]
        if args.frame_stack is not None:
            eval_env = FrameStackWrapper(eval_env, args.frame_stack)
            eval_env.reset()
    else:
        import gym

        eval_env = gym.make(env_name)

    seed_env(eval_env, seed + 100)

    policy.flow_model.eval()
    policy.flow_policy.eval()
    policy.one_step_policy.eval()

    scores = []
    successes = []
    for _ in range(eval_episodes):
        traj_return = 0.0
        state, info = reset_env(eval_env)
        done = False
        while not done:
            action = policy.sample_action(state)
            state, reward, done, info = step_env(eval_env, action)
            traj_return += reward
        scores.append(traj_return)
        if isinstance(info, dict) and 'success' in info:
            successes.append(float(info['success']))

    avg_reward = np.mean(scores)
    std_reward = np.std(scores)
    avg_norm_score, std_norm_score = get_normalized_score(eval_env, avg_reward, scores, successes)

    policy.flow_model.train()
    policy.flow_policy.train()
    policy.one_step_policy.train()

    utils.print_banner(f"Evaluation over {eval_episodes} episodes: {avg_reward:.2f} {avg_norm_score:.2f}")
    return avg_reward, std_reward, avg_norm_score, std_norm_score


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", default='fql_exp_1', type=str)
    parser.add_argument('--device', default=0, type=int)
    parser.add_argument("--env_name", default="walker2d-medium-expert-v2", type=str)
    parser.add_argument("--dir", default="results", type=str)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--num_steps_per_epoch", default=1000, type=int)
    parser.add_argument("--resume", action='store_true', help="Resume training from a checkpoint")
    parser.add_argument("--dataset_backend", default="auto", choices=["auto", "d4rl", "ogbench"], type=str)
    parser.add_argument("--dataset_dir", default=os.path.expanduser("~/.ogbench/data"), type=str)

    parser.add_argument("--batch_size", default=256, type=int)
    parser.add_argument("--lr_decay", action='store_true')
    parser.add_argument('--early_stop', action='store_true')
    parser.add_argument('--save_best_model', action='store_true')

    parser.add_argument("--discount", default=0.99, type=float)
    parser.add_argument("--tau", default=0.005, type=float)

    parser.add_argument("--T", default=-1, type=int, help="Number of Euler steps for flow sampling")

    parser.add_argument("--lr", default=-1.0, type=float)
    parser.add_argument("--eta", default=-1.0, type=float, help="Weight for Q-learning loss")
    parser.add_argument("--alpha", default=-1.0, type=float, help="Weight for distillation loss")
    parser.add_argument("--gn", default=-1.0, type=float)
    parser.add_argument("--ema_decay", default=0.999, type=float)
    parser.add_argument("--normalize_q_loss", action='store_true', help="Whether to normalize Q loss")
    parser.add_argument("--layer_norm", action='store_true', default=True, help="Whether to use LayerNorm in critic")
    parser.add_argument("--q_agg", default='mean', type=str, choices=['mean', 'min'], help="Aggregation method for target Q values")
    parser.add_argument("--num_epochs", default=-1, type=int)
    parser.add_argument("--eval_freq", default=-1, type=int)
    parser.add_argument("--eval_episodes", default=-1, type=int)
    parser.add_argument("--encoder", default=None, type=str)
    parser.add_argument("--frame_stack", default=0, type=int)
    parser.add_argument("--p_aug", default=-1.0, type=float)
    parser.add_argument("--action_clip_eps", default=1e-5, type=float)

    args = parser.parse_args()
    args.device = f"cuda:{args.device}" if torch.cuda.is_available() else "cpu"
    args.output_dir = f'{args.dir}'

    hyperparameters = fql_hyperparameters[args.env_name]

    if args.num_epochs == -1:
        args.num_epochs = hyperparameters['num_epochs']
    if args.eval_freq == -1:
        args.eval_freq = hyperparameters['eval_freq']
    if args.eval_episodes == -1:
        args.eval_episodes = 10 if 'v2' in args.env_name else 100
    if args.T == -1:
        args.T = hyperparameters['T']

    if args.lr == -1.0:
        args.lr = hyperparameters['lr']
    if args.eta == -1.0:
        args.eta = hyperparameters['eta']
    if args.alpha == -1.0:
        args.alpha = hyperparameters['alpha']
    if args.gn == -1.0:
        args.gn = hyperparameters['gn']

    args.max_q_backup = hyperparameters['max_q_backup']
    args.reward_tune = hyperparameters['reward_tune']

    if args.encoder is None:
        args.encoder = hyperparameters.get('encoder')
    if args.frame_stack <= 0:
        args.frame_stack = hyperparameters.get('frame_stack')
    if args.p_aug < 0:
        args.p_aug = hyperparameters.get('p_aug')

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
        print("Resuming the experiment...")

    writer = create_wandb_logger(
        args,
        default_project="flow-ql",
        run_name=f"{args.env_name}_{args.exp}",
        output_dir=results_dir,
    )
    writer.add_text(
        "fql_hyperparameters",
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

    variant.update(state_dim=state_dim)
    variant.update(observation_shape=observation_shape)
    variant.update(action_dim=action_dim)
    variant.update(max_action=max_action)
    setup_logger(os.path.basename(results_dir), variant=variant, log_dir=results_dir)
    utils.print_banner(f"Env: {args.env_name}, observation_shape: {observation_shape}, action_dim: {action_dim}")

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
        args,
    )
