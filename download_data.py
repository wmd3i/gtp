import gym
import numpy as np
import collections
import pickle
import d4rl
import os
import h5py

LOCOMOTION_ENVS = ["halfcheetah", "hopper", "walker2d"]
LOCOMOTION_DATASET_TYPES = ["medium", "medium-expert", "medium-replay", "expert"]
OTHER_ENVS = [
    "antmaze-umaze-v0",
    "antmaze-umaze-diverse-v0",
    "antmaze-medium-play-v0",
    "antmaze-medium-diverse-v0",
    "antmaze-large-play-v0",
    "antmaze-large-diverse-v0",
    "pen-human-v1",
    "pen-cloned-v1",
    "kitchen-complete-v0",
    "kitchen-partial-v0",
    "kitchen-mixed-v0",
]

# Guarantee that the dataset folder exists
os.makedirs("dataset", exist_ok=True)


def load_qlearning_dataset(env_name):
    env = gym.make(env_name)
    dataset_path = getattr(env, "dataset_filepath", None)

    if dataset_path and os.path.exists(dataset_path):
        try:
            with h5py.File(dataset_path, "r"):
                pass
        except OSError as exc:
            print(f"Corrupted D4RL file detected for {env_name}: {dataset_path}")
            print(f"Removing broken file and retrying download: {exc}")
            os.remove(dataset_path)

    try:
        return d4rl.qlearning_dataset(env)
    except OSError as exc:
        if dataset_path and os.path.exists(dataset_path):
            print(f"Retrying after removing unreadable file for {env_name}: {dataset_path}")
            os.remove(dataset_path)
            return d4rl.qlearning_dataset(env)
        raise


def dump_dataset(env_name):
    dataset = load_qlearning_dataset(env_name)
    with open(f"dataset/{env_name}.pkl", "wb") as f:
        pickle.dump(dataset, f)


def main():
    for env_name in LOCOMOTION_ENVS:
        for dataset_type in LOCOMOTION_DATASET_TYPES:
            dump_dataset(f"{env_name}-{dataset_type}-v2")

    for env_name in OTHER_ENVS:
        dump_dataset(env_name)


if __name__ == "__main__":
    main()
