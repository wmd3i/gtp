# Scripts

The scripts are grouped by dataset family and intended use.

## Layout

- `examples/`: small smoke-test style runs.
- `d4rl/`: D4RL sweeps for GTP and Flow Q-Learning.
- `ogbench/`: OGBench cube and visual cube experiments.
- `legacy/`: historical scripts kept for reference.

All scripts write logs under `log/` and accept additional trainer flags as trailing command-line arguments.

## D4RL

Run one lightweight kitchen example:

```bash
bash scripts/examples/train_gtp_kitchen.sh
```

Run the default GTP D4RL sweep with at most five jobs in parallel:

```bash
MAX_PARALLEL=5 bash scripts/d4rl/run_gtp_sweep.sh
```

Limit the sweep with environment variables:

```bash
ENVS="walker2d-medium-expert-v2 hopper-medium-v2" SEED_LIST="1 2 3" bash scripts/d4rl/run_gtp_sweep.sh
```

Run a Flow Q-Learning D4RL sweep for one environment:

```bash
ENV_NAME=walker2d-medium-expert-v2 bash scripts/d4rl/run_flowql_sweep.sh
```

## OGBench

Run the state-based cube single-task paper sweep:

```bash
bash scripts/ogbench/run_cube_single_paper.sh
```

Run the state-based cube double-task paper sweep:

```bash
bash scripts/ogbench/run_cube_double_paper.sh
```

Run a quick state-based cube check:

```bash
TASK_IDS="1" SEED=0 bash scripts/ogbench/run_cube_single_quick.sh
```

Run visual cube experiments:

```bash
bash scripts/ogbench/run_visual_cube_single.sh
VARIANT=double bash scripts/ogbench/run_visual_cube.sh
TRAINER=flow_ql TASK_IDS="1 2" bash scripts/ogbench/run_visual_cube_single.sh
```

Common overrides:

```bash
DEVICE=0 DATASET_DIR=$HOME/.ogbench/data NUM_EPOCHS=1000 EVAL_EPISODES=50 bash scripts/ogbench/run_visual_cube_single.sh
```
