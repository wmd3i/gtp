import os

import numpy as np
import wandb


def _default_mode():
    if os.environ.get("WANDB_MODE"):
        return os.environ["WANDB_MODE"]
    if os.environ.get("WANDB_API_KEY"):
        return "online"
    return "offline"


class WandbLogger:
    def __init__(self, project, run_name, config=None, output_dir=None, group=None, entity=None, mode=None):
        self._wandb = wandb
        self._buffer = {}
        self._buffer_step = None
        self._run = wandb.init(
            project=project,
            name=run_name,
            config=config,
            dir=output_dir,
            group=group,
            entity=entity,
            mode=mode or _default_mode(),
            reinit="finish_previous",
        )

    def _flush(self):
        if self._buffer and self._buffer_step is not None:
            self._wandb.log(self._buffer, step=self._buffer_step)
            self._buffer = {}

    def _queue(self, name, value, step):
        step = int(step)
        if self._buffer_step is None:
            self._buffer_step = step
        elif step != self._buffer_step:
            self._flush()
            self._buffer_step = step
        self._buffer[name] = value

    def add_scalar(self, name, value, step):
        self._queue(name, float(value), step)

    def add_histogram(self, name, values, step):
        if hasattr(values, "detach"):
            values = values.detach().cpu().numpy()
        values = np.asarray(values)
        self._queue(name, self._wandb.Histogram(values), step)

    def add_text(self, name, text):
        self._run.summary[name] = text

    def close(self):
        self._flush()
        if self._run is not None:
            self._run.finish()
            self._run = None


def create_wandb_logger(args, default_project, run_name, output_dir):
    return WandbLogger(
        project=getattr(args, "wandb_project", None) or os.environ.get("WANDB_PROJECT") or default_project,
        run_name=getattr(args, "wandb_name", None) or run_name,
        config=dict(vars(args)),
        output_dir=output_dir,
        group=getattr(args, "wandb_group", None) or getattr(args, "exp", None),
        entity=getattr(args, "wandb_entity", None) or os.environ.get("WANDB_ENTITY"),
        mode=getattr(args, "wandb_mode", None) if hasattr(args, "wandb_mode") else None,
    )
