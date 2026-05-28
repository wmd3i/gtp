import torch
import torch.nn as nn
import torch.nn.functional as F


def _downsample_size(size):
    return (size + 1) // 2


class ResNetBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x):
        residual = x
        x = F.relu(x)
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        return x + residual


class ResNetStack(nn.Module):
    def __init__(self, in_channels, out_channels, num_blocks, max_pooling=True):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.max_pooling = max_pooling
        self.blocks = nn.ModuleList([ResNetBlock(out_channels) for _ in range(num_blocks)])

    def forward(self, x):
        x = self.conv(x)
        if self.max_pooling:
            x = F.max_pool2d(x, kernel_size=3, stride=2, padding=1)
        for block in self.blocks:
            x = block(x)
        return x


class ImpalaEncoder(nn.Module):
    def __init__(
        self,
        observation_shape,
        width=1,
        stack_sizes=(16, 32, 32),
        num_blocks=2,
        mlp_hidden_dims=(512,),
        layer_norm=False,
    ):
        super().__init__()
        if len(observation_shape) != 3:
            raise ValueError(f"ImpalaEncoder expects HWC observations, got {observation_shape}")

        height, width_px, channels = observation_shape
        self.observation_shape = tuple(observation_shape)
        self.layer_norm = layer_norm

        in_channels = channels
        stacks = []
        for stack_size in stack_sizes:
            out_channels = stack_size * width
            stacks.append(ResNetStack(in_channels, out_channels, num_blocks=num_blocks))
            in_channels = out_channels
            height = _downsample_size(height)
            width_px = _downsample_size(width_px)
        self.stacks = nn.ModuleList(stacks)

        flat_dim = height * width_px * in_channels
        mlp_layers = []
        hidden_dims = tuple(mlp_hidden_dims)
        in_dim = flat_dim
        for hidden_dim in hidden_dims:
            mlp_layers.append(nn.Linear(in_dim, hidden_dim))
            if layer_norm:
                mlp_layers.append(nn.LayerNorm(hidden_dim))
            mlp_layers.append(nn.GELU())
            in_dim = hidden_dim
        self.projector = nn.Sequential(*mlp_layers)
        self.output_dim = in_dim

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError(f"ImpalaEncoder expects 4D input, got shape {tuple(x.shape)}")

        if x.shape[-1] == self.observation_shape[-1]:
            x = x.permute(0, 3, 1, 2)
        elif x.shape[1] != self.observation_shape[-1]:
            raise ValueError(
                f"ImpalaEncoder expected channel dimension {self.observation_shape[-1]}, got input shape {tuple(x.shape)}"
            )

        x = x.float() / 255.0
        for stack in self.stacks:
            x = stack(x)
        x = F.relu(x)
        x = x.reshape(x.shape[0], -1)
        x = self.projector(x)
        return x


def create_encoder(name, observation_shape):
    if name is None:
        return None
    if name == "impala":
        return ImpalaEncoder(observation_shape=observation_shape)
    if name == "impala_small":
        return ImpalaEncoder(observation_shape=observation_shape, num_blocks=1)
    if name == "impala_large":
        return ImpalaEncoder(
            observation_shape=observation_shape,
            stack_sizes=(64, 128, 128),
            mlp_hidden_dims=(1024,),
        )
    if name == "impala_debug":
        return ImpalaEncoder(observation_shape=observation_shape, stack_sizes=(4, 4), num_blocks=1)
    raise ValueError(f"Unsupported encoder: {name}")
