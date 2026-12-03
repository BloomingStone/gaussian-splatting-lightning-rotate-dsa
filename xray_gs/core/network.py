"""hash-grid 编码与 MLP 工厂。

只保留两阶段重建必需的路径：
- ``HashGridEncoding``：tinycudann HashGrid（场景坐标固定 [-150, 150]）；
- ``NetworkFactory``：tcnn FullyFusedMLP / CutlassMLP，附纯 torch 回退（无 tcnn 环境）；
- ``MLP``：带输入 skip-connection 的多层网络（与旧实现一致）。
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


SCENE_MIN = -150.0
SCENE_MAX = 150.0


class HashGridEncoding(nn.Module):
    """tinycudann 多分辨率 hash-grid 编码。"""

    def __init__(self, n_levels: int = 16, n_features_per_level: int = 4,
                 log2_hashmap_size: int = 19, base_resolution: int = 16,
                 max_resolution: int = 128):
        super().__init__()
        self.n_levels = n_levels
        self.n_features_per_level = n_features_per_level
        if n_levels > 1:
            self.growth_factor = float(np.exp(
                (np.log(max_resolution) - np.log(base_resolution)) / (n_levels - 1)
            ))
        else:
            self.growth_factor = 1.0
        self.scene_range = SCENE_MAX - SCENE_MIN

        import tinycudann as tcnn
        self.encoder = tcnn.Encoding(
            n_input_dims=3,
            encoding_config={
                "otype": "HashGrid",
                "n_levels": n_levels,
                "n_features_per_level": n_features_per_level,
                "log2_hashmap_size": log2_hashmap_size,
                "base_resolution": base_resolution,
                "per_level_scale": self.growth_factor,
                "interpolation": "Smoothstep",
            },
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = ((x - SCENE_MIN) / self.scene_range).clamp(0.0, 1.0)
        return self.encoder(x_norm)

    def get_output_n_channels(self) -> int:
        return self.n_levels * self.n_features_per_level


class NetworkFactory:
    """按递增 seed 创建 tcnn 网络（保证同进程内各网络初始化不同）。"""

    seed: int = 1337

    def __init__(self, tcnn: bool = True):
        self.use_tcnn = tcnn

    def _next_seed(self) -> int:
        s = NetworkFactory.seed
        NetworkFactory.seed += 1
        return s

    def get_hashgrid_encoding(self, n_levels: int = 16, n_features_per_level: int = 4,
                              log2_hashmap_size: int = 19, base_resolution: int = 16,
                              max_resolution: int = 128) -> HashGridEncoding:
        return HashGridEncoding(
            n_levels=n_levels,
            n_features_per_level=n_features_per_level,
            log2_hashmap_size=log2_hashmap_size,
            base_resolution=base_resolution,
            max_resolution=max_resolution,
        )

    @staticmethod
    def _torch_activation(name: str):
        if name == "None":
            return None
        if name == "ReLU":
            return nn.ReLU()
        if name == "Sigmoid":
            return nn.Sigmoid()
        raise ValueError(f"unsupported activation {name}")

    def _torch_layer(self, in_f: int, out_f: int, act: str) -> list[nn.Module]:
        layers: list[nn.Module] = [nn.Linear(in_f, out_f)]
        a = self._torch_activation(act)
        if a is not None:
            layers.append(a)
        return layers

    def get_network(self, n_input_dims: int, n_output_dims: int, n_layers: int,
                    n_neurons: int, activation: str = "ReLU",
                    output_activation: str = "None") -> nn.Module:
        assert n_layers > 0 and n_neurons > 0
        if self.use_tcnn:
            import tinycudann as tcnn
            otype = "FullyFusedMLP"
            if n_neurons not in (16, 32, 64, 128) or n_layers == 1:
                otype = "CutlassMLP"
            return tcnn.Network(
                n_input_dims=n_input_dims,
                n_output_dims=n_output_dims,
                network_config={
                    "otype": otype,
                    "activation": activation,
                    "output_activation": output_activation,
                    "n_neurons": n_neurons,
                    "n_hidden_layers": n_layers - 1,
                },
                seed=self._next_seed(),
            )

        layers: list[nn.Module] = []
        in_f = n_input_dims
        for _ in range(n_layers - 1):
            layers += self._torch_layer(in_f, n_neurons, activation)
            in_f = n_neurons
        layers += self._torch_layer(in_f, n_output_dims, output_activation)
        return nn.Sequential(*layers)

    def get_linear(self, in_features: int, out_features: int) -> nn.Module:
        return self.get_network(
            n_input_dims=in_features, n_output_dims=out_features,
            n_layers=1, n_neurons=out_features,
            activation="ReLU", output_activation="None",
        )


class MLP(nn.Module):
    """逐层拼接输入的 skip-connection MLP（与旧实现数值一致）。"""

    def __init__(self, D: int, W: int, layers: int, input_ch: int, output_ch: int,
                 net_factory: NetworkFactory):
        super().__init__()

        def _block(ch_in: int) -> nn.Module:
            return net_factory.get_network(
                n_input_dims=ch_in, n_output_dims=W, n_layers=D, n_neurons=W,
                activation="ReLU", output_activation="ReLU",
            )

        input_dims = [input_ch] + [input_ch + W] * (layers - 1)
        self.skip_layers = nn.ModuleList([_block(d) for d in input_dims])
        self.out_layer = net_factory.get_linear(W + input_ch, output_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.skip_layers:
            h = layer(h)
            h = torch.cat([x, h], dim=-1)
        return self.out_layer(h)
