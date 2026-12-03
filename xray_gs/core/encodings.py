"""位置编码。

- ``VectorPositionalEncoding``：用于时间 t 的 (x, sin(2^k x), cos(2^k x))。
- ``PhaseEncoding``：周期相位编码 sin(2πk·p)，保证 phase=0 与 phase=1 编码一致。
"""

from __future__ import annotations

import torch


class VectorPositionalEncoding(torch.nn.Module):
    def __init__(self, input_channels: int, n_frequencies: int,
                 log_sampling: bool = True):
        super().__init__()
        self.n_frequencies = n_frequencies
        self.input_channels = input_channels
        self.output_channels = input_channels * (2 * n_frequencies + 1)

        max_freq = n_frequencies - 1
        if log_sampling:
            freq_bands = 2.0 ** torch.linspace(0.0, max_freq, steps=n_frequencies)
        else:
            freq_bands = torch.linspace(2.0 ** 0.0, 2.0 ** max_freq, steps=n_frequencies)
        self.register_buffer("freq_bands", freq_bands)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        angles = torch.einsum("BC,F->BCF", x, self.freq_bands)
        sincos = torch.stack([torch.sin(angles), torch.cos(angles)], dim=-1)
        return torch.cat([x, sincos.flatten(1)], dim=-1)

    def get_output_n_channels(self) -> int:
        return self.output_channels


class PhaseEncoding(torch.nn.Module):
    def __init__(self, input_channels: int = 1, T: float = 1.0,
                 n_frequencies: int = 1, include_input: bool = False):
        super().__init__()
        self.input_channels = input_channels
        self.T = T
        self.n_frequencies = n_frequencies
        self.output_channels = input_channels * 2 * n_frequencies

        freq_bands = 2 ** torch.linspace(0, n_frequencies, steps=n_frequencies)
        freq_bands = freq_bands * 2 * torch.pi / T
        self.register_buffer("freq_bands", freq_bands)

        self.include_input = include_input
        if include_input:
            self.output_channels += input_channels

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t = torch.fmod(t, self.T)
        angles = torch.einsum("BC,F->BCF", t, self.freq_bands)
        sincos = torch.stack([torch.sin(angles), torch.cos(angles)], dim=-1).flatten(1)
        return torch.cat([t, sincos], dim=-1) if self.include_input else sincos

    def get_output_n_channels(self) -> int:
        return self.output_channels
