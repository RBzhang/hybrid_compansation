from __future__ import annotations

import torch
from torch import nn


class LayerNorm2d(nn.Module):
    """Channel-wise layer normalization for image features."""

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        variance = (x - mean).pow(2).mean(dim=1, keepdim=True)
        return (x - mean) / torch.sqrt(variance + self.eps) * self.weight + self.bias


class SimpleGate(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class SimpleChannelAttention(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        hidden = max(channels // 2, 1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.proj(self.pool(x))


class NAFBlock(nn.Module):
    """The NAFNet block adapted to single-channel MetaIoT restoration."""

    def __init__(self, channels: int, dw_expand: int = 2, ffn_expand: int = 2):
        super().__init__()
        dw_channels = channels * dw_expand
        ffn_channels = channels * ffn_expand
        self.norm1 = LayerNorm2d(channels)
        self.conv1 = nn.Conv2d(channels, dw_channels, 1, bias=True)
        self.dwconv = nn.Conv2d(
            dw_channels,
            dw_channels,
            3,
            padding=1,
            groups=dw_channels,
            bias=True,
        )
        self.sg1 = SimpleGate()
        self.sca = SimpleChannelAttention(dw_channels // 2)
        self.conv2 = nn.Conv2d(dw_channels // 2, channels, 1, bias=True)

        self.norm2 = LayerNorm2d(channels)
        self.conv3 = nn.Conv2d(channels, ffn_channels * 2, 1, bias=True)
        self.sg2 = SimpleGate()
        self.conv4 = nn.Conv2d(ffn_channels, channels, 1, bias=True)

        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.norm1(x)
        residual = self.conv1(residual)
        residual = self.dwconv(residual)
        residual = self.sg1(residual)
        residual = self.sca(residual)
        residual = self.conv2(residual)
        x = x + residual * self.beta

        residual = self.norm2(x)
        residual = self.conv3(residual)
        residual = self.sg2(residual)
        residual = self.conv4(residual)
        return x + residual * self.gamma


def _blocks(channels: int, count: int) -> nn.Sequential:
    return nn.Sequential(*(NAFBlock(channels) for _ in range(count)))


class NAFNetBaseline(nn.Module):
    """Lightweight grayscale NAFNet for the pure No-Key denoising baseline.

    The model follows the NAFNet encoder/middle/decoder pattern, but uses
    three scales and a smaller channel width so it fits the local 12 GiB GPU.
    Key-frame tensors are accepted by the common model interface and ignored.
    """

    def __init__(
        self,
        width: int = 32,
        enc_blocks: tuple[int, int, int] = (2, 2, 4),
        middle_blocks: int = 4,
        dec_blocks: tuple[int, int, int] = (2, 2, 2),
        in_channels: int = 1,
        out_channels: int = 1,
    ):
        super().__init__()
        if len(enc_blocks) != 3 or len(dec_blocks) != 3:
            raise ValueError("NAFNetBaseline expects three encoder and decoder stages")
        self.intro = nn.Conv2d(in_channels, width, 3, padding=1, bias=True)
        self.encoders = nn.ModuleList(
            [
                _blocks(width, enc_blocks[0]),
                _blocks(width * 2, enc_blocks[1]),
                _blocks(width * 4, enc_blocks[2]),
            ]
        )
        self.downs = nn.ModuleList(
            [
                nn.Conv2d(width, width * 2, 2, stride=2, bias=True),
                nn.Conv2d(width * 2, width * 4, 2, stride=2, bias=True),
            ]
        )
        self.middle = _blocks(width * 4, middle_blocks)
        self.ups = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(width * 4, width * 8, 1, bias=True),
                    nn.PixelShuffle(2),
                ),
                nn.Sequential(
                    nn.Conv2d(width * 2, width * 4, 1, bias=True),
                    nn.PixelShuffle(2),
                ),
            ]
        )
        self.decoders = nn.ModuleList(
            [
                _blocks(width * 2, dec_blocks[0]),
                _blocks(width, dec_blocks[1]),
                _blocks(width, dec_blocks[2]),
            ]
        )
        self.ending = nn.Conv2d(width, out_channels, 3, padding=1, bias=True)

    def forward(
        self,
        noisy: torch.Tensor,
        prev_key: torch.Tensor | None = None,
        next_key: torch.Tensor | None = None,
        meta: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del prev_key, next_key, meta
        input_image = noisy
        x = self.intro(input_image)

        enc1 = self.encoders[0](x)
        x = self.downs[0](enc1)
        enc2 = self.encoders[1](x)
        x = self.downs[1](enc2)
        x = self.encoders[2](x)
        x = self.middle(x)

        x = self.ups[0](x)
        x = x + enc2
        x = self.decoders[0](x)
        x = self.ups[1](x)
        x = x + enc1
        x = self.decoders[1](x)
        x = self.decoders[2](x)

        restored = torch.clamp(input_image + self.ending(x), 0.0, 1.0)
        return {"restored": restored}

