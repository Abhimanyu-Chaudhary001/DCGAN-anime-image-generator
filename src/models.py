"""DCGAN generator (transposed convolutions) and discriminator for 64x64 RGB images.

Generator:      z (N, LATENT_DIM, 1, 1) -> 4x4 -> 8x8 -> 16x16 -> 32x32 -> 64x64 (N, 3, 64, 64)
                each step is ConvTranspose2d + BatchNorm + ReLU; the last uses Tanh.
Discriminator:  64x64 -> 32 -> 16 -> 8 -> 4 -> 1 logit per image (N, 1)
                Conv2d + BatchNorm + LeakyReLU(0.2); no BatchNorm on the first layer.
                It returns raw logits, so train it with nn.BCEWithLogitsLoss.
"""
import torch
import torch.nn as nn

from src import config


def init_weights(m):
    """DCGAN init: N(0, 0.02) for conv weights, N(1, 0.02) for batchnorm weights."""
    name = m.__class__.__name__
    if "Conv" in name:
        nn.init.normal_(m.weight, 0.0, 0.02)
    elif "BatchNorm" in name:
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)


def _up(in_ch, out_ch, stride=2, padding=1):
    return [
        nn.ConvTranspose2d(in_ch, out_ch, 4, stride, padding, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    ]


def _down(in_ch, out_ch, bn=True):
    layers = [nn.Conv2d(in_ch, out_ch, 4, 2, 1, bias=False)]
    if bn:
        layers.append(nn.BatchNorm2d(out_ch))
    layers.append(nn.LeakyReLU(0.2, inplace=True))
    return layers


class Generator(nn.Module):
    def __init__(self, latent_dim=config.LATENT_DIM, features=config.G_FEATURES, channels=3):
        super().__init__()
        f = features
        self.net = nn.Sequential(
            *_up(latent_dim, f * 8, stride=1, padding=0),   # 1 -> 4
            *_up(f * 8, f * 4),                             # 4 -> 8
            *_up(f * 4, f * 2),                             # 8 -> 16
            *_up(f * 2, f),                                 # 16 -> 32
            nn.ConvTranspose2d(f, channels, 4, 2, 1, bias=False),  # 32 -> 64
            nn.Tanh(),
        )
        self.apply(init_weights)

    def forward(self, z):
        if z.dim() == 2:
            z = z[:, :, None, None]
        return self.net(z)


class Discriminator(nn.Module):
    def __init__(self, features=config.D_FEATURES, channels=3):
        super().__init__()
        f = features
        self.net = nn.Sequential(
            *_down(channels, f, bn=False),      # 64 -> 32
            *_down(f, f * 2),                   # 32 -> 16
            *_down(f * 2, f * 4),               # 16 -> 8
            *_down(f * 4, f * 8),               # 8 -> 4
            nn.Conv2d(f * 8, 1, 4, 1, 0, bias=False),  # 4 -> 1
            nn.Flatten(),
        )
        self.apply(init_weights)

    def forward(self, x):
        return self.net(x)


def sample_noise(n, device=config.DEVICE, latent_dim=config.LATENT_DIM):
    return torch.randn(n, latent_dim, 1, 1, device=device)
