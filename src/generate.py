"""Generate anime images with a trained generator.

Run from the project root:
    python -m src.generate                     # 64 random images -> outputs/generated.png
    python -m src.generate --n 16 --seed 7
    python -m src.generate --interpolate       # latent-space walk between random points
"""
import argparse
import os

import torch

from src import config
from src.models import Generator, sample_noise
from src.utils import save_grid


def load_generator(path=config.GENERATOR_PATH, device=config.DEVICE):
    G = Generator().to(device)
    state = torch.load(path, map_location=device)
    G.load_state_dict(state["G"] if "G" in state else state)  # accepts checkpoints too
    return G.eval()


@torch.no_grad()
def generate(G, n=64, seed=None, device=config.DEVICE):
    if seed is not None:
        torch.manual_seed(seed)
    return G(sample_noise(n, device))


@torch.no_grad()
def interpolate(G, rows=8, steps=8, seed=None, device=config.DEVICE):
    """Each row walks linearly between two random latent vectors."""
    if seed is not None:
        torch.manual_seed(seed)
    a, b = sample_noise(rows, device), sample_noise(rows, device)
    t = torch.linspace(0, 1, steps, device=device).view(1, steps, 1, 1, 1)
    z = (a[:, None] * (1 - t) + b[:, None] * t).reshape(rows * steps, -1, 1, 1)
    return G(z)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=config.GENERATOR_PATH)
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--interpolate", action="store_true")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    G = load_generator(args.weights)
    if args.interpolate:
        out = args.out or os.path.join(config.SAMPLES_DIR, "interpolation.png")
        save_grid(interpolate(G, seed=args.seed), out, nrow=8)
    else:
        out = args.out or os.path.join(config.SAMPLES_DIR, "generated.png")
        save_grid(generate(G, args.n, args.seed), out, nrow=8)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
