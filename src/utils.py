"""Seeding, image grids, checkpoints and loss plots."""
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torchvision.utils import save_image

from src import config


def seed_everything(seed=config.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_grid(images, path, nrow=8):
    """Save a batch of images in [-1, 1] as one PNG grid."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    save_image(images.detach().cpu(), path, nrow=nrow, normalize=True, value_range=(-1, 1), padding=2)


def save_checkpoint(path, epoch, G, D, opt_G, opt_D, history, fixed_noise):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(dict(epoch=epoch, G=G.state_dict(), D=D.state_dict(),
                    opt_G=opt_G.state_dict(), opt_D=opt_D.state_dict(),
                    history=history, fixed_noise=fixed_noise.cpu()), path)


def load_checkpoint(path, G, D, opt_G, opt_D, device=config.DEVICE):
    ckpt = torch.load(path, map_location=device)
    G.load_state_dict(ckpt["G"])
    D.load_state_dict(ckpt["D"])
    opt_G.load_state_dict(ckpt["opt_G"])
    opt_D.load_state_dict(ckpt["opt_D"])
    return ckpt["epoch"], ckpt["history"], ckpt["fixed_noise"].to(device)


def plot_losses(history, path):
    """history: list of dicts with step, loss_D, loss_G, D_real, D_fake."""
    df = pd.DataFrame(history)
    if df.empty:
        return
    smooth = df.set_index("step").rolling(50, min_periods=1).mean()
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    smooth[["loss_D", "loss_G"]].plot(ax=axs[0], lw=1.5, color=["#257de0", "#f47230"])
    axs[0].set_title("Loss (rolling mean, 50 steps)", loc="left")
    smooth[["D_real", "D_fake"]].plot(ax=axs[1], lw=1.5, color=["#257de0", "#f47230"])
    axs[1].set_title("Mean D(x) on real vs fake", loc="left")
    axs[1].set_ylim(0, 1)
    for ax in axs:
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
