"""Train the DCGAN.

Run from the project root:
    python -m src.clean                    # once: build artifacts/clean_index.csv
    python -m src.train                    # full run (config.EPOCHS)
    python -m src.train --epochs 1 --max-images 2000   # quick test
    python -m src.train --resume artifacts/checkpoints/last.pt
"""
import argparse
import os
import time

import torch
import torch.nn as nn

from src import config
from src.data import get_loader, load_paths
from src.models import Discriminator, Generator, sample_noise
from src.utils import load_checkpoint, plot_losses, save_checkpoint, save_grid, seed_everything


def parse_args():
    p = argparse.ArgumentParser(description="Train a DCGAN on anime images.")
    p.add_argument("--epochs", type=int, default=config.EPOCHS)
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--max-images", type=int, default=config.MAX_IMAGES)
    p.add_argument("--max-steps", type=int, default=None, help="stop each epoch after N batches (smoke tests)")
    p.add_argument("--num-workers", type=int, default=config.NUM_WORKERS)
    p.add_argument("--resume", default=None, help="checkpoint path to continue from")
    return p.parse_args()


def train(args):
    seed_everything()
    device = config.DEVICE
    paths = load_paths(max_images=args.max_images)
    loader = get_loader(paths, batch_size=args.batch_size, num_workers=args.num_workers)
    print(f"device={device} | images={len(paths)} | batches/epoch={len(loader)}")

    G, D = Generator().to(device), Discriminator().to(device)
    opt_G = torch.optim.Adam(G.parameters(), lr=config.LR, betas=config.BETAS)
    opt_D = torch.optim.Adam(D.parameters(), lr=config.LR, betas=config.BETAS)
    criterion = nn.BCEWithLogitsLoss()

    start_epoch, history = 0, []
    fixed_noise = sample_noise(64, device)  # same z every epoch -> comparable grids
    if args.resume:
        start_epoch, history, fixed_noise = load_checkpoint(args.resume, G, D, opt_G, opt_D, device)
        print(f"Resumed from {args.resume} at epoch {start_epoch}")

    step = history[-1]["step"] + 1 if history else 0
    for epoch in range(start_epoch, args.epochs):
        G.train(); D.train()
        t0 = time.time()
        for i, real in enumerate(loader):
            if args.max_steps and i >= args.max_steps:
                break
            real = real.to(device, non_blocking=True)
            n = real.size(0)
            real_t = torch.full((n, 1), config.REAL_LABEL, device=device)  # smoothed "real"
            fake_t = torch.zeros((n, 1), device=device)
            ones = torch.ones((n, 1), device=device)

            # --- Discriminator: maximise log D(x) + log(1 - D(G(z)))
            fake = G(sample_noise(n, device))
            logits_real = D(real)
            logits_fake = D(fake.detach())
            loss_D = criterion(logits_real, real_t) + criterion(logits_fake, fake_t)
            opt_D.zero_grad(set_to_none=True)
            loss_D.backward()
            opt_D.step()

            # --- Generator: non-saturating loss, maximise log D(G(z))
            loss_G = criterion(D(fake), ones)
            opt_G.zero_grad(set_to_none=True)
            loss_G.backward()
            opt_G.step()

            history.append(dict(
                epoch=epoch + 1, step=step,
                loss_D=loss_D.item(), loss_G=loss_G.item(),
                D_real=torch.sigmoid(logits_real).mean().item(),
                D_fake=torch.sigmoid(logits_fake).mean().item(),
            ))
            step += 1
            if i % 100 == 0:
                h = history[-1]
                print(f"  epoch {epoch + 1} batch {i:4d}/{len(loader)} | loss_D {h['loss_D']:.3f} "
                      f"loss_G {h['loss_G']:.3f} | D(x) {h['D_real']:.2f} D(G(z)) {h['D_fake']:.2f}")

        ep = [h for h in history if h["epoch"] == epoch + 1]
        if ep:
            print(f"epoch {epoch + 1}/{args.epochs} done in {time.time() - t0:.0f}s | "
                  f"loss_D {sum(h['loss_D'] for h in ep) / len(ep):.3f} "
                  f"loss_G {sum(h['loss_G'] for h in ep) / len(ep):.3f}")

        last = epoch + 1 == args.epochs
        if (epoch + 1) % config.SAMPLE_EVERY == 0 or last:
            G.eval()
            with torch.no_grad():
                save_grid(G(fixed_noise), os.path.join(config.SAMPLES_DIR, f"epoch_{epoch + 1:03d}.png"))
            plot_losses(history, os.path.join(config.SAMPLES_DIR, "losses.png"))
        if (epoch + 1) % config.CHECKPOINT_EVERY == 0 or last:
            ckpt = dict(G=G, D=D, opt_G=opt_G, opt_D=opt_D, history=history, fixed_noise=fixed_noise)
            save_checkpoint(os.path.join(config.CHECKPOINT_DIR, f"epoch_{epoch + 1:03d}.pt"), epoch + 1, **ckpt)
            save_checkpoint(os.path.join(config.CHECKPOINT_DIR, "last.pt"), epoch + 1, **ckpt)

    os.makedirs(os.path.dirname(config.GENERATOR_PATH), exist_ok=True)
    torch.save(G.state_dict(), config.GENERATOR_PATH)
    print(f"Saved generator weights to {config.GENERATOR_PATH}")
    return G, D, history


if __name__ == "__main__":
    train(parse_args())
