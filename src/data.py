"""Dataset and DataLoader for the cleaned anime images."""
import os

import pandas as pd
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from src import config


def get_transform(train=True):
    # Resize the short side to 64 then center-crop: keeps aspect ratio instead of
    # squashing (most images are 300x168 or similar). Normalize to [-1, 1] to
    # match the generator's Tanh output.
    steps = [T.Resize(config.IMAGE_SIZE), T.CenterCrop(config.IMAGE_SIZE)]
    if train and config.HFLIP:
        steps.append(T.RandomHorizontalFlip())
    steps += [T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)]
    return T.Compose(steps)


def load_paths(index_path=config.INDEX_PATH, titles=config.TITLES, max_images=config.MAX_IMAGES):
    if not os.path.exists(index_path):
        raise FileNotFoundError(f"'{index_path}' not found. Run `python -m src.clean` first.")
    df = pd.read_csv(index_path)
    df = df[df.keep]
    if titles:
        df = df[df.title.isin(titles)]
    if max_images and len(df) > max_images:
        df = df.sample(max_images, random_state=config.SEED)
    if df.empty:
        raise ValueError("No images left after filtering; check TITLES / MAX_IMAGES.")
    return df.path.tolist()


class AnimeImages(Dataset):
    def __init__(self, paths, transform=None):
        self.paths = paths
        self.transform = transform or get_transform()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        with Image.open(self.paths[idx]) as im:
            return self.transform(im.convert("RGB"))


def get_loader(paths=None, batch_size=config.BATCH_SIZE, num_workers=config.NUM_WORKERS):
    dataset = AnimeImages(paths if paths is not None else load_paths())
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        pin_memory=config.DEVICE.type == "cuda",
    )
