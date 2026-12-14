"""Build a cleaned image index for training.

Scans every image under DATA_DIR once and writes INDEX_PATH (CSV) with a
`keep` flag and the reason an image was dropped. The rules follow the EDA:
unreadable files, byte-identical duplicates, tiny images, extreme aspect
ratios, near-blank / near-black / near-white frames and (optionally)
grayscale images are removed.

Run from the project root:  python -m src.clean
"""
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

from src import config

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_images(root=config.DATA_DIR):
    return sorted(
        os.path.join(d, f)
        for d, _, files in os.walk(root)
        for f in files
        if os.path.splitext(f)[1].lower() in IMG_EXTS
    )


def image_stats(path):
    try:
        with open(path, "rb") as fh:
            raw = fh.read()
        with Image.open(path) as im:
            w, h = im.size
            arr = np.asarray(im.convert("RGB").resize((64, 64)), dtype=np.float32) / 255
        r, g, b = arr.reshape(-1, 3).mean(0)
        return dict(path=path, w=w, h=h, md5=hashlib.md5(raw).hexdigest(),
                    r=r, g=g, b=b, std=arr.std(), readable=True)
    except Exception:
        return dict(path=path, readable=False)


def build_index(root=config.DATA_DIR, out=config.INDEX_PATH):
    paths = find_images(root)
    if not paths:
        raise FileNotFoundError(f"No images found under '{root}'.")
    print(f"Scanning {len(paths)} images ...")
    with ThreadPoolExecutor(os.cpu_count()) as ex:
        df = pd.DataFrame(ex.map(image_stats, paths, chunksize=256))

    df["title"] = df.path.map(lambda p: os.path.relpath(p, root).split(os.sep)[0])
    brightness = df[["r", "g", "b"]].mean(axis=1)
    aspect = np.maximum(df.w / df.h, df.h / df.w)
    gray = ((df.r - df.g).abs() < config.GRAY_TOLERANCE) & ((df.g - df.b).abs() < config.GRAY_TOLERANCE)

    # Rules are checked in order; an image keeps the first reason that applies.
    rules = [
        ("unreadable", ~df.readable.astype(bool)),
        ("duplicate", df.md5.duplicated(keep="first") & df.readable.astype(bool)),
        ("too_small", df[["w", "h"]].min(axis=1) < config.MIN_SIDE),
        ("extreme_aspect", aspect > config.MAX_ASPECT),
        ("blank", df["std"] < config.MIN_PIXEL_STD),
        ("too_dark", brightness < config.MIN_BRIGHTNESS),
        ("too_bright", brightness > config.MAX_BRIGHTNESS),
    ]
    if config.DROP_GRAYSCALE:
        rules.append(("grayscale", gray))

    df["drop_reason"] = ""
    for name, mask in rules:
        df.loc[mask.fillna(False) & (df.drop_reason == ""), "drop_reason"] = name
    df["keep"] = df.drop_reason == ""

    os.makedirs(os.path.dirname(out), exist_ok=True)
    df[["path", "title", "w", "h", "md5", "keep", "drop_reason"]].to_csv(out, index=False)

    print(df.drop_reason.replace("", "kept").value_counts().to_string())
    print(f"Kept {df.keep.sum()} / {len(df)} images -> {out}")
    return df


if __name__ == "__main__":
    build_index()
