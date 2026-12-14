# DCGAN Anime Image Generator

A Deep Convolutional GAN in PyTorch that generates 64×64 anime images. The generator
upsamples a 100-d noise vector with transposed convolutions (1→4→8→16→32→64). The
discriminator is a strided-conv classifier.

## Generated samples

Every image below was produced by the generator from random noise; none are from the
training data. Trained for 50 epochs on 72k anime images on an Apple M5 MacBook in 2 h 54 min.

<p align="center">
  <img src="docs/results/samples_large.png" alt="Generated anime images, upscaled 4x" width="100%">
</p>

<p align="center">
  <img src="docs/results/generated.png" alt="64 generated anime images" width="49%">
  <img src="docs/results/interpolation.png" alt="Latent space interpolation" width="49%">
</p>
<p align="center"><em>Left: 64 random samples. Right: smooth interpolation between random points in latent space.</em></p>

<p align="center">
  <img src="docs/results/progression.png" alt="Same noise decoded at epochs 5 to 50" width="60%">
</p>
<p align="center"><em>The same 8 noise vectors at epochs 5, 10, …, 50 (top to bottom): from checkerboard noise to characters.</em></p>

## Setup

```bash
conda activate anime-image-generator
pip install -r requirements.txt
```

## Dataset

The data is **not included in this repository**. Download it from Kaggle:

| Dataset | Used for | Link |
|---|---|---|
| **Anime Images Dataset** by Banana_Leopard (diraizel): 231 anime, ~380 images each, CC0 | Training images (`anime_images/`) plus the image URL lists, scraped MAL ranking and title lists | [kaggle.com/datasets/diraizel/anime-images-dataset](https://www.kaggle.com/datasets/diraizel/anime-images-dataset) |
| **MyAnimeList Dataset** by Matěj Račinský (azathoth42) | Source of the `kaggle_anime_list/` metadata (`AnimeList.csv`, `anime_cleaned.csv`, `anime_filtered.csv`), EDA only | [kaggle.com/datasets/azathoth42/myanimelist](https://www.kaggle.com/datasets/azathoth42/myanimelist) |

Only `anime_images/` is needed for training. The other folders are used in `explore.ipynb`.

Download and unzip it into `data/`:

```bash
# with the Kaggle CLI (pip install kaggle; API token in ~/.kaggle/kaggle.json)
kaggle datasets download -d diraizel/anime-images-dataset -p data --unzip
```

or download the zip from the Kaggle page and extract it. The expected layout is:

```
data/
├── anime_images/<anime title>/<title>_NNN.jpg   # training images
├── anime_img_urls/<anime title>.csv
├── kaggle_anime_list/
├── scraped_anime_list/
└── top_anime_list/UsableAnimeList.xlsx
```

If the zip extracts into a nested folder, move its contents up so that `data/anime_images/` exists,
or change `DATA_DIR` in `src/config.py`.

## Pretrained model

`artifacts/generator.pt` (14 MB) holds the trained generator weights from the run described below.
Use it to generate images without training:

```bash
python -m src.generate --seed 0
```

## Usage

Run every command from the project root.

```bash
python -m src.clean                          # scan images, write artifacts/clean_index.csv (~20s)
python -m src.train                          # full training (50 epochs, ~3.5 min/epoch on Apple M-series MPS)
python -m src.train --epochs 1 --max-images 2000     # quick smoke test
python -m src.train --resume artifacts/checkpoints/last.pt --epochs 80   # continue training
python -m src.generate --n 64 --seed 0       # outputs/generated.png
python -m src.generate --interpolate         # outputs/interpolation.png (latent walk)
```

During training, `outputs/` receives a sample grid per epoch (generated from the same
fixed noise, so the epochs can be compared) and `losses.png`. A resumable checkpoint
is written to `artifacts/checkpoints/` every 5 epochs.

## Project layout

| File | Purpose |
|---|---|
| `src/config.py` | Paths, cleaning thresholds, hyperparameters, device (CUDA → MPS → CPU) |
| `src/clean.py` | Removes duplicates and bad images and writes the training index |
| `src/data.py` | Dataset, transforms (resize short side → center-crop 64 → flip → [-1, 1]), DataLoader |
| `src/models.py` | `Generator` (ConvTranspose2d) and `Discriminator` |
| `src/train.py` | Training loop, sample grids, checkpoints |
| `src/generate.py` | Samples and latent interpolations from saved weights |
| `explore.ipynb` | EDA of everything in `data/` |

## Data cleaning

The rules come from the EDA. Thresholds live in `src/config.py`.

| Dropped | Count | Reason |
|---|---|---|
| grayscale | 5,603 | manga panels / B&W frames (set `DROP_GRAYSCALE = False` to keep them) |
| duplicate | 2,597 | byte-identical files, often across titles |
| too_bright | 1,253 | mostly logos or text on white |
| extreme_aspect | 902 | w/h or h/w > 2.5, so cropping keeps too little of the image |
| too_dark / blank / too_small | 347 | near-black, near-uniform, shortest side < 64px |
| **kept** | **72,273** | of 82,975 |

## Training details

- Adam with lr 2e-4 and betas (0.5, 0.999), batch size 128, DCGAN weight init N(0, 0.02).
- `BCEWithLogitsLoss` on raw discriminator logits, for numerical stability.
- Non-saturating generator loss, plus one-sided label smoothing (real label = 0.9).
- Random horizontal flips.

The dataset is full anime scenes rather than aligned faces, so a 64×64 DCGAN learns
colour palettes, composition and rough characters rather than crisp faces. For sharper
results, train on a few visually consistent titles with `TITLES = [...]` in `src/config.py`.

## Results — baseline run (DCGAN, 50 epochs)

| Setting | Value |
|---|---|
| Hardware | Apple M5 MacBook, PyTorch MPS backend |
| Data | 72,273 cleaned images (of 82,975), 64×64, batch 128 → 564 batches/epoch |
| Training | 50 epochs / 28,200 steps, ~3.5 min/epoch, **2 h 54 min** total |
| Settings | Defaults in `src/config.py` (BCE-with-logits, real label 0.9, Adam 2e-4) |

### Samples

Random samples from the final generator (`python -m src.generate --seed 0`):

![Generated samples](docs/results/generated.png)

The same fixed noise at epochs 5, 30 and 50:

| Epoch 5 | Epoch 30 | Epoch 50 |
|---|---|---|
| ![Epoch 5](docs/results/epoch_005.png) | ![Epoch 30](docs/results/epoch_030.png) | ![Epoch 50](docs/results/epoch_050.png) |

Latent-space interpolation. Each row walks linearly between two random noise vectors:

![Interpolation](docs/results/interpolation.png)

### More samples

Random samples from the final generator at different seeds, upscaled 2× (nearest-neighbour)
for visibility:

| Seed 7 |
|---|
| ![Seed 7](docs/results/samples_seed7.png) |

| Seed 21 |
|---|
| ![Seed 21](docs/results/samples_seed21.png) |

| Seed 42 |
|---|
| ![Seed 42](docs/results/samples_seed42.png) |

Single samples upscaled 4× (seed 100), showing the level of detail at 64×64:

![Large samples](docs/results/samples_large.png)

### Progression across training

The same 8 noise vectors (columns) decoded by the checkpoints of epochs 5, 10, 15, …, 50
(rows, top to bottom). Epoch 5 still shows the transposed-conv checkerboard texture. By epoch
20–25 the samples have settled into stable compositions, and later epochs mainly add detail
(the face in the last column, for example):

![Progression](docs/results/progression.png)

### Training curves

![Losses](docs/results/losses.png)

| Epoch | D(x) real | D(G(z)) fake | loss_D | loss_G |
|---|---|---|---|---|
| 1 | 0.72 | 0.18 | 0.82 | 4.82 |
| 5 | 0.70 | 0.19 | 0.81 | 3.35 |
| 10 | 0.72 | 0.17 | 0.77 | 3.18 |
| 20 | 0.73 | 0.17 | 0.74 | **2.80** |
| 30 | 0.77 | 0.13 | 0.64 | 3.14 |
| 40 | 0.80 | 0.10 | 0.57 | 3.40 |
| 50 | 0.80 | 0.10 | 0.59 | 3.46 |

D(x) and D(G(z)) are the discriminator's mean probability of "real" for real and generated
images (epoch averages).

### Observations

- **What it learned:** by about epoch 25 the samples show recognisable anime features: faces,
  eyes, hair in varied colours, character outlines, and indoor and outdoor scenes. Samples are
  varied within each grid, so there was no mode collapse. The interpolations are smooth, so the
  generator learned a continuous latent space rather than memorising images.
- **Early artifacts:** epochs 3–8 showed a tiled dark-blob / checkerboard texture from the
  transposed convolutions. It mostly faded by about epoch 20; streaky textures remain in some samples.
- **Discriminator dominance:** up to epoch 20 the balance was steady (D(x) ≈ 0.72, D(G(z)) ≈ 0.17)
  and the generator loss fell to its minimum of 2.80. After that the discriminator pulled ahead
  (D(G(z)) → 0.10, generator loss → 3.46), with periodic instability spikes in the loss curve.
- **Diminishing returns:** epoch 50 is sharper but noisier than epoch 30, which is smoother but
  blurrier. The last 20 epochs added little.
- **Limits:** at 64×64, with full scenes from 231 different shows, faces and bodies are often
  distorted and some samples remain abstract.

### Next steps

1. Stabilise the discriminator: **spectral normalisation + hinge loss**, keeping the transposed-conv generator.
2. Alternatively, a lower discriminator learning rate (1e-4) or two generator steps per discriminator step.
3. Train on a few visually consistent titles (`TITLES`) or on face crops for sharper characters.

All per-epoch grids are in `outputs/`. Checkpoints for every 5th epoch are in `artifacts/checkpoints/`;
sample from any of them with
`python -m src.generate --weights artifacts/checkpoints/epoch_030.pt`.

## Reading training progress

- `D(x)` drifting towards 1 while `D(G(z))` sits near 0 for many epochs means the
  discriminator is winning. Try a lower discriminator learning rate or stronger smoothing.
- Sample grids that look the same across different noise vectors indicate mode collapse.
  Resume from an earlier checkpoint.
