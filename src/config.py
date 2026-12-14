"""Central configuration: paths, data filters, hyperparameters and device."""
import torch

# ---------------------------------------------------------------- paths
DATA_DIR = "data/anime_images"           # one sub-folder per anime title
ARTIFACTS_DIR = "artifacts"
INDEX_PATH = f"{ARTIFACTS_DIR}/clean_index.csv"   # written by `python -m src.clean`
CHECKPOINT_DIR = f"{ARTIFACTS_DIR}/checkpoints"
GENERATOR_PATH = f"{ARTIFACTS_DIR}/generator.pt"  # final generator weights
SAMPLES_DIR = "outputs"

# ---------------------------------------------------------------- cleaning
# Thresholds come from the EDA in explore.ipynb (stats on a 64x64 RGB downsample,
# pixel values in [0, 1]).
MIN_SIDE = 64              # drop images whose shortest side would need upscaling
MAX_ASPECT = 2.5           # drop extreme panoramas/strips (w/h or h/w above this)
MIN_PIXEL_STD = 0.05       # near-blank images
MIN_BRIGHTNESS = 0.08      # near-black images
MAX_BRIGHTNESS = 0.92      # near-white images (mostly logos / text)
DROP_GRAYSCALE = True      # manga panels and B/W frames
GRAY_TOLERANCE = 0.01      # |r-g| and |g-b| channel-mean gap counted as grayscale

# ---------------------------------------------------------------- data
IMAGE_SIZE = 64
BATCH_SIZE = 128
NUM_WORKERS = 4
HFLIP = True               # random horizontal flip augmentation
TITLES = None              # e.g. ["Naruto", "Bleach"] to train on specific titles
MAX_IMAGES = None          # cap dataset size for quick runs

# ---------------------------------------------------------------- model
LATENT_DIM = 100
G_FEATURES = 64            # base width of the generator
D_FEATURES = 64            # base width of the discriminator

# ---------------------------------------------------------------- training
EPOCHS = 50
LR = 2e-4
BETAS = (0.5, 0.999)
REAL_LABEL = 0.9           # one-sided label smoothing (1.0 disables it)
SEED = 42
SAMPLE_EVERY = 1           # save a sample grid every N epochs
CHECKPOINT_EVERY = 5       # save a resumable checkpoint every N epochs


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


DEVICE = get_device()
