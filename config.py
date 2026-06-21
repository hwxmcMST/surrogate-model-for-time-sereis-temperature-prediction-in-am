from pathlib import Path


# Dataset paths
DATA_ROOT = Path("/root/autodl-tmp/Training images")

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
PREDICTION_DIR = OUTPUT_DIR / "predictions"


# Dataset definition
ARC_CURRENTS = [100, 120, 150, 180, 200, 230]
TRAVEL_SPEEDS = [3, 7, 12]
NUM_FRAMES = 150
IMAGE_EXTENSION = ".png"

# File names may have an inconsistent prefix, so sorting should use the
# numeric frame index at the end of the name, for example 00001 to 00150.
FRAME_INDEX_DIGITS = 5


# Image preprocessing
ORIGINAL_IMAGE_SIZE = (650, 700)  # height, width
IMAGE_SIZE = (256, 256)  # height, width used for training
IMAGE_CHANNELS = 3
NORMALIZE_IMAGES = True


# Process-parameter normalization
CURRENT_MIN = 100.0
CURRENT_MAX = 250.0
SPEED_MIN = 3.0
SPEED_MAX = 15.0


# Training settings
RANDOM_SEED = 42
DEVICE = "cuda"  # use "cpu" if CUDA is not available

BATCH_SIZE = 1
NUM_WORKERS = 0

AUTOENCODER_EPOCHS = 100
SURROGATE_EPOCHS = 200

AUTOENCODER_LR = 1e-4
SURROGATE_LR = 1e-4
WEIGHT_DECAY = 1e-6


# Latent-space settings
LATENT_DIM =  512


# Checkpoint file names
AUTOENCODER_CHECKPOINT = CHECKPOINT_DIR / "sequence_autoencoder.pt"
SURROGATE_CHECKPOINT = CHECKPOINT_DIR / "parameter_surrogate.pt"


def create_output_dirs() -> None:
    """Create project output folders if they do not already exist."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTION_DIR.mkdir(parents=True, exist_ok=True)


def normalize_current(current_a: float) -> float:
    return (current_a - CURRENT_MIN) / (CURRENT_MAX - CURRENT_MIN)


def normalize_speed(speed_mms: float) -> float:
    return (speed_mms - SPEED_MIN) / (SPEED_MAX - SPEED_MIN)


def denormalize_current(value: float) -> float:
    return value * (CURRENT_MAX - CURRENT_MIN) + CURRENT_MIN


def denormalize_speed(value: float) -> float:
    return value * (SPEED_MAX - SPEED_MIN) + SPEED_MIN