import argparse
from pathlib import Path

import torch
from torchvision.utils import save_image
from tqdm import tqdm

import config
from model import SequenceAutoEncoder
from train_surrogate import SpatialLatentSurrogate


def get_device() -> torch.device:
    if config.DEVICE == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available. Falling back to CPU.")
        return torch.device("cpu")

    return torch.device(config.DEVICE)


def load_autoencoder(device: torch.device) -> SequenceAutoEncoder:
    autoencoder = SequenceAutoEncoder().to(device)

    checkpoint = torch.load(
        config.AUTOENCODER_CHECKPOINT,
        map_location=device,
    )

    autoencoder.load_state_dict(checkpoint["model_state_dict"])
    autoencoder.eval()

    return autoencoder


def load_surrogate(device: torch.device) -> SpatialLatentSurrogate:
    checkpoint = torch.load(
        config.SURROGATE_CHECKPOINT,
        map_location=device,
    )

    surrogate = SpatialLatentSurrogate(
        num_frames=checkpoint["num_frames"],
        latent_channels=checkpoint["latent_channels"],
        latent_height=checkpoint["latent_height"],
        latent_width=checkpoint["latent_width"],
    ).to(device)

    surrogate.load_state_dict(checkpoint["model_state_dict"])
    surrogate.eval()

    return surrogate


def make_parameter_tensor(
    current_a: float,
    speed_mms: float,
    device: torch.device,
) -> torch.Tensor:
    current_norm = config.normalize_current(current_a)
    speed_norm = config.normalize_speed(speed_mms)

    parameters = torch.tensor(
        [[current_norm, speed_norm]],
        dtype=torch.float32,
        device=device,
    )

    return parameters


def save_predicted_sequence(
    image_sequence: torch.Tensor,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    image_sequence = image_sequence.squeeze(0).detach().cpu()

    for frame_index in tqdm(
        range(image_sequence.shape[0]),
        desc="Saving predicted frames",
    ):
        save_path = output_dir / f"predicted_{frame_index + 1:05d}.png"
        save_image(image_sequence[frame_index], save_path)


def predict(args: argparse.Namespace) -> None:
    config.create_output_dirs()

    device = get_device()

    autoencoder = load_autoencoder(device)
    surrogate = load_surrogate(device)

    parameters = make_parameter_tensor(
        current_a=args.current,
        speed_mms=args.speed,
        device=device,
    )

    with torch.no_grad():
        latent_sequence = surrogate(parameters)
        predicted_images = autoencoder.decode(latent_sequence)

    output_dir = (
        config.PREDICTION_DIR
        / f"Temp_{int(args.current)}A_{str(args.speed).replace('.', 'p')}mms"
    )

    save_predicted_sequence(
        predicted_images,
        output_dir,
    )

    print(f"Saved predicted sequence to: {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict temperature image sequence from process parameters."
    )

    parser.add_argument(
        "--current",
        type=float,
        required=True,
        help="Arc current in A, e.g. 170.",
    )

    parser.add_argument(
        "--speed",
        type=float,
        required=True,
        help="Travel speed in mm/s, e.g. 10.",
    )

    return parser.parse_args()


if __name__ == "__main__":
    predict(parse_args())