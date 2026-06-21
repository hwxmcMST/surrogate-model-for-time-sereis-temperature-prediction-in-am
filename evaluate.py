import argparse
from pathlib import Path

import torch
from torch import nn
from torchvision.utils import save_image

import config
from dataset import WAAMTemperatureSequenceDataset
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


def find_case_index(
    dataset: WAAMTemperatureSequenceDataset,
    current: float,
    speed: float,
) -> int:
    for index, sample in enumerate(dataset.samples):
        if sample["current_a"] == int(current) and sample["speed_mms"] == int(speed):
            return index

    raise ValueError(
        f"Could not find case Temp_{int(current)}A_{int(speed)}mms in dataset."
    )


def save_case_preview(
    original: torch.Tensor,
    predicted: torch.Tensor,
    output_path: Path,
) -> None:
    frame_ids = [0, 49, 99, 149]
    preview_images = []

    for frame_id in frame_ids:
        preview_images.append(original[0, frame_id].detach().cpu())
        preview_images.append(predicted[0, frame_id].detach().cpu())

    save_image(preview_images, output_path, nrow=2)


def save_full_sequence(
    predicted: torch.Tensor,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    predicted = predicted.squeeze(0).detach().cpu()

    for frame_index in range(predicted.shape[0]):
        save_path = output_dir / f"predicted_{frame_index + 1:05d}.png"
        save_image(predicted[frame_index], save_path)


def evaluate(args: argparse.Namespace) -> None:
    config.create_output_dirs()

    device = get_device()

    dataset = WAAMTemperatureSequenceDataset(config.DATA_ROOT)

    case_index = find_case_index(
        dataset,
        current=args.current,
        speed=args.speed,
    )

    sample = dataset[case_index]

    images = sample["images"].unsqueeze(0).to(device)
    parameters = sample["parameters"].unsqueeze(0).to(device)
    folder_name = sample["folder_name"]

    autoencoder = load_autoencoder(device)
    surrogate = load_surrogate(device)

    mse_criterion = nn.MSELoss()
    mae_criterion = nn.L1Loss()

    with torch.no_grad():
        predicted_latent = surrogate(parameters)
        predicted_images = autoencoder.decode(predicted_latent)

        mse = mse_criterion(predicted_images, images).item()
        mae = mae_criterion(predicted_images, images).item()

    output_dir = config.OUTPUT_DIR / "surrogate_evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    preview_path = output_dir / f"{folder_name}_preview.png"

    save_case_preview(
        original=images,
        predicted=predicted_images,
        output_path=preview_path,
    )

    sequence_dir = output_dir / folder_name / "predicted_sequence"

    save_full_sequence(
        predicted=predicted_images,
        output_dir=sequence_dir,
    )

    print(f"Case: {folder_name}")
    print(f"Predicted image sequence shape: {tuple(predicted_images.shape)}")
    print(f"MSE: {mse:.8f}")
    print(f"MAE: {mae:.8f}")
    print(f"Saved preview to: {preview_path}")
    print(f"Saved full predicted sequence to: {sequence_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate surrogate model on one selected known case."
    )

    parser.add_argument(
        "--current",
        type=float,
        required=True,
        help="Arc current in A, e.g. 180.",
    )

    parser.add_argument(
        "--speed",
        type=float,
        required=True,
        help="Travel speed in mm/s, e.g. 7.",
    )

    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())