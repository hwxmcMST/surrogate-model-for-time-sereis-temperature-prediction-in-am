import argparse
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

import config
from dataset import WAAMTemperatureSequenceDataset
from model import SequenceAutoEncoder


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if config.DEVICE == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available. Falling back to CPU.")
        return torch.device("cpu")
    return torch.device(config.DEVICE)


def save_reconstruction_preview(
    original: torch.Tensor,
    reconstructed: torch.Tensor,
    epoch: int,
    output_dir,
) -> None:
    frame_ids = [0, 49, 99, 149]
    preview_images = []

    for frame_id in frame_ids:
        preview_images.append(original[0, frame_id].detach().cpu())
        preview_images.append(reconstructed[0, frame_id].detach().cpu())

    save_path = output_dir / f"autoencoder_reconstruction_epoch_{epoch:04d}.png"
    save_image(preview_images, save_path, nrow=2)


def save_loss_curve(loss_history: list[float], output_path) -> None:
    epochs = list(range(1, len(loss_history) + 1))

    plt.figure(figsize=(7, 5))
    plt.plot(epochs, loss_history, linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Training Loss")
    plt.title("Autoencoder Training Loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def train(args: argparse.Namespace) -> None:
    set_seed(config.RANDOM_SEED)
    config.create_output_dirs()

    device = get_device()
    dataset = WAAMTemperatureSequenceDataset(config.DATA_ROOT)
    dataloader = DataLoader(
        dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
    )

    model = SequenceAutoEncoder().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.AUTOENCODER_LR,
        weight_decay=config.WEIGHT_DECAY,
    )

    preview_dir = config.OUTPUT_DIR / "autoencoder_previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    loss_curve_path = config.OUTPUT_DIR / "autoencoder_training_loss.png"

    best_loss = float("inf")
    loss_history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0

        progress_bar = tqdm(
            dataloader,
            desc=f"Autoencoder epoch {epoch:04d}/{args.epochs:04d}",
            leave=False,
        )

        for batch in progress_bar:
            images = batch["images"].to(device)

            optimizer.zero_grad(set_to_none=True)
            reconstructed, latent = model(images)
            loss = criterion(reconstructed, images)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            progress_bar.set_postfix(loss=f"{loss.item():.6f}")

        epoch_loss = running_loss / len(dataset)
        loss_history.append(epoch_loss)

        print(f"Epoch {epoch:04d}/{args.epochs:04d} | loss: {epoch_loss:.8f}")

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "loss": epoch_loss,
                    "latent_dim": config.LATENT_DIM,
                    "image_size": config.IMAGE_SIZE,
                    "num_frames": config.NUM_FRAMES,
                },
                config.AUTOENCODER_CHECKPOINT,
            )

        if epoch == 1 or epoch % args.preview_interval == 0 or epoch == args.epochs:
            model.eval()
            with torch.no_grad():
                first_sample = dataset[0]
                original = first_sample["images"].unsqueeze(0).to(device)
                reconstructed, _ = model(original)
                save_reconstruction_preview(
                    original,
                    reconstructed,
                    epoch,
                    preview_dir,
                )

    save_loss_curve(loss_history, loss_curve_path)

    print(f"Best autoencoder loss: {best_loss:.8f}")
    print(f"Saved best checkpoint to: {config.AUTOENCODER_CHECKPOINT}")
    print(f"Saved training loss curve to: {loss_curve_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the sequence autoencoder for WAAM temperature images."
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=config.AUTOENCODER_EPOCHS,
        help="Number of autoencoder training epochs.",
    )
    parser.add_argument(
        "--preview-interval",
        type=int,
        default=25,
        help="Save reconstruction previews every N epochs.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
