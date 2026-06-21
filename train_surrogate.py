import argparse
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from dataset import WAAMTemperatureSequenceDataset
from model import SequenceAutoEncoder

class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
        )

        self.activation = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.block(x))

class SpatialLatentSurrogate(nn.Module):
    """Map normalized process parameters to ordered spatial latent sequence."""

    def __init__(
        self,
        num_frames: int = config.NUM_FRAMES,
        latent_channels: int = 128,
        latent_height: int = 64,
        latent_width: int = 64,
        hidden_dim: int = 512,
        seed_channels: int = 256,
        seed_size: int = 16,
    ):
        super().__init__()

        self.num_frames = num_frames
        self.latent_channels = latent_channels
        self.latent_height = latent_height
        self.latent_width = latent_width
        self.hidden_dim = hidden_dim
        self.seed_channels = seed_channels
        self.seed_size = seed_size

        self.condition_encoder = nn.Sequential(
            nn.Linear(2, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, hidden_dim),
            nn.ReLU(inplace=True),
        )

        self.frame_embedding = nn.Parameter(
            torch.randn(num_frames, hidden_dim) * 0.02
        )

        self.seed_projection = nn.Sequential(
            nn.Linear(hidden_dim, seed_channels * seed_size * seed_size),
            nn.ReLU(inplace=True),
        )

        self.generator = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(seed_channels, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            ResidualBlock(256),
            ResidualBlock(256),

            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(256, latent_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(latent_channels),
            nn.ReLU(inplace=True),
            ResidualBlock(latent_channels),
            ResidualBlock(latent_channels),
            ResidualBlock(latent_channels),
        )

    def forward(self, parameters: torch.Tensor) -> torch.Tensor:
        batch_size = parameters.shape[0]

        condition = self.condition_encoder(parameters)

        frame_context = condition.unsqueeze(1) + self.frame_embedding.unsqueeze(0)

        frame_context = frame_context.reshape(
            batch_size * self.num_frames,
            self.hidden_dim,
        )

        seed = self.seed_projection(frame_context)

        seed = seed.reshape(
            batch_size * self.num_frames,
            self.seed_channels,
            self.seed_size,
            self.seed_size,
        )

        latent_maps = self.generator(seed)

        latent_sequence = latent_maps.reshape(
            batch_size,
            self.num_frames,
            self.latent_channels,
            self.latent_height,
            self.latent_width,
        )

        return latent_sequence
    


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


def image_gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_dx = pred[..., :, 1:] - pred[..., :, :-1]
    target_dx = target[..., :, 1:] - target[..., :, :-1]

    pred_dy = pred[..., 1:, :] - pred[..., :-1, :]
    target_dy = target[..., 1:, :] - target[..., :-1, :]

    loss_x = torch.mean(torch.abs(pred_dx - target_dx))
    loss_y = torch.mean(torch.abs(pred_dy - target_dy))

    return loss_x + loss_y


def save_loss_curve(loss_history: list[float], output_path) -> None:
    epochs = list(range(1, len(loss_history) + 1))

    plt.figure(figsize=(7, 5))
    plt.plot(epochs, loss_history, linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Training Loss")
    plt.title("Surrogate Training Loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def load_autoencoder(device: torch.device) -> SequenceAutoEncoder:
    autoencoder = SequenceAutoEncoder().to(device)

    checkpoint = torch.load(
        config.AUTOENCODER_CHECKPOINT,
        map_location=device,
    )

    autoencoder.load_state_dict(checkpoint["model_state_dict"])
    autoencoder.eval()

    for parameter in autoencoder.parameters():
        parameter.requires_grad = False

    return autoencoder


def infer_latent_shape(
    autoencoder: SequenceAutoEncoder,
    dataset: WAAMTemperatureSequenceDataset,
    device: torch.device,
) -> tuple[int, int, int]:
    sample = dataset[0]
    images = sample["images"].unsqueeze(0).to(device)

    with torch.no_grad():
        latent_sequence = autoencoder.encode(images)

    _, _, latent_channels, latent_height, latent_width = latent_sequence.shape

    return latent_channels, latent_height, latent_width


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

    autoencoder = load_autoencoder(device)

    latent_channels, latent_height, latent_width = infer_latent_shape(
        autoencoder,
        dataset,
        device,
    )

    print(
        "Target latent shape: "
        f"[{config.NUM_FRAMES}, {latent_channels}, {latent_height}, {latent_width}]"
    )

    surrogate = SpatialLatentSurrogate(
        num_frames=config.NUM_FRAMES,
        latent_channels=latent_channels,
        latent_height=latent_height,
        latent_width=latent_width,
    ).to(device)

    mse_criterion = nn.MSELoss()
    l1_criterion = nn.L1Loss()

    optimizer = torch.optim.AdamW(
        surrogate.parameters(),
        lr=config.SURROGATE_LR,
        weight_decay=config.WEIGHT_DECAY,
    )

    loss_curve_path = config.OUTPUT_DIR / "surrogate_training_loss.png"

    best_loss = float("inf")
    loss_history = []

    for epoch in range(1, args.epochs + 1):
        surrogate.train()

        running_loss = 0.0
        running_latent_loss = 0.0
        running_image_mse_loss = 0.0
        running_image_l1_loss = 0.0
        running_edge_loss = 0.0

        progress_bar = tqdm(
            dataloader,
            desc=f"Surrogate epoch {epoch:04d}/{args.epochs:04d}",
            leave=False,
        )

        for batch in progress_bar:
            images = batch["images"].to(device)
            parameters = batch["parameters"].to(device)

            with torch.no_grad():
                target_latent = autoencoder.encode(images)

            optimizer.zero_grad(set_to_none=True)

            predicted_latent = surrogate(parameters)
            predicted_images = autoencoder.decode(predicted_latent)

            latent_loss = mse_criterion(predicted_latent, target_latent)
            #image_mse_loss = mse_criterion(predicted_images, images)  + args.image_mse_weight * image_mse_loss
            image_l1_loss = l1_criterion(predicted_images, images)
            edge_loss = image_gradient_loss(predicted_images, images)

            loss = (
                  args.latent_weight * latent_loss
                + args.image_l1_weight * image_l1_loss
                + args.edge_weight * edge_loss
            )

            loss.backward()
            optimizer.step()

            batch_size = images.size(0)

            running_loss += loss.item() * batch_size
            running_latent_loss += latent_loss.item() * batch_size
            #running_image_mse_loss += image_mse_loss.item() * batch_size
            running_image_l1_loss += image_l1_loss.item() * batch_size
            running_edge_loss += edge_loss.item() * batch_size

            progress_bar.set_postfix(
                loss=f"{loss.item():.6f}",
                latent=f"{latent_loss.item():.6f}",
                #img_mse=f"{image_mse_loss.item():.6f}",
                img_l1=f"{image_l1_loss.item():.6f}",
                edge=f"{edge_loss.item():.6f}",
            )

        epoch_loss = running_loss / len(dataset)
        epoch_latent_loss = running_latent_loss / len(dataset)
        epoch_image_mse_loss = running_image_mse_loss / len(dataset)
        epoch_image_l1_loss = running_image_l1_loss / len(dataset)
        epoch_edge_loss = running_edge_loss / len(dataset)

        latent_contribution = args.latent_weight * epoch_latent_loss
        image_mse_contribution = args.image_mse_weight * epoch_image_mse_loss
        image_l1_contribution = args.image_l1_weight * epoch_image_l1_loss
        edge_contribution = args.edge_weight * epoch_edge_loss

        loss_history.append(epoch_loss)

        print(
            f"Epoch {epoch:04d}/{args.epochs:04d} | "
            f"loss: {epoch_loss:.8f} | "
            f"latent: {epoch_latent_loss:.8f} | "
            f"img_mse: {epoch_image_mse_loss:.8f} | "
            f"img_l1: {epoch_image_l1_loss:.8f} | "
            f"edge: {epoch_edge_loss:.8f}"
        )

        print(
            "Weighted contributions | "
            f"latent: {latent_contribution:.8f} | "
            f"img_mse: {image_mse_contribution:.8f} | "
            f"img_l1: {image_l1_contribution:.8f} | "
            f"edge: {edge_contribution:.8f}"
        )

        if epoch_loss < best_loss:
            best_loss = epoch_loss

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": surrogate.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "loss": epoch_loss,
                    "latent_channels": latent_channels,
                    "latent_height": latent_height,
                    "latent_width": latent_width,
                    "num_frames": config.NUM_FRAMES,
                    "latent_weight": args.latent_weight,
                    "image_mse_weight": args.image_mse_weight,
                    "image_l1_weight": args.image_l1_weight,
                    "edge_weight": args.edge_weight,
                },
                config.SURROGATE_CHECKPOINT,
            )

    save_loss_curve(loss_history, loss_curve_path)

    print(f"Best surrogate loss: {best_loss:.8f}")
    print(f"Saved best checkpoint to: {config.SURROGATE_CHECKPOINT}")
    print(f"Saved training loss curve to: {loss_curve_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train parameter-to-spatial-latent surrogate model."
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=config.SURROGATE_EPOCHS,
        help="Number of surrogate training epochs.",
    )

    parser.add_argument(
        "--latent-weight",
        type=float,
        default=1.0,
        help="Weight for latent-space MSE loss.",
    )

    parser.add_argument(
        "--image-mse-weight",
        type=float,
        default=10.0,
        help="Weight for image-space MSE loss.",
    )

    parser.add_argument(
        "--image-l1-weight",
        type=float,
        default=2.0,
        help="Weight for image-space L1 loss.",
    )

    parser.add_argument(
        "--edge-weight",
        type=float,
        default=0.2,
        help="Weight for image gradient edge loss.",
    )

    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())