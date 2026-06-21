import torch
from torch import nn

import config


class FrameEncoder(nn.Module):
    """Encode one RGB temperature image into a higher-resolution spatial latent map."""

    def __init__(self, latent_channels: int = 128):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(config.IMAGE_CHANNELS, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.Conv2d(128, latent_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(latent_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.cnn(images)


class FrameDecoder(nn.Module):
    """Decode one higher-resolution spatial latent map into one RGB temperature image."""

    def __init__(self, latent_channels: int = 128):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(latent_channels, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, config.IMAGE_CHANNELS, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, latent_maps: torch.Tensor) -> torch.Tensor:
        return self.cnn(latent_maps)

class SequenceAutoEncoder(nn.Module):
    """Compress and reconstruct each frame using spatial latent maps."""

    def __init__(
        self,
        num_frames: int = config.NUM_FRAMES,
        latent_channels: int = 128,
    ):
        super().__init__()
        self.num_frames = num_frames
        self.latent_channels = latent_channels

        self.frame_encoder = FrameEncoder(latent_channels=latent_channels)
        self.frame_decoder = FrameDecoder(latent_channels=latent_channels)

    def encode(self, image_sequences: torch.Tensor) -> torch.Tensor:
        batch_size, num_frames, channels, height, width = image_sequences.shape

        if num_frames != self.num_frames:
            raise ValueError(
                f"Expected {self.num_frames} frames, but got {num_frames}"
            )

        frames = image_sequences.reshape(
            batch_size * num_frames,
            channels,
            height,
            width,
        )

        latent_maps = self.frame_encoder(frames)

        _, latent_channels, latent_height, latent_width = latent_maps.shape

        latent_sequence = latent_maps.reshape(
            batch_size,
            num_frames,
            latent_channels,
            latent_height,
            latent_width,
        )

        return latent_sequence

    def decode(self, latent_sequence: torch.Tensor) -> torch.Tensor:
        batch_size, num_frames, latent_channels, latent_height, latent_width = (
            latent_sequence.shape
        )

        if num_frames != self.num_frames:
            raise ValueError(
                f"Expected {self.num_frames} latent frames, but got {num_frames}"
            )

        latent_maps = latent_sequence.reshape(
            batch_size * num_frames,
            latent_channels,
            latent_height,
            latent_width,
        )

        frames = self.frame_decoder(latent_maps)

        image_sequences = frames.reshape(
            batch_size,
            self.num_frames,
            config.IMAGE_CHANNELS,
            config.IMAGE_SIZE[0],
            config.IMAGE_SIZE[1],
        )

        return image_sequences

    def forward(self, image_sequences: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        latent_sequence = self.encode(image_sequences)
        reconstructed = self.decode(latent_sequence)

        return reconstructed, latent_sequence


class ParameterToLatent(nn.Module):
    """Map normalized process parameters [current, speed] to a latent sequence."""

    def __init__(
        self,
        num_frames: int = config.NUM_FRAMES,
        latent_dim: int = config.LATENT_DIM,
    ):
        super().__init__()
        self.num_frames = num_frames
        self.latent_dim = latent_dim

        self.network = nn.Sequential(
            nn.Linear(2, 128),
            nn.ReLU(inplace=True),

            nn.Linear(128, 256),
            nn.ReLU(inplace=True),

            nn.Linear(256, 512),
            nn.ReLU(inplace=True),

            nn.Linear(512, num_frames * latent_dim),
        )

    def forward(self, parameters: torch.Tensor) -> torch.Tensor:
        batch_size = parameters.shape[0]

        latent_sequence = self.network(parameters)

        latent_sequence = latent_sequence.view(
            batch_size,
            self.num_frames,
            self.latent_dim,
        )

        return latent_sequence
    
    
class TemperatureSurrogateModel(nn.Module):
    """Generate a full temperature sequence from current and travel speed."""

    def __init__(self, autoencoder: SequenceAutoEncoder):
        super().__init__()

        self.parameter_to_latent = ParameterToLatent(
            num_frames=autoencoder.num_frames,
            latent_dim=autoencoder.latent_dim,
        )

        self.decoder = autoencoder.decode

    def forward(self, parameters: torch.Tensor) -> torch.Tensor:
        latent_sequence = self.parameter_to_latent(parameters)
        image_sequences = self.decoder(latent_sequence)

        return image_sequences




if __name__ == "__main__":
    batch_size = 1

    dummy_images = torch.randn(
        batch_size,
        config.NUM_FRAMES,
        config.IMAGE_CHANNELS,
        config.IMAGE_SIZE[0],
        config.IMAGE_SIZE[1],
    )

    autoencoder = SequenceAutoEncoder()

    reconstructed_images, latent = autoencoder(dummy_images)

    print(f"Input images: {tuple(dummy_images.shape)}")
    print(f"Latent: {tuple(latent.shape)}")
    print(f"Reconstructed images: {tuple(reconstructed_images.shape)}")