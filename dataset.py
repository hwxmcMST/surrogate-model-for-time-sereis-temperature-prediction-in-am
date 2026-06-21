import re
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

import config


FOLDER_PATTERN = re.compile(r"Temp_(\d+)A_(\d+)mms")
FRAME_PATTERN = re.compile(r"(\d{5})(?=\.[^.]+$)")


def parse_folder_name(folder_name: str) -> tuple[int, int]:
    match = FOLDER_PATTERN.fullmatch(folder_name)
    if match is None:
        raise ValueError(
            f"Folder name '{folder_name}' does not match Temp_<current>A_<speed>mms"
        )

    current_a = int(match.group(1))
    speed_mms = int(match.group(2))
    return current_a, speed_mms


def get_frame_index(image_path: Path) -> int:
    match = FRAME_PATTERN.search(image_path.name)
    if match is None:
        raise ValueError(f"Could not find a 5-digit frame index in '{image_path.name}'")
    return int(match.group(1))


def find_sequence_folders(data_root: Path) -> list[Path]:
    if not data_root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {data_root}")

    folders = [
        path
        for path in data_root.iterdir()
        if path.is_dir() and FOLDER_PATTERN.fullmatch(path.name)
    ]
    return sorted(folders, key=lambda path: parse_folder_name(path.name))


def find_sequence_images(folder: Path) -> list[Path]:
    images = sorted(
        folder.glob(f"*{config.IMAGE_EXTENSION}"),
        key=get_frame_index,
    )

    if len(images) != config.NUM_FRAMES:
        raise ValueError(
            f"Expected {config.NUM_FRAMES} images in {folder}, found {len(images)}"
        )

    frame_indices = [get_frame_index(path) for path in images]
    expected_indices = list(range(1, config.NUM_FRAMES + 1))
    if frame_indices != expected_indices:
        raise ValueError(
            f"Frame indices in {folder} are not continuous from "
            f"00001 to {config.NUM_FRAMES:05d}"
        )

    return images


class WAAMTemperatureSequenceDataset(Dataset):
    """Dataset where each sample is one full 150-frame simulation sequence."""

    def __init__(self, data_root: Path | str = config.DATA_ROOT):
        self.data_root = Path(data_root)
        self.sequence_folders = find_sequence_folders(self.data_root)

        if not self.sequence_folders:
            raise ValueError(f"No valid sequence folders found under {self.data_root}")

        self.samples = []
        for folder in self.sequence_folders:
            current_a, speed_mms = parse_folder_name(folder.name)
            image_paths = find_sequence_images(folder)
            self.samples.append(
                {
                    "folder": folder,
                    "current_a": current_a,
                    "speed_mms": speed_mms,
                    "image_paths": image_paths,
                }
            )

        self.image_transform = transforms.Compose(
            [
                transforms.Resize(config.IMAGE_SIZE),
                transforms.ToTensor(),
            ]
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        sample = self.samples[index]

        frames = []
        for image_path in sample["image_paths"]:
            image = Image.open(image_path).convert("RGB")
            frames.append(self.image_transform(image))

        image_sequence = torch.stack(frames, dim=0)

        current_norm = config.normalize_current(float(sample["current_a"]))
        speed_norm = config.normalize_speed(float(sample["speed_mms"]))
        parameters = torch.tensor([current_norm, speed_norm], dtype=torch.float32)

        return {
            "parameters": parameters,
            "images": image_sequence,
            "current_a": torch.tensor(sample["current_a"], dtype=torch.float32),
            "speed_mms": torch.tensor(sample["speed_mms"], dtype=torch.float32),
            "folder_name": sample["folder"].name,
        }


if __name__ == "__main__":
    dataset = WAAMTemperatureSequenceDataset()
    print(f"Number of sequences: {len(dataset)}")

    first_sample = dataset[0]
    print(f"First folder: {first_sample['folder_name']}")
    print(f"Parameters: {first_sample['parameters'].tolist()}")
    print(f"Image sequence shape: {tuple(first_sample['images'].shape)}")