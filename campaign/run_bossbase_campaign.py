"""Frozen image-input helpers imported by the ARCIS campaign.

Function bodies are copied from the original pinned base revision.
"""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from narcis.attacks import attack_suite
from narcis.model import RobustImageEncoder


class NativeImageDataset(Dataset):
    def __init__(
        self,
        paths: list[Path],
        mode: str = "L",
        channel_size: int | None = None,
    ):
        self.paths = paths
        self.mode = mode
        self.channel_size = channel_size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        path = self.paths[index]
        image = Image.open(path).convert(self.mode)
        if self.channel_size is not None:
            image = ImageOps.fit(
                image,
                (self.channel_size, self.channel_size),
                method=Image.Resampling.BICUBIC,
            )
        array = np.asarray(image, dtype=np.float32) / 255.0
        if array.ndim == 2:
            array = array[None, :, :]
        else:
            array = np.transpose(array, (2, 0, 1))
        return torch.from_numpy(array), str(path)


def model_view(images: torch.Tensor, size: int) -> torch.Tensor:
    return F.interpolate(
        images,
        size=(size, size),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    )


@torch.no_grad()
def embed_dataset(
    model: RobustImageEncoder,
    dataset: Dataset,
    model_size: int,
    attack=None,
    batch_size: int = 16,
) -> tuple[np.ndarray, list[str], float]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    embeddings = []
    identifiers = []
    started = perf_counter()
    for images, names in loader:
        if attack is not None:
            images = torch.stack([attack(image) for image in images])
        embeddings.append(model(model_view(images, model_size)).cpu().numpy())
        identifiers.extend(names)
    return np.concatenate(embeddings), identifiers, perf_counter() - started


def native_statistics(images: torch.Tensor) -> np.ndarray:
    array = images.mean(dim=1).numpy()
    rows = []
    for image in array:
        gx = np.diff(image, axis=1)
        gy = np.diff(image, axis=0)
        histogram, _ = np.histogram(image, bins=32, range=(0, 1), density=True)
        probabilities = histogram / max(histogram.sum(), 1e-12)
        entropy = -np.sum(probabilities * np.log2(probabilities + 1e-12))
        rows.append(
            [
                image.mean(),
                image.std(),
                np.mean(np.abs(gx)),
                np.mean(np.abs(gy)),
                entropy,
                np.quantile(image, 0.1),
                np.quantile(image, 0.9),
            ]
        )
    return np.asarray(rows, dtype=np.float32)


def dataset_statistics(dataset: Dataset, batch_size: int = 16) -> np.ndarray:
    rows = []
    for images, _ in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        rows.append(native_statistics(images))
    return np.concatenate(rows)
