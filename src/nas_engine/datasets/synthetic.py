"""Deterministic synthetic image classification data."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset

from nas_engine.datasets.base import DatasetBundle
from nas_engine.exceptions import DatasetError
from nas_engine.utilities.seeding import derive_seed

__all__ = ["SyntheticDatasetProvider", "SyntheticImageDataset"]


class SyntheticImageDataset(Dataset[tuple[torch.Tensor, int]]):
    """In-memory deterministic synthetic image classification dataset.

    Each class has a random pixel template; examples are the class template plus Gaussian
    noise scaled by ``noise_scale``. The task is learnable by a linear probe while being
    fully deterministic for a given seed.

    Args:
        num_samples: Number of examples, at least two.
        num_classes: Number of classes, at least two.
        channels: Number of image channels.
        size: Square image side length in pixels.
        seed: Seed controlling labels, templates, and noise.
        noise_scale: Standard deviation of additive Gaussian noise, non-negative.
        templates: Optional shared class templates of shape
            ``(num_classes, channels, size, size)`` used by provider splits.
    """

    def __init__(
        self,
        *,
        num_samples: int,
        num_classes: int,
        channels: int = 3,
        size: int = 32,
        seed: int = 0,
        noise_scale: float = 0.5,
        templates: torch.Tensor | None = None,
    ) -> None:
        if num_samples < 2 or num_classes < 2:
            raise DatasetError(
                "SyntheticImageDataset requires num_samples >= 2 and num_classes >= 2; "
                f"received num_samples={num_samples}, num_classes={num_classes}",
                details={"num_samples": num_samples, "num_classes": num_classes},
            )
        if channels < 1:
            raise DatasetError(
                f"SyntheticImageDataset requires channels >= 1; received channels={channels}",
                details={"channels": channels},
            )
        if size < 2:
            raise DatasetError(
                f"SyntheticImageDataset requires size >= 2; received size={size}",
                details={"size": size},
            )
        if not math.isfinite(noise_scale) or noise_scale < 0.0:
            raise DatasetError(
                "SyntheticImageDataset requires noise_scale >= 0 and finite; received "
                f"noise_scale={noise_scale}",
                details={"noise_scale": noise_scale},
            )

        if templates is None:
            template_generator = torch.Generator().manual_seed(
                derive_seed(seed, "synthetic:templates")
            )
            resolved_templates = torch.randn(
                (num_classes, channels, size, size),
                generator=template_generator,
                dtype=torch.float32,
            )
        else:
            if tuple(templates.shape) != (num_classes, channels, size, size):
                raise DatasetError(
                    "SyntheticImageDataset templates have the wrong shape: expected "
                    f"{(num_classes, channels, size, size)}, received {tuple(templates.shape)}",
                    details={"shape": list(templates.shape)},
                )
            resolved_templates = templates.to(dtype=torch.float32)

        label_generator = torch.Generator().manual_seed(derive_seed(seed, "synthetic:labels"))
        labels = torch.arange(num_samples, dtype=torch.long) % num_classes
        permutation = torch.randperm(num_samples, generator=label_generator)
        labels = labels[permutation]

        noise_generator = torch.Generator().manual_seed(derive_seed(seed, "synthetic:noise"))
        noise = torch.randn(
            (num_samples, channels, size, size),
            generator=noise_generator,
            dtype=torch.float32,
        )
        data = resolved_templates[labels] + noise * float(noise_scale)

        self._templates = resolved_templates
        self._data = data.contiguous()
        self.targets = labels
        self.num_samples = num_samples
        self.num_classes = num_classes
        self.channels = channels
        self.size = size

    def __len__(self) -> int:
        """Return the number of examples.

        Returns:
            Dataset length.
        """
        return int(self._data.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        """Return one image tensor and its integer label.

        Args:
            index: Zero-based example index.

        Returns:
            Pair of ``(image_tensor, label)``.
        """
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(f"index {index} is out of range for dataset of length {len(self)}")
        return self._data[index], int(self.targets[index].item())


@dataclass(frozen=True)
class SyntheticDatasetProvider:
    """Build deterministic synthetic train, validation, and test splits.

    All splits share the same class templates while using split-specific label order and
    noise streams, so examples never repeat across splits.

    Args:
        num_classes: Number of classes, at least two.
        input_channels: Number of image channels.
        input_size: Square image side length.
        train_samples: Number of training examples.
        validation_samples: Number of validation examples.
        test_samples: Number of test examples.
        noise_scale: Additive Gaussian noise standard deviation.
        seed: Master seed for templates and split generation.
    """

    num_classes: int = 10
    input_channels: int = 3
    input_size: int = 32
    train_samples: int = 4096
    validation_samples: int = 1024
    test_samples: int = 1024
    noise_scale: float = 0.8
    seed: int = 42

    @property
    def name(self) -> str:
        """Return the provider name.

        Returns:
            ``"synthetic"``.
        """
        return "synthetic"

    def build(self) -> DatasetBundle:
        """Construct the three deterministic splits and return a bundle.

        Returns:
            A :class:`DatasetBundle` containing synthetic splits.

        Raises:
            DatasetError: If any split size or metadata is invalid.
        """
        if self.num_classes < 2:
            raise DatasetError(
                f"synthetic dataset requires num_classes >= 2; received {self.num_classes}",
                details={"num_classes": self.num_classes},
            )
        for split_name, count in (
            ("train_samples", self.train_samples),
            ("validation_samples", self.validation_samples),
            ("test_samples", self.test_samples),
        ):
            if count < 2:
                raise DatasetError(
                    f"synthetic dataset requires {split_name} >= 2; received {count}",
                    details={split_name: count},
                )

        template_generator = torch.Generator().manual_seed(
            derive_seed(self.seed, "synthetic:templates")
        )
        templates = torch.randn(
            (self.num_classes, self.input_channels, self.input_size, self.input_size),
            generator=template_generator,
            dtype=torch.float32,
        )

        def _split(split_name: str, count: int) -> SyntheticImageDataset:
            return SyntheticImageDataset(
                num_samples=count,
                num_classes=self.num_classes,
                channels=self.input_channels,
                size=self.input_size,
                seed=derive_seed(self.seed, f"synthetic:{split_name}"),
                noise_scale=self.noise_scale,
                templates=templates,
            )

        train = _split("train", self.train_samples)
        validation = _split("validation", self.validation_samples)
        test = _split("test", self.test_samples)
        return DatasetBundle(
            name="synthetic",
            train=train,
            validation=validation,
            test=test,
            num_classes=self.num_classes,
            input_channels=self.input_channels,
            input_size=self.input_size,
            description=(
                f"deterministic synthetic images (noise_scale={self.noise_scale}, seed={self.seed})"
            ),
        )
