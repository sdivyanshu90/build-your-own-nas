"""DataLoader construction, including low-fidelity views of a dataset."""

from __future__ import annotations

import functools
from collections.abc import Sized
from dataclasses import dataclass
from typing import Any, cast

import torch
from torch.nn import functional
from torch.utils.data import DataLoader, Dataset, Subset

from nas_engine.datasets.base import DatasetBundle
from nas_engine.exceptions import DatasetError
from nas_engine.utilities.seeding import dataloader_worker_init, derive_seed, torch_generator

__all__ = [
    "DataLoaders",
    "FidelityView",
    "LoaderSettings",
    "ResizedDataset",
    "build_dataloaders",
    "deterministic_subset",
]


class ResizedDataset(Dataset[tuple[torch.Tensor, int]]):
    """Wrap a map-style dataset and bilinearly resize each image to a square target size.

    Args:
        dataset: Underlying dataset yielding ``(image, label)`` pairs.
        target_size: Target square side length in pixels, positive.
    """

    def __init__(
        self,
        dataset: Dataset[tuple[torch.Tensor, int]],
        target_size: int,
    ) -> None:
        if target_size <= 0:
            raise DatasetError(
                f"resize target must be positive; received target_size={target_size}",
                details={"target_size": target_size},
            )
        self._dataset = dataset
        self._target_size = int(target_size)

    @property
    def target_size(self) -> int:
        """Return the target image side length.

        Returns:
            Target side length in pixels.
        """
        return self._target_size

    def __len__(self) -> int:
        """Return the number of wrapped examples.

        Returns:
            Dataset length.
        """
        return len(cast(Sized, self._dataset))

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        """Load and resize one example.

        Args:
            index: Example index.

        Returns:
            Pair of ``(resized_image, label)``.

        Raises:
            DatasetError: If the underlying item is not a channel-first image tensor.
        """
        image, label = self._dataset[index]
        if not isinstance(image, torch.Tensor) or image.ndim != 3:
            raise DatasetError(
                "ResizedDataset expects each image to be a (C, H, W) torch.Tensor",
                details={"index": index},
            )
        resized = functional.interpolate(
            image.unsqueeze(0).to(dtype=torch.float32),
            size=(self._target_size, self._target_size),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        ).squeeze(0)
        return resized.to(dtype=image.dtype), int(label)


def deterministic_subset(
    dataset: Dataset[tuple[torch.Tensor, int]],
    fraction: float,
    *,
    seed: int,
) -> Dataset[tuple[torch.Tensor, int]]:
    """Return a deterministic subset containing ``fraction`` of a dataset.

    Args:
        dataset: Map-style dataset to sample from.
        fraction: Fraction of examples in ``(0, 1]``.
        seed: Seed controlling the selected indices.

    Returns:
        The original dataset when ``fraction == 1.0``, otherwise a deterministic subset.

    Raises:
        DatasetError: If ``fraction`` is outside ``(0, 1]``.
    """
    if not (0.0 < fraction <= 1.0):
        raise DatasetError(
            f"fraction must lie in (0, 1]; received fraction={fraction}",
            details={"fraction": fraction},
        )
    if fraction == 1.0:
        return dataset
    total = len(cast(Sized, dataset))
    count = max(1, int(total * fraction))
    generator = torch.Generator().manual_seed(derive_seed(seed, "subset"))
    indices = torch.randperm(total, generator=generator)[:count].tolist()
    return Subset(dataset, indices)


@dataclass(frozen=True)
class LoaderSettings:
    """Settings for constructing PyTorch DataLoaders.

    Attributes:
        batch_size: Examples per batch, at least one.
        num_workers: DataLoader worker processes, non-negative.
        pin_memory: Whether to pin host memory for faster CUDA transfers.
        drop_last: Whether to drop an incomplete final training batch.
        persistent_workers: Whether to keep worker processes alive across epochs.
    """

    batch_size: int = 64
    num_workers: int = 0
    pin_memory: bool = False
    drop_last: bool = False
    persistent_workers: bool = False

    def __post_init__(self) -> None:
        """Validate loader settings.

        Raises:
            DatasetError: If a setting is out of range or internally inconsistent.
        """
        if self.batch_size < 1:
            raise DatasetError(
                f"LoaderSettings requires batch_size >= 1; received batch_size={self.batch_size}",
                details={"batch_size": self.batch_size},
            )
        if self.num_workers < 0:
            raise DatasetError(
                "LoaderSettings requires num_workers >= 0; received "
                f"num_workers={self.num_workers}",
                details={"num_workers": self.num_workers},
            )
        if self.persistent_workers and self.num_workers == 0:
            raise DatasetError(
                "LoaderSettings persistent_workers requires num_workers > 0",
                details={"num_workers": self.num_workers},
            )


@dataclass(frozen=True)
class FidelityView:
    """Multi-fidelity adjustments applied to dataset splits.

    Attributes:
        train_fraction: Fraction of the training split to use, in ``(0, 1]``.
        resolution: Optional square image side length, at least four.
    """

    train_fraction: float = 1.0
    resolution: int | None = None

    def __post_init__(self) -> None:
        """Validate fidelity settings.

        Raises:
            DatasetError: If the fraction or resolution is out of range.
        """
        if not (0.0 < self.train_fraction <= 1.0):
            raise DatasetError(
                f"train_fraction must lie in (0, 1]; received train_fraction={self.train_fraction}",
                details={"train_fraction": self.train_fraction},
            )
        if self.resolution is not None and self.resolution < 4:
            raise DatasetError(
                "resolution must be None or at least 4 pixels; received "
                f"resolution={self.resolution}",
                details={"resolution": self.resolution},
            )

    @property
    def is_full(self) -> bool:
        """Return whether the view uses the full dataset at native resolution.

        Returns:
            ``True`` when no fidelity reduction is requested.
        """
        return self.train_fraction == 1.0 and self.resolution is None

    def describe(self) -> str:
        """Return a short human-readable description of the fidelity view.

        Returns:
            For example ``"full fidelity"`` or ``"50% data, resolution 8"``.
        """
        parts: list[str] = []
        if self.train_fraction != 1.0:
            parts.append(f"{self.train_fraction:.0%} data")
        if self.resolution is not None:
            parts.append(f"resolution {self.resolution}")
        return ", ".join(parts) if parts else "full fidelity"


@dataclass(frozen=True)
class DataLoaders:
    """Constructed train, validation, and optional test loaders.

    Attributes:
        train: Shuffled training loader.
        validation: Deterministic validation loader.
        test: Held-out test loader, present only when requested explicitly.
        train_examples: Number of training examples after fidelity adjustments.
        validation_examples: Number of validation examples.
        test_examples: Number of test examples, zero when no test loader was built.
        input_size: Effective square image side length.
    """

    train: DataLoader[tuple[torch.Tensor, int]]
    validation: DataLoader[tuple[torch.Tensor, int]]
    test: DataLoader[tuple[torch.Tensor, int]] | None
    train_examples: int
    validation_examples: int
    test_examples: int
    input_size: int


def _loader(
    dataset: Dataset[tuple[Any, int]],
    settings: LoaderSettings,
    *,
    seed: int,
    shuffle: bool,
) -> DataLoader[tuple[Any, int]]:
    """Build one deterministic DataLoader.

    Args:
        dataset: Dataset to wrap.
        settings: Loader settings.
        seed: Base seed for shuffling and workers.
        shuffle: Whether to shuffle each epoch.

    Returns:
        A configured DataLoader.
    """
    worker_init = (
        functools.partial(dataloader_worker_init, base_seed=seed)
        if settings.num_workers > 0
        else None
    )
    common: dict[str, Any] = {
        "batch_size": settings.batch_size,
        "num_workers": settings.num_workers,
        "pin_memory": settings.pin_memory,
        "persistent_workers": settings.persistent_workers and settings.num_workers > 0,
        "worker_init_fn": worker_init,
    }
    if shuffle:
        return DataLoader(
            dataset,
            shuffle=True,
            drop_last=settings.drop_last,
            generator=torch_generator(derive_seed(seed, "shuffle")),
            **common,
        )
    return DataLoader(dataset, shuffle=False, drop_last=False, **common)


def build_dataloaders(
    bundle: DatasetBundle,
    settings: LoaderSettings,
    *,
    seed: int,
    fidelity: FidelityView | None = None,
    include_test: bool = False,
) -> DataLoaders:
    """Construct loaders for a dataset bundle with optional low-fidelity views.

    The test loader is excluded unless ``include_test=True`` so the held-out split cannot
    leak into training or candidate ranking accidentally.

    Args:
        bundle: Source dataset bundle.
        settings: Loader batch/worker settings.
        seed: Base seed for deterministic shuffling, subsets, and workers.
        fidelity: Optional data-fraction and resolution adjustments.
        include_test: Whether to construct the held-out test loader.

    Returns:
        A :class:`DataLoaders` container.
    """
    view = fidelity if fidelity is not None else FidelityView()
    input_size = view.resolution if view.resolution is not None else bundle.input_size

    def _resize(
        dataset: Dataset[tuple[torch.Tensor, int]],
    ) -> Dataset[tuple[torch.Tensor, int]]:
        if view.resolution is not None and view.resolution != bundle.input_size:
            return ResizedDataset(dataset, view.resolution)
        return dataset

    train_dataset = deterministic_subset(
        _resize(bundle.train),
        view.train_fraction,
        seed=derive_seed(seed, "train-subset"),
    )
    validation_dataset = _resize(bundle.validation)
    train_loader = _loader(train_dataset, settings, seed=seed, shuffle=True)
    validation_loader = _loader(
        validation_dataset,
        settings,
        seed=derive_seed(seed, "validation"),
        shuffle=False,
    )
    test_loader: DataLoader[tuple[torch.Tensor, int]] | None = None
    test_examples = 0
    if include_test:
        test_dataset = _resize(bundle.test)
        test_examples = len(cast(Sized, test_dataset))
        test_loader = _loader(
            test_dataset,
            settings,
            seed=derive_seed(seed, "test"),
            shuffle=False,
        )
    return DataLoaders(
        train=train_loader,
        validation=validation_loader,
        test=test_loader,
        train_examples=len(cast(Sized, train_dataset)),
        validation_examples=len(cast(Sized, validation_dataset)),
        test_examples=test_examples,
        input_size=input_size,
    )
