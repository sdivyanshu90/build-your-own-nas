"""Dataset abstractions shared by every provider."""

from __future__ import annotations

from collections.abc import Sized
from dataclasses import dataclass
from typing import Protocol, cast, runtime_checkable

import torch
from torch.utils.data import Dataset

from nas_engine.exceptions import DatasetError

__all__ = ["DatasetBundle", "DatasetProvider"]


def _size(dataset: Dataset[tuple[torch.Tensor, int]]) -> int:
    """Return the number of examples in a map-style dataset."""
    return len(cast(Sized, dataset))


@dataclass(frozen=True)
class DatasetBundle:
    """The three splits and metadata shared by every dataset provider.

    Attributes:
        name: Provider name recorded in reports and summaries.
        train: Map-style training split yielding ``(image, label)`` pairs.
        validation: Map-style validation split used to rank candidates.
        test: Map-style held-out split measured once after the search.
        num_classes: Number of target classes, at least two.
        input_channels: Number of image channels.
        input_size: Square image side length in pixels, at least four.
        description: Human-readable description for reports and logs.
    """

    name: str
    train: Dataset[tuple[torch.Tensor, int]]
    validation: Dataset[tuple[torch.Tensor, int]]
    test: Dataset[tuple[torch.Tensor, int]]
    num_classes: int
    input_channels: int
    input_size: int
    description: str = ""

    def __post_init__(self) -> None:
        """Validate the bundle's shape metadata and split sizes.

        Raises:
            DatasetError: If metadata is out of range or a split is empty.
        """
        if not self.name or not self.name.strip():
            raise DatasetError(
                "DatasetBundle requires a non-empty name",
                details={"name": self.name},
            )
        if self.num_classes < 2:
            raise DatasetError(
                "DatasetBundle requires at least 2 classes; received "
                f"num_classes={self.num_classes}",
                details={"num_classes": self.num_classes},
            )
        if self.input_channels < 1:
            raise DatasetError(
                "DatasetBundle input_channels must be at least 1; received "
                f"input_channels={self.input_channels}",
                details={"input_channels": self.input_channels},
            )
        if self.input_size < 4:
            raise DatasetError(
                "DatasetBundle input_size must be at least 4; received "
                f"input_size={self.input_size}",
                details={"input_size": self.input_size},
            )
        for split_name, split in (
            ("train", self.train),
            ("validation", self.validation),
            ("test", self.test),
        ):
            if _size(split) < 1:
                raise DatasetError(
                    f"DatasetBundle split {split_name!r} is empty; every split needs at least "
                    "one example",
                    details={"split": split_name, "length": _size(split)},
                )

    def split_sizes(self) -> dict[str, int]:
        """Return the number of examples in each split.

        Returns:
            Mapping with ``train``, ``validation``, and ``test`` sizes.
        """
        return {
            "train": _size(self.train),
            "validation": _size(self.validation),
            "test": _size(self.test),
        }

    def summary(self) -> str:
        """Return a concise one-line description for logs and reports.

        Returns:
            A human-readable summary including name, shape, and split sizes.
        """
        sizes = self.split_sizes()
        shape = f"{self.input_channels}x{self.input_size}x{self.input_size}"
        detail = f" ({self.description})" if self.description else ""
        return (
            f"{self.name}: {self.num_classes} classes, {shape} inputs, "
            f"train={sizes['train']}, validation={sizes['validation']}, test={sizes['test']}"
            f"{detail}"
        )


@runtime_checkable
class DatasetProvider(Protocol):
    """Structural contract implemented by every registered dataset provider.

    Providers are constructed with keyword options from configuration and build a
    :class:`DatasetBundle` on demand. Structural typing keeps custom providers independent
    of this package.
    """

    @property
    def name(self) -> str:
        """Return the provider's registered name."""
        ...

    def build(self) -> DatasetBundle:
        """Construct and return the dataset bundle."""
        ...
