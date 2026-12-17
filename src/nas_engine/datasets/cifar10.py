"""CIFAR-10 provider."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset, Subset

from nas_engine.datasets.base import DatasetBundle
from nas_engine.exceptions import DatasetError
from nas_engine.utilities.seeding import derive_seed

__all__ = ["Cifar10Provider"]

_CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
_CIFAR_STD = (0.2470, 0.2435, 0.2616)
_TRAIN_SIZE = 50_000
_TEST_SIZE = 10_000


@dataclass(frozen=True)
class Cifar10Provider:
    """Build CIFAR-10 train/validation/test splits with a deterministic train holdout.

    The provider never reaches the network unless ``download=True`` is set explicitly. The
    training split uses augmentation when ``augment=True``; validation and test use only
    tensor conversion and normalisation.

    Args:
        root: Directory holding (or receiving) the CIFAR-10 dataset.
        download: Whether to permit the one-off torchvision download.
        validation_samples: Number of training examples held out for validation.
        augment: Whether to apply random crop and horizontal flip to training examples.
        seed: Seed controlling the deterministic train/validation split.
    """

    root: Path | str = Path("data/cifar10")
    download: bool = False
    validation_samples: int = 5000
    augment: bool = True
    seed: int = 42

    @property
    def name(self) -> str:
        """Return the provider name.

        Returns:
            ``"cifar10"``.
        """
        return "cifar10"

    def build(self) -> DatasetBundle:
        """Load CIFAR-10 and return the three-split bundle.

        Returns:
            A :class:`DatasetBundle` over CIFAR-10.

        Raises:
            DatasetError: If data is missing with ``download=False``, torchvision is not
                installed, the local files are unreadable, or options are invalid.
        """
        if self.validation_samples < 1 or self.validation_samples >= _TRAIN_SIZE:
            raise DatasetError(
                "CIFAR-10 validation_samples must be between 1 and 49999; received "
                f"validation_samples={self.validation_samples}",
                details={"validation_samples": self.validation_samples},
            )
        root = Path(self.root).expanduser()
        batches = root / "cifar-10-batches-py"
        if not self.download and not (batches / "data_batch_1").is_file():
            raise DatasetError(
                f"CIFAR-10 data was not found under {root} and download=false; place the "
                "extracted dataset there or set download=true to allow the one-off download",
                details={"root": str(root), "download": False},
            )
        try:  # pragma: no cover - requires torchvision and data files
            from torchvision import datasets, transforms
        except ImportError as exc:  # pragma: no cover - optional extra
            raise DatasetError(
                "CIFAR-10 support requires torchvision; install the optional extra with "
                "`pip install 'nas-engine[cifar]'`",
                details={"root": str(root)},
            ) from exc

        try:  # pragma: no cover - requires local or downloaded CIFAR-10 files
            eval_transform = transforms.Compose(
                [
                    transforms.ToTensor(),
                    transforms.Normalize(_CIFAR_MEAN, _CIFAR_STD),
                ]
            )
            if self.augment:
                train_transform = transforms.Compose(
                    [
                        transforms.RandomCrop(32, padding=4),
                        transforms.RandomHorizontalFlip(),
                        transforms.ToTensor(),
                        transforms.Normalize(_CIFAR_MEAN, _CIFAR_STD),
                    ]
                )
            else:
                train_transform = eval_transform
            train_source = datasets.CIFAR10(
                root=str(root),
                train=True,
                download=self.download,
                transform=train_transform,
            )
            validation_source = datasets.CIFAR10(
                root=str(root),
                train=True,
                download=False,
                transform=eval_transform,
            )
            test_source = datasets.CIFAR10(
                root=str(root),
                train=False,
                download=False,
                transform=eval_transform,
            )
            total = len(train_source)
            if total != _TRAIN_SIZE:
                raise DatasetError(
                    f"CIFAR-10 training split has {total} examples, expected {_TRAIN_SIZE}",
                    details={"expected": _TRAIN_SIZE, "received": total},
                )
            generator = torch.Generator().manual_seed(derive_seed(self.seed, "cifar10:split"))
            permutation = torch.randperm(total, generator=generator).tolist()
            validation_indices = permutation[: self.validation_samples]
            train_indices = permutation[self.validation_samples :]
            train_subset: Dataset[tuple[torch.Tensor, int]] = Subset(train_source, train_indices)
            validation_subset: Dataset[tuple[torch.Tensor, int]] = Subset(
                validation_source, validation_indices
            )
            test_subset: Dataset[tuple[torch.Tensor, int]] = test_source
        except DatasetError:
            raise
        except Exception as exc:  # pragma: no cover - corrupt or unreadable local files
            raise DatasetError(
                f"failed to load CIFAR-10 from {root}: {exc}. Check the dataset files or set "
                "download=true to fetch a clean copy.",
                details={"root": str(root), "error": str(exc)},
            ) from exc

        return DatasetBundle(  # pragma: no cover - requires data files
            name="cifar10",
            train=train_subset,
            validation=validation_subset,
            test=test_subset,
            num_classes=10,
            input_channels=3,
            input_size=32,
            description=(
                f"CIFAR-10 (validation_samples={self.validation_samples}, augment={self.augment})"
            ),
        )
