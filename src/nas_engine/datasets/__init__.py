"""Dataset providers, loaders, and low-fidelity views."""

from nas_engine.datasets.base import DatasetBundle, DatasetProvider
from nas_engine.datasets.cifar10 import Cifar10Provider
from nas_engine.datasets.loaders import (
    DataLoaders,
    FidelityView,
    LoaderSettings,
    ResizedDataset,
    build_dataloaders,
    deterministic_subset,
)
from nas_engine.datasets.registry import (
    available_providers,
    build_dataset,
    get_provider,
    register_provider,
)
from nas_engine.datasets.synthetic import SyntheticDatasetProvider, SyntheticImageDataset

__all__ = [
    "Cifar10Provider",
    "DataLoaders",
    "DatasetBundle",
    "DatasetProvider",
    "FidelityView",
    "LoaderSettings",
    "ResizedDataset",
    "SyntheticDatasetProvider",
    "SyntheticImageDataset",
    "available_providers",
    "build_dataloaders",
    "build_dataset",
    "deterministic_subset",
    "get_provider",
    "register_provider",
]
