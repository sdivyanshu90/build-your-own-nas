"""Dataset provider registry."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from nas_engine.datasets.base import DatasetBundle, DatasetProvider
from nas_engine.datasets.cifar10 import Cifar10Provider
from nas_engine.datasets.synthetic import SyntheticDatasetProvider
from nas_engine.exceptions import DatasetError

__all__ = ["available_providers", "build_dataset", "get_provider", "register_provider"]

#: Registered provider factories keyed by lowercase provider name.
_REGISTRY: dict[str, Callable[..., Any]] = {}


def register_provider(
    name: str,
    factory: Callable[..., Any],
    *,
    overwrite: bool = False,
) -> None:
    """Register a dataset provider factory under a name.

    Args:
        name: Non-empty provider name used in ``dataset.provider``.
        factory: Callable invoked with provider keyword options.
        overwrite: Whether to replace an existing registration.

    Raises:
        DatasetError: If the name is empty, the factory is not callable, or the provider is
            already registered without ``overwrite=True``.
    """
    if not isinstance(name, str) or not name.strip():
        raise DatasetError("dataset provider name must be a non-empty string")
    key = name.strip().lower()
    if not callable(factory):
        raise DatasetError(
            f"dataset provider factory for {name!r} must be callable",
            details={"provider": name},
        )
    if key in _REGISTRY and not overwrite:
        raise DatasetError(
            f"dataset provider {name!r} is already registered; pass overwrite=True to replace it",
            details={"provider": name},
        )
    _REGISTRY[key] = factory


def available_providers() -> list[str]:
    """Return the sorted names of all registered dataset providers.

    Returns:
        Sorted provider names.
    """
    return sorted(_REGISTRY)


def get_provider(name: str, **options: Any) -> DatasetProvider:
    """Construct a registered dataset provider with keyword options.

    Args:
        name: Registered provider name.
        **options: Keyword arguments passed to the provider's constructor.

    Returns:
        The constructed provider instance.

    Raises:
        DatasetError: If the provider is unknown, rejects the options, or does not satisfy
            the provider protocol.
    """
    key = name.strip().lower()
    factory = _REGISTRY.get(key)
    if factory is None:
        raise DatasetError(
            f"unknown dataset provider {name!r}; available providers are {available_providers()}",
            details={"provider": name},
        )
    try:
        provider = factory(**options)
    except TypeError as exc:
        raise DatasetError(
            f"dataset provider {name!r} rejected the supplied options {sorted(options)}: {exc}",
            details={"provider": name, "options": sorted(options), "error": str(exc)},
        ) from exc
    if not isinstance(provider, DatasetProvider):
        raise DatasetError(
            f"dataset provider {name!r} does not implement the DatasetProvider protocol",
            details={"provider": name},
        )
    return provider


def build_dataset(name: str, **options: Any) -> DatasetBundle:
    """Build a dataset bundle from a registered provider.

    Args:
        name: Registered provider name.
        **options: Keyword arguments passed to the provider's constructor.

    Returns:
        The provider's :class:`DatasetBundle`.

    Raises:
        DatasetError: If the provider is unknown, rejects the options, or returns a value
            that is not a :class:`DatasetBundle`.
    """
    provider = get_provider(name, **options)
    bundle = provider.build()
    if not isinstance(bundle, DatasetBundle):
        raise DatasetError(
            f"dataset provider {name!r} returned {type(bundle).__name__}, expected DatasetBundle",
            details={"provider": name, "type": type(bundle).__name__},
        )
    return bundle


register_provider("synthetic", SyntheticDatasetProvider)
register_provider("cifar10", Cifar10Provider)
