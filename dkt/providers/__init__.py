from __future__ import annotations

from typing import Callable, Dict

from dkt.providers.base import ProviderOutput, SimulationProvider
from dkt.providers.opensim_febio import OpenSimFEBioProvider
from dkt.providers.opensim_nociceptor import OpenSimNociceptorProvider
from dkt.providers.synthetic import SyntheticProvider

try:
    from dkt.providers.febio_provider import FEBioProvider
    FEBIO_AVAILABLE = True
except ImportError:
    FEBioProvider = None
    FEBIO_AVAILABLE = False

REGISTRY: Dict[str, Callable[..., SimulationProvider]] = {
    "synthetic": lambda **kwargs: SyntheticProvider(**kwargs),
    "opensim_febio": lambda **kwargs: OpenSimFEBioProvider(**kwargs),
    "opensim_nociceptor": lambda **kwargs: OpenSimNociceptorProvider(**kwargs),
}

if FEBIO_AVAILABLE:
    REGISTRY["febio"] = lambda **kwargs: FEBioProvider(**kwargs)


def resolve_provider(name: str, **kwargs) -> SimulationProvider:
    if name not in REGISTRY:
        raise ValueError(f"Unknown provider '{name}'. Options: {', '.join(REGISTRY)}")
    return REGISTRY[name](**kwargs)


__all__ = [
    "ProviderOutput",
    "SimulationProvider",
    "SyntheticProvider",
    "OpenSimFEBioProvider",
    "OpenSimNociceptorProvider",
    "resolve_provider",
]

if FEBIO_AVAILABLE:
    __all__.append("FEBioProvider")
