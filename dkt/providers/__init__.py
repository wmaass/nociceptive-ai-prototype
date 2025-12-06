from __future__ import annotations

from typing import Callable, Dict

from dkt.providers.base import ProviderOutput, SimulationProvider
from dkt.providers.opensim_febio import OpenSimFEBioProvider
from dkt.providers.synthetic import SyntheticProvider

REGISTRY: Dict[str, Callable[..., SimulationProvider]] = {
    "synthetic": lambda **kwargs: SyntheticProvider(**kwargs),
    "opensim_febio": lambda **kwargs: OpenSimFEBioProvider(**kwargs),
}


def resolve_provider(name: str, **kwargs) -> SimulationProvider:
    if name not in REGISTRY:
        raise ValueError(f"Unknown provider '{name}'. Options: {', '.join(REGISTRY)}")
    return REGISTRY[name](**kwargs)


__all__ = ["ProviderOutput", "SimulationProvider", "SyntheticProvider", "OpenSimFEBioProvider", "resolve_provider"]
