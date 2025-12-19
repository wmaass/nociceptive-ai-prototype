"""
Nociceptive App - Spatial Nociceptor Simulation System

A standalone application for simulating and visualizing spatial nociceptor
activations across all innervated knee structures.

This module provides:
- KneeNociceptorSystem: Complete spatial nociceptor model
- NociceptiveSimulation: Simulation runner
- CLI interface for running scenarios

Usage:
    python -m nociceptive_prototype.nociceptive_app run normal --verbose
    python -m nociceptive_prototype.nociceptive_app info
    python -m nociceptive_prototype.nociceptive_app compare normal,acl_injury
"""

from nociceptive_prototype.nfm.spatial_nociceptors import (
    KneeNociceptorSystem,
    NociceptorGrid2D,
    NociceptorGrid3D,
    NociceptorResult,
    KNEE_STRUCTURE_CONFIGS,
    SyntheticStressGenerator,
)

__all__ = [
    'KneeNociceptorSystem',
    'NociceptorGrid2D',
    'NociceptorGrid3D',
    'NociceptorResult',
    'KNEE_STRUCTURE_CONFIGS',
    'SyntheticStressGenerator',
]

