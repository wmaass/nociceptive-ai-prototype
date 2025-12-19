"""Nociceptive Foundation Model (NFM) module.

This module contains the CNT computation logic, including:
- CNTModel: Original heuristic CNT implementation
- PhysiologicalCNTComputer: Tiered, physiologically grounded CNT
- Signal Sources: Classified by pain mechanism alignment
- Spatial Nociceptors: Anatomically grounded spatial nociceptor grids

Signal Tiers:
- Tier 1 (PRIMARY): Direct pain generators - overload, tissue failure, accumulated stress
- Tier 2 (UPSTREAM): Risk factors - instability
- Tier 3 (PREDICTIVE): Correlates - kinematic divergence, constraint proxy
- Tier 4 (SYSTEM): Non-CNT - multimodal inconsistency, computational instability
"""

from nociceptive_prototype.nfm.cnt_model import CNTEvent, CNTModel
from nociceptive_prototype.nfm.spatial_nociceptors import (
    KneeNociceptorSystem,
    NociceptorGrid2D,
    NociceptorGrid3D,
    StructureConfig,
    NociceptorResult,
    SyntheticStressGenerator,
    KNEE_STRUCTURE_CONFIGS,
)
from nociceptive_prototype.nfm.phase_model import (
    PainPhase,
    PhaseState,
    PhaseTransition,
    PhaseDetector,
    get_phase_name,
    get_phase_description,
)
from nociceptive_prototype.nfm.cnt_predictor import (
    CNTPrediction,
    SimpleSSMPredictor,
    CNTPredictor,
)
from nociceptive_prototype.nfm.signal_sources import (
    # Main CNT Computer
    PhysiologicalCNTComputer,
    CompositeCNTComputer,  # Backward compatibility alias
    
    # Output types
    CNTOutput,
    SystemHealthOutput,
    
    # Data classes
    MechanicalState,
    Context,
    SensorData,
    SolverInfo,
    
    # Tier classification
    SignalTier,
    
    # Tier 1: Primary pain generators
    OverloadSignal,
    TissueFailureSignal,
    AccumulatedStressSignal,
    
    # Tier 2: Upstream contributors
    InstabilitySignal,
    
    # Tier 3: Predictive covariates
    KinematicDivergenceSignal,
    ConstraintProxySignal,
    
    # Tier 4: System health (non-CNT)
    MultimodalInconsistencySignal,
    ComputationalInstabilitySignal,
)

__all__ = [
    # Original CNT model
    "CNTModel",
    "CNTEvent",
    
    # Physiologically grounded CNT
    "PhysiologicalCNTComputer",
    "CompositeCNTComputer",
    "CNTOutput",
    "SystemHealthOutput",
    
    # Spatial Nociceptors
    "KneeNociceptorSystem",
    "NociceptorGrid2D",
    "NociceptorGrid3D",
    "StructureConfig",
    "NociceptorResult",
    "SyntheticStressGenerator",
    "KNEE_STRUCTURE_CONFIGS",
    
    # Data classes
    "MechanicalState",
    "Context",
    "SensorData",
    "SolverInfo",
    
    # Tier classification
    "SignalTier",
    
    # Tier 1: Primary
    "OverloadSignal",
    "TissueFailureSignal",
    "AccumulatedStressSignal",
    
    # Tier 2: Upstream
    "InstabilitySignal",
    
    # Tier 3: Predictive
    "KinematicDivergenceSignal",
    "ConstraintProxySignal",
    
    # Tier 4: System
    "MultimodalInconsistencySignal",
    "ComputationalInstabilitySignal",
    
    # Phase Model
    "PainPhase",
    "PhaseState",
    "PhaseTransition",
    "PhaseDetector",
    "get_phase_name",
    "get_phase_description",
    
    # CNT Prediction
    "CNTPrediction",
    "SimpleSSMPredictor",
    "CNTPredictor",
]
