"""Patient pain sensitivity profiles for demonstration of adaptive learning.

This module defines three patient profiles to showcase how the episodic memory
learns to recognize pain patterns specific to each patient phenotype.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Dict


class PainSensitivityProfile(Enum):
    """Three patient pain profiles for adaptive learning demonstration."""
    
    PAIN_SENSITIVE = "pain_sensitive"           # Low pain threshold
    NORMAL = "normal"                           # Standard pain response
    PAIN_INSENSITIVE = "pain_insensitive"      # High pain threshold


@dataclass
class PatientProfile:
    """Profile-specific CNT adjustments and pain thresholds.
    
    The system learns these thresholds through episodic memory:
    - High CNT offset = pain-sensitive person (more pain for same load)
    - Normal CNT offset = typical person
    - Low CNT offset = pain-insensitive person (less pain for same load)
    """
    
    profile_type: PainSensitivityProfile
    cnt_offset: float  # Additive offset to CNT scores
    pain_threshold: float  # CNT value above which pain is reported
    scenario_baseline: Dict[str, float]  # Expected baseline CNT per scenario
    
    @staticmethod
    def get_profile(profile_type: PainSensitivityProfile) -> "PatientProfile":
        """Factory method to create predefined patient profiles."""
        
        if profile_type == PainSensitivityProfile.PAIN_SENSITIVE:
            return PatientProfile(
                profile_type=PainSensitivityProfile.PAIN_SENSITIVE,
                cnt_offset=0.15,  # +15% CNT for same mechanical load
                pain_threshold=0.45,  # Feels pain at lower CNT values
                scenario_baseline={
                    "normal": 0.55,           # Normal activity hurts more
                    "acl_deficient": 0.75,    # Already damaged = more pain
                    "meniscus_overload": 0.85,  # Very sensitive to meniscus load
                },
            )
        
        elif profile_type == PainSensitivityProfile.NORMAL:
            return PatientProfile(
                profile_type=PainSensitivityProfile.NORMAL,
                cnt_offset=0.0,  # Unmodified mechanical calculation
                pain_threshold=0.60,  # Standard pain threshold
                scenario_baseline={
                    "normal": 0.44,
                    "acl_deficient": 0.62,
                    "meniscus_overload": 0.72,
                },
            )
        
        elif profile_type == PainSensitivityProfile.PAIN_INSENSITIVE:
            return PatientProfile(
                profile_type=PainSensitivityProfile.PAIN_INSENSITIVE,
                cnt_offset=-0.10,  # -10% CNT for same mechanical load
                pain_threshold=0.75,  # Only feels pain at high CNT values
                scenario_baseline={
                    "normal": 0.35,           # Tolerates normal activity better
                    "acl_deficient": 0.50,    # More tolerant of instability
                    "meniscus_overload": 0.60,  # Less sensitive to compression
                },
            )
        
        else:
            raise ValueError(f"Unknown profile type: {profile_type}")


def get_pain_feedback(profile: PatientProfile, cnt_value: float) -> Dict[str, any]:
    """Generate pain feedback based on patient profile and CNT value.
    
    Args:
        profile: Patient profile defining pain sensitivity
        cnt_value: Current CNT value from simulation
        
    Returns:
        Dictionary with pain feedback and recommendation
    """
    adjusted_cnt = cnt_value + profile.cnt_offset
    adjusted_cnt = max(0.0, min(1.0, adjusted_cnt))
    
    is_painful = adjusted_cnt > profile.pain_threshold
    pain_intensity = "NONE" if not is_painful else ("MILD" if adjusted_cnt < 0.65 else "MODERATE" if adjusted_cnt < 0.80 else "SEVERE")
    
    recommendation = "CONTINUE" if not is_painful else ("REDUCE LOAD" if pain_intensity == "MILD" else "STOP - REST NEEDED")
    
    return {
        "profile": profile.profile_type.value,
        "raw_cnt": round(cnt_value, 3),
        "adjusted_cnt": round(adjusted_cnt, 3),
        "pain_threshold": profile.pain_threshold,
        "is_painful": is_painful,
        "pain_intensity": pain_intensity,
        "recommendation": recommendation,
    }
