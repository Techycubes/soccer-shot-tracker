"""Compare extracted kinematic features against reference (pro-shot) data.

Placeholder for M4: build reference distributions/model from
`data/reference_shots/`. For now this defines the interface only.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class FeatureDeviation:
    feature_name: str
    user_value: float
    reference_mean: float
    reference_std: float

    @property
    def z_score(self) -> float:
        if self.reference_std == 0:
            return 0.0
        return (self.user_value - self.reference_mean) / self.reference_std


def compare_to_reference(user_features: dict, reference_stats: dict) -> list[FeatureDeviation]:
    """reference_stats: {feature_name: (mean, std)} built from labeled pro clips."""
    deviations = []
    for name, value in user_features.items():
        if name not in reference_stats:
            continue
        mean, std = reference_stats[name]
        deviations.append(FeatureDeviation(name, value, mean, std))
    return deviations
