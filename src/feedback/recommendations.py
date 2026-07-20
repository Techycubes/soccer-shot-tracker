"""Turns kinematic features / deviations into human-readable coaching tips.

Placeholder rule set for M3. Each rule takes the extracted features dict and
returns a recommendation string if the rule is triggered.
"""
from __future__ import annotations

from collections.abc import Callable

Rule = Callable[[dict], str | None]


def plant_foot_knee_bend_rule(features: dict) -> str | None:
    angle = features.get("plant_knee_angle")
    if angle is None:
        return None
    if angle > 175:
        return "Your plant leg is locked straight at contact — bend the knee slightly for balance and power transfer."
    return None


def kicking_knee_extension_rule(features: dict) -> str | None:
    angle = features.get("kicking_knee_angle_at_contact")
    if angle is None:
        return None
    if angle < 150:
        return "Your kicking leg isn't fully extending through contact — snap the knee straighter at the moment of impact."
    return None


DEFAULT_RULES: list[Rule] = [
    plant_foot_knee_bend_rule,
    kicking_knee_extension_rule,
]


def generate_recommendations(features: dict, rules: list[Rule] = DEFAULT_RULES) -> list[str]:
    recommendations = []
    for rule in rules:
        result = rule(features)
        if result:
            recommendations.append(result)
    return recommendations
