"""
The router: classify request complexity, look up the configured model for
that tier, and hand back a routing decision. This module is intentionally
tiny — all the actual intelligence lives in the classifier and the config
file, so the routing map can change at runtime via PUT /v1/routing-config
without redeploying.
"""
from __future__ import annotations

from pathlib import Path

import yaml

from src.complexity_classifier import classify_complexity
from src.config import ROUTING_CONFIG_PATH
from src.schemas import ComplexityTier, RoutingConfig

_routing_config: RoutingConfig | None = None


def load_routing_config(path: Path = ROUTING_CONFIG_PATH) -> RoutingConfig:
    global _routing_config
    with open(path) as f:
        raw = yaml.safe_load(f)
    _routing_config = RoutingConfig(**raw)
    return _routing_config


def get_routing_config() -> RoutingConfig:
    global _routing_config
    if _routing_config is None:
        return load_routing_config()
    return _routing_config


def set_routing_config(config: RoutingConfig) -> None:
    """Used by PUT /v1/routing-config to update the map at runtime."""
    global _routing_config
    _routing_config = config


def route(prompt: str, context: str | None = None) -> tuple[str, ComplexityTier, str]:
    """Returns (model_key, complexity_tier, human-readable routing reason)."""
    config = get_routing_config()
    tier, confidence = classify_complexity(prompt, context)
    model_key = config.tier_to_model.get(tier.value)
    if model_key is None:
        raise ValueError(f"No model configured for tier '{tier.value}' in routing config")

    reason = (
        f"Classified as {tier.value} (confidence {confidence:.2f}) -> routed to '{model_key}' "
        f"per current routing_config.yaml"
    )
    return model_key, tier, reason
