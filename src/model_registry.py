"""
Model registry: the source of truth for every model the router can pick
from, its cost, and its quality tier.

PRICING NOTE: the $/1M token figures below are illustrative, entered as of
this project's build date. Provider pricing changes often — before trusting
any cost-savings number this system reports, refresh these against the
providers' current pricing pages. Treat this file as the one place you'd
update after a price change, not something to hardcode elsewhere.
"""
from __future__ import annotations

from src.schemas import ModelConfig, Provider, QualityTier

MODEL_REGISTRY: dict[str, ModelConfig] = {
    "gpt-4o": ModelConfig(
        provider=Provider.OPENAI,
        model_id="gpt-4o",
        display_name="GPT-4o",
        cost_per_1m_input_tokens=2.50,
        cost_per_1m_output_tokens=10.00,
        avg_latency_ms=1800,
        quality_tier=QualityTier.HIGH,
    ),
    "gpt-4o-mini": ModelConfig(
        provider=Provider.OPENAI,
        model_id="gpt-4o-mini",
        display_name="GPT-4o mini",
        cost_per_1m_input_tokens=0.15,
        cost_per_1m_output_tokens=0.60,
        avg_latency_ms=700,
        quality_tier=QualityTier.MEDIUM,
    ),
    "claude-sonnet": ModelConfig(
        provider=Provider.ANTHROPIC,
        model_id="claude-sonnet-4-6",
        display_name="Claude Sonnet",
        cost_per_1m_input_tokens=3.00,
        cost_per_1m_output_tokens=15.00,
        avg_latency_ms=1500,
        quality_tier=QualityTier.HIGH,
    ),
    "claude-haiku": ModelConfig(
        provider=Provider.ANTHROPIC,
        model_id="claude-haiku-4-5-20251001",
        display_name="Claude Haiku",
        cost_per_1m_input_tokens=0.25,
        cost_per_1m_output_tokens=1.25,
        avg_latency_ms=600,
        quality_tier=QualityTier.MEDIUM,
    ),
    "llama3-8b-local": ModelConfig(
        provider=Provider.OLLAMA,
        model_id="llama3:8b",
        display_name="Llama 3 8B (local via Ollama)",
        cost_per_1m_input_tokens=0.0,   # local inference — compute cost, not API cost
        cost_per_1m_output_tokens=0.0,
        avg_latency_ms=400,
        quality_tier=QualityTier.LOW,
    ),
}


def get_model(model_id_or_alias: str) -> ModelConfig:
    if model_id_or_alias not in MODEL_REGISTRY:
        raise KeyError(
            f"Unknown model '{model_id_or_alias}'. Available: {list(MODEL_REGISTRY)}"
        )
    return MODEL_REGISTRY[model_id_or_alias]


def list_models() -> list[ModelConfig]:
    return list(MODEL_REGISTRY.values())


def cheapest_model_at_or_above(quality_tier: QualityTier) -> ModelConfig:
    """Useful for the routing map: pick the cheapest model that clears a
    minimum quality bar, rather than hardcoding a single model per tier."""
    order = {QualityTier.LOW: 0, QualityTier.MEDIUM: 1, QualityTier.HIGH: 2}
    candidates = [m for m in MODEL_REGISTRY.values() if order[m.quality_tier] >= order[quality_tier]]
    if not candidates:
        raise ValueError(f"No model registered at or above quality tier {quality_tier}")
    return min(candidates, key=lambda m: m.cost_per_1m_input_tokens + m.cost_per_1m_output_tokens)
