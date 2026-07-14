"""
Shared data models. As with the eval pipeline, everything that crosses a
module boundary here is typed — a router that silently swallows a schema
mismatch between the classifier and the provider layer is exactly the kind
of bug that only shows up as a mysterious cost spike three weeks later.
"""
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class Provider(str, Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    OLLAMA = "ollama"


class QualityTier(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class ComplexityTier(str, Enum):
    TIER_1_SIMPLE = "tier_1_simple"       # reformatting, extraction, basic Q&A
    TIER_2_MODERATE = "tier_2_moderate"   # summarization, classification, structured analysis
    TIER_3_COMPLEX = "tier_3_complex"     # multi-step reasoning, creative generation, judgment


class ModelConfig(BaseModel):
    provider: Provider
    model_id: str
    display_name: str
    cost_per_1m_input_tokens: float   # USD
    cost_per_1m_output_tokens: float  # USD
    avg_latency_ms: float
    quality_tier: QualityTier

    def cost_for(self, input_tokens: int, output_tokens: int) -> float:
        return (
            input_tokens / 1_000_000 * self.cost_per_1m_input_tokens
            + output_tokens / 1_000_000 * self.cost_per_1m_output_tokens
        )


class CompletionRequest(BaseModel):
    prompt: str
    context: Optional[str] = None
    request_id: Optional[str] = None
    force_model_id: Optional[str] = None  # bypass routing, for testing/debugging


class ModelResponse(BaseModel):
    """Standardized response returned by every provider adapter, regardless
    of which underlying SDK produced it."""
    text: str
    model_id: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cost_usd: float


class RoutedCompletion(BaseModel):
    """What the API actually returns to the caller: the response plus the
    routing metadata explaining *why* that model was picked."""
    response: ModelResponse
    complexity_tier: ComplexityTier
    routing_reason: str
    escalated: bool = False
    escalation_reason: Optional[str] = None
    original_model_id: Optional[str] = None  # set only if escalated


class ComplexityFeatures(BaseModel):
    token_count: int
    has_analysis_keywords: bool     # "analyze", "compare", "evaluate", "why"
    has_creative_keywords: bool     # "write", "story", "brainstorm", "imagine"
    num_constraints: int            # rough count of "must/should/don't/exactly/only"
    has_context: bool
    output_format_complexity: int   # 0=free text, 1=list/simple structure, 2=nested/JSON/schema
    num_sentences: int
    has_multi_step_language: bool   # "first...then", "step by step", "and then"


class RoutingConfig(BaseModel):
    tier_to_model: dict[str, str] = Field(
        default_factory=lambda: {
            ComplexityTier.TIER_1_SIMPLE.value: "llama3-8b-local",
            ComplexityTier.TIER_2_MODERATE.value: "gpt-4o-mini",
            ComplexityTier.TIER_3_COMPLEX.value: "gpt-4o",
        }
    )
    verifier_model_id: str = "gpt-4o"
    escalation_quality_threshold: float = 3.5  # below this judge score -> escalate
    escalation_enabled: bool = True


class RequestLogRow(BaseModel):
    request_id: str
    timestamp: str
    prompt_hash: str
    complexity_tier: ComplexityTier
    routed_model_id: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    baseline_cost_usd: float  # what it would have cost on the always-top-tier model
    latency_ms: float
    quality_score: Optional[float] = None
    escalated: bool = False
    escalation_reason: Optional[str] = None
