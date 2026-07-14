"""
Tests for the parts of the system that don't require a live LLM call:
feature extraction, the rule-based classifier fallback, the routing map,
and the feedback loop's tier-correction logic.
"""
import json

import pytest

from src.feedback import fold_failures_into_dataset
from src.features import extract_features
from src.model_registry import get_model, list_models
from src.schemas import ComplexityTier, ModelConfig, Provider, QualityTier


def test_model_registry_has_all_spec_providers():
    models = list_models()
    providers = {m.provider for m in models}
    assert Provider.OPENAI in providers
    assert Provider.ANTHROPIC in providers
    assert Provider.OLLAMA in providers


def test_local_model_has_zero_api_cost():
    local = get_model("llama3-8b-local")
    assert local.cost_for(10_000, 5_000) == 0.0


def test_cost_for_computes_correctly():
    m = ModelConfig(
        provider=Provider.OPENAI, model_id="x", display_name="x",
        cost_per_1m_input_tokens=1.0, cost_per_1m_output_tokens=2.0,
        avg_latency_ms=100, quality_tier=QualityTier.MEDIUM,
    )
    # 500k input tokens @ $1/1M = $0.50; 250k output @ $2/1M = $0.50
    assert m.cost_for(500_000, 250_000) == pytest.approx(1.0)


def test_extraction_prompt_has_low_complexity_signal():
    feats = extract_features("Extract the email address from this text.")
    assert feats.has_analysis_keywords is False
    assert feats.has_creative_keywords is False


def test_analysis_prompt_flags_analysis_keyword():
    feats = extract_features("Analyze the trade-offs between these two options.")
    assert feats.has_analysis_keywords is True


def test_creative_prompt_flags_creative_keyword():
    feats = extract_features("Write a story about a dragon who learns to code.")
    assert feats.has_creative_keywords is True


def test_json_output_request_flags_high_format_complexity():
    feats = extract_features("Return the result as JSON with a nested schema.")
    assert feats.output_format_complexity == 2


def test_bullet_list_request_flags_medium_format_complexity():
    feats = extract_features("Give me a bulleted list of the key points.")
    assert feats.output_format_complexity == 1


def test_multi_step_language_detected():
    feats = extract_features("First identify the cause, then propose a fix, then recommend one.")
    assert feats.has_multi_step_language is True


def test_rule_based_fallback_routes_simple_to_tier_1(monkeypatch):
    from src.complexity_classifier import classify_complexity
    # force fallback path regardless of whether a trained model exists on disk
    import src.complexity_classifier as cc
    monkeypatch.setattr(cc, "_load_classifier", lambda: None)
    tier, confidence = classify_complexity("Extract the phone number from this email.")
    assert tier == ComplexityTier.TIER_1_SIMPLE
    assert confidence == 1.0


def test_rule_based_fallback_routes_creative_to_tier_3(monkeypatch):
    import src.complexity_classifier as cc
    monkeypatch.setattr(cc, "_load_classifier", lambda: None)
    tier, _ = cc.classify_complexity("Brainstorm five creative marketing angles for this product launch.")
    assert tier == ComplexityTier.TIER_3_COMPLEX


def test_feedback_correction_bumps_tier_by_one(tmp_path):
    dataset_path = tmp_path / "labeled_prompts.json"
    failures_path = tmp_path / "routing_failures.jsonl"

    dataset_path.write_text(json.dumps([
        {"id": "ex-0001", "prompt": "existing", "context": None, "complexity_tier": "tier_1_simple"},
    ]))
    failures_path.write_text(json.dumps({
        "prompt": "misrouted prompt",
        "context": None,
        "originally_routed_tier": "tier_1_simple",
        "corrected_tier": "tier_2_moderate",
        "quality_score": 2.1,
        "escalation_reason": "test",
        "logged_at": "2026-01-01T00:00:00Z",
    }) + "\n")

    n = fold_failures_into_dataset(dataset_path=dataset_path, failures_path=failures_path)
    assert n == 1

    updated = json.loads(dataset_path.read_text())
    assert len(updated) == 2
    assert updated[-1]["complexity_tier"] == "tier_2_moderate"
    assert failures_path.read_text() == ""  # log cleared after folding


def test_feedback_never_corrects_beyond_tier_3(tmp_path):
    from src.feedback import log_routing_failure

    failures_path = tmp_path / "routing_failures.jsonl"
    log_routing_failure(
        prompt="already at the top",
        context=None,
        routed_tier=ComplexityTier.TIER_3_COMPLEX,
        quality_score=2.0,
        escalation_reason="test",
        path=failures_path,
    )
    record = json.loads(failures_path.read_text().strip())
    assert record["corrected_tier"] == "tier_3_complex"  # can't go higher than tier 3
