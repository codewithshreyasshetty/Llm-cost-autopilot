"""
Inference wrapper around the trained classifier. Falls back to a simple
rule-based heuristic if no trained model is present yet, so the router
still works out of the box before anyone runs the training step.
"""
from __future__ import annotations

from src.config import CLASSIFIER_PATH
from src.features import extract_features, features_to_vector
from src.schemas import ComplexityTier

_classifier_bundle = None
_classifier_load_attempted = False


def _load_classifier():
    global _classifier_bundle, _classifier_load_attempted
    if _classifier_load_attempted:
        return _classifier_bundle
    _classifier_load_attempted = True
    if CLASSIFIER_PATH.exists():
        import joblib
        _classifier_bundle = joblib.load(CLASSIFIER_PATH)
    return _classifier_bundle


def _rule_based_fallback(prompt: str, context: str | None) -> ComplexityTier:
    """Used only if the trained classifier hasn't been built yet
    (see src/train_classifier.py). Deliberately conservative — routes to a
    higher tier when unsure, since misrouting expensive-as-cheap costs
    quality, while misrouting cheap-as-expensive only costs a few cents."""
    feats = extract_features(prompt, context)
    if feats.has_creative_keywords or feats.has_multi_step_language or feats.has_analysis_keywords:
        return ComplexityTier.TIER_3_COMPLEX
    if feats.num_constraints >= 2 or feats.output_format_complexity >= 1 or feats.token_count > 60:
        return ComplexityTier.TIER_2_MODERATE
    return ComplexityTier.TIER_1_SIMPLE


def classify_complexity(prompt: str, context: str | None = None) -> tuple[ComplexityTier, float]:
    """Returns (tier, confidence). Confidence is 1.0 for the rule-based
    fallback (no probability estimate available)."""
    bundle = _load_classifier()
    if bundle is None:
        return _rule_based_fallback(prompt, context), 1.0

    model = bundle["model"]
    scaler = bundle["scaler"]
    feats = extract_features(prompt, context)
    vec = scaler.transform([features_to_vector(feats)])

    pred = model.predict(vec)[0]
    proba = model.predict_proba(vec)[0]
    confidence = float(max(proba))

    return ComplexityTier(pred), confidence
