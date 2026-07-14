"""
Feature extraction for the complexity classifier.

Deliberately simple, interpretable features rather than an embedding —
the point of v1 is a fast, explainable routing skeleton, not a state of the
art classifier. Every feature here is something you could sanity-check by
eye on a misclassified example.
"""
from __future__ import annotations

import re

from src.schemas import ComplexityFeatures

ANALYSIS_KEYWORDS = [
    "analyze", "analyse", "compare", "evaluate", "assess", "why", "explain the reasoning",
    "pros and cons", "trade-off", "tradeoff", "critique", "judge", "recommend",
]
CREATIVE_KEYWORDS = [
    "write a story", "brainstorm", "imagine", "compose a poem", "come up with",
    "generate ideas", "creative", "invent", "write a script", "write lyrics",
    "short story", "a poem", "write a poem",
]
CONSTRAINT_KEYWORDS = [
    "must", "should", "don't", "do not", "exactly", "only", "no more than",
    "at least", "make sure", "ensure that", "cannot", "never",
]
MULTI_STEP_KEYWORDS = [
    "first,", "first ", "then ", "step by step", "step-by-step", "next,",
    "after that", "finally,", "in order", "one at a time",
]


def _count_hits(text: str, keywords: list[str]) -> int:
    text_lower = text.lower()
    return sum(1 for kw in keywords if kw in text_lower)


def extract_features(prompt: str, context: str | None = None) -> ComplexityFeatures:
    full_text = f"{context}\n{prompt}" if context else prompt
    lower = full_text.lower()

    token_count = len(full_text.split())  # rough proxy, not a real tokenizer
    sentences = re.split(r"[.!?]+", full_text)
    num_sentences = len([s for s in sentences if s.strip()])

    has_analysis = _count_hits(lower, ANALYSIS_KEYWORDS) > 0
    has_creative = _count_hits(lower, CREATIVE_KEYWORDS) > 0
    num_constraints = _count_hits(lower, CONSTRAINT_KEYWORDS)
    has_multi_step = _count_hits(lower, MULTI_STEP_KEYWORDS) > 0

    # crude output-format complexity heuristic
    if any(tok in lower for tok in ["json", "schema", "nested", "yaml", "table with columns"]):
        output_format_complexity = 2
    elif any(tok in lower for tok in ["list", "bullet", "steps:", "categories:"]):
        output_format_complexity = 1
    else:
        output_format_complexity = 0

    return ComplexityFeatures(
        token_count=token_count,
        has_analysis_keywords=has_analysis,
        has_creative_keywords=has_creative,
        num_constraints=num_constraints,
        has_context=bool(context),
        output_format_complexity=output_format_complexity,
        num_sentences=num_sentences,
        has_multi_step_language=has_multi_step,
    )


def features_to_vector(f: ComplexityFeatures) -> list[float]:
    """Flatten to the fixed-order numeric vector the sklearn model expects."""
    return [
        float(f.token_count),
        float(f.has_analysis_keywords),
        float(f.has_creative_keywords),
        float(f.num_constraints),
        float(f.has_context),
        float(f.output_format_complexity),
        float(f.num_sentences),
        float(f.has_multi_step_language),
    ]


FEATURE_NAMES = [
    "token_count", "has_analysis_keywords", "has_creative_keywords", "num_constraints",
    "has_context", "output_format_complexity", "num_sentences", "has_multi_step_language",
]
