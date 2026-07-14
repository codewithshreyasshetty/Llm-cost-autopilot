"""
Async quality verification loop.

The user already has their response by the time this runs — verification
happens out-of-band so it never adds latency to the request path. It exists
to answer the question the classifier alone can't: "was routing this to a
cheap model actually fine, or did we just get lucky/unlucky this time."

Flow: re-run the same prompt on the configured verifier (top-tier) model,
score agreement between the cheap output and the verifier output with an
LLM-as-judge, and if agreement is too low, log a routing failure and
optionally escalate.

DESIGN NOTE on escalation timing: the spec describes escalation as
"re-run with the higher-tier model and return the better result (if
latency permits)". In this implementation, verification is fully async
and runs *after* the original response has already gone back to the
caller — so "escalation" here means the escalated result is logged and
available for feedback/audit (e.g., a support agent could re-send it,
or it feeds the classifier retraining loop), not a second response
pushed to an already-closed HTTP request. If your use case needs
synchronous escalation (client waits briefly for verification before the
response is finalized), gate that behind ESCALATION_LATENCY_BUDGET_MS in
config.py and call this function before responding instead of via
BackgroundTasks — the scoring logic below doesn't change either way.
"""
from __future__ import annotations

import json

from src.model_registry import get_model
from src.providers import send_request
from src.routing import get_routing_config
from src.schemas import ModelResponse

JUDGE_SYSTEM_PROMPT = """\
You are grading whether a CANDIDATE response is an acceptable substitute for a \
REFERENCE response to the same prompt, produced by a top-tier model. Score \
agreement from 1 to 5:

5 = fully equivalent in substance and correctness
4 = equivalent with only stylistic differences
3 = mostly equivalent but missing a meaningfully important detail
2 = meaningfully different in substance or contains an error the reference doesn't
1 = contradicts or completely misses what the reference conveys

Respond with ONLY JSON: {"score": <int 1-5>, "reason": "<short phrase>"}.
"""


async def judge_agreement(prompt: str, reference_text: str, candidate_text: str) -> float:
    """Uses the verifier model itself as judge. Falls back to 1.0 (visible
    failure) rather than a neutral score if the judge call errors out."""
    config = get_routing_config()
    try:
        judge_prompt = f"PROMPT: {prompt}\n\nREFERENCE:\n{reference_text}\n\nCANDIDATE:\n{candidate_text}"
        judge_response = await send_request(judge_prompt, config.verifier_model_id, context=JUDGE_SYSTEM_PROMPT)
        parsed = json.loads(judge_response.text)
        return float(parsed["score"])
    except Exception:
        return 1.0


class VerificationResult:
    def __init__(self, quality_score: float, escalated: bool, escalation_reason: str | None,
                 escalated_response: ModelResponse | None = None):
        self.quality_score = quality_score
        self.escalated = escalated
        self.escalation_reason = escalation_reason
        self.escalated_response = escalated_response


async def verify_and_maybe_escalate(
    prompt: str,
    context: str | None,
    cheap_response: ModelResponse,
    context_for_judge: str | None = None,
) -> VerificationResult:
    """Re-runs the prompt on the verifier model, scores agreement, and
    escalates if configured to and the score is below threshold."""
    config = get_routing_config()

    reference = await send_request(prompt, config.verifier_model_id, context=context)
    score = await judge_agreement(prompt, reference.text, cheap_response.text)

    if score >= config.escalation_quality_threshold:
        return VerificationResult(quality_score=score, escalated=False, escalation_reason=None)

    reason = (
        f"Agreement score {score:.1f} fell below threshold "
        f"{config.escalation_quality_threshold:.1f} vs. verifier model "
        f"'{config.verifier_model_id}'"
    )

    if not config.escalation_enabled:
        return VerificationResult(quality_score=score, escalated=False, escalation_reason=reason)

    # The reference call we already made *is* the escalated result — reuse it
    # instead of a third API call.
    return VerificationResult(
        quality_score=score, escalated=True, escalation_reason=reason, escalated_response=reference,
    )
