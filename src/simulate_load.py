"""
Simulated load test.

Running the real pipeline end-to-end needs live API keys for OpenAI/
Anthropic/Ollama. This script lets you see the cost-savings math and
dashboard working *before* you've wired those up: it runs prompts through
the real classifier and routing config (so routing decisions are genuine),
but synthesizes plausible token counts/latencies/quality scores instead of
making real API calls, and logs everything through the real storage layer.

Once you have API keys, swap this for `src/run_load_test.py` (not included —
same shape, but calling `src.providers.send_request` for real) and you'll
get the same dashboard, populated with real numbers instead of simulated
ones.

Run: python -m src.simulate_load --n 500
"""
from __future__ import annotations

import argparse
import hashlib
import random
import uuid
from datetime import datetime, timedelta, timezone

from src.feedback import log_routing_failure
from src.model_registry import get_model
from src.routing import get_routing_config, load_routing_config, route
from src.schemas import ComplexityTier, RequestLogRow
from src.storage import init_db, log_request, update_quality_score

random.seed(7)

SAMPLE_PROMPTS = [
    ("Extract the invoice number and total from this email.", None, ComplexityTier.TIER_1_SIMPLE),
    ("Reformat this list into title case bullet points.", None, ComplexityTier.TIER_1_SIMPLE),
    ("What is the customer's account ID mentioned here?", None, ComplexityTier.TIER_1_SIMPLE),
    ("Summarize this support ticket in two sentences.", None, ComplexityTier.TIER_2_MODERATE),
    ("Classify this review as positive, negative, or neutral.", None, ComplexityTier.TIER_2_MODERATE),
    ("Provide a structured summary with fields: issue, sentiment, priority.", None, ComplexityTier.TIER_2_MODERATE),
    ("Analyze the trade-offs between two proposed fixes and recommend one.", None, ComplexityTier.TIER_3_COMPLEX),
    ("Write a short creative story inspired by this customer's complaint.", None, ComplexityTier.TIER_3_COMPLEX),
    ("First find the root cause, then propose three fixes, then recommend the best one.", None, ComplexityTier.TIER_3_COMPLEX),
]


def _simulate_tokens(tier: ComplexityTier) -> tuple[int, int]:
    if tier == ComplexityTier.TIER_1_SIMPLE:
        return random.randint(80, 200), random.randint(20, 60)
    if tier == ComplexityTier.TIER_2_MODERATE:
        return random.randint(200, 500), random.randint(60, 150)
    return random.randint(400, 900), random.randint(150, 400)


def _simulate_quality_score(tier: ComplexityTier, routed_model_key: str) -> float:
    """Cheap models on simple tasks score well; the further a request is
    routed below its 'true' complexity, the worse the simulated agreement
    score, so the escalation path actually gets exercised in the demo."""
    base = {"tier_1_simple": 4.6, "tier_2_moderate": 4.3, "tier_3_complex": 4.5}[tier.value]
    noise = random.gauss(0, 0.5)
    # occasionally simulate a genuine misroute (cheap model got a harder case)
    if random.random() < 0.07:
        noise -= 2.0
    return max(1.0, min(5.0, base + noise))


def simulate(n: int):
    init_db()
    load_routing_config()
    config = get_routing_config()
    baseline_model = get_model("gpt-4o")

    start_time = datetime.now(timezone.utc) - timedelta(days=14)

    escalations = 0
    for i in range(n):
        prompt, context, true_tier = random.choice(SAMPLE_PROMPTS)
        model_key, tier, _reason = route(prompt, context)

        input_tokens, output_tokens = _simulate_tokens(tier)
        model_config = get_model(model_key)
        cost = model_config.cost_for(input_tokens, output_tokens)
        baseline_cost = baseline_model.cost_for(input_tokens, output_tokens)

        request_id = str(uuid.uuid4())
        timestamp = start_time + timedelta(seconds=i * random.randint(20, 180))
        prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()[:16]

        log_request(RequestLogRow(
            request_id=request_id,
            timestamp=timestamp.isoformat(),
            prompt_hash=prompt_hash,
            complexity_tier=tier,
            routed_model_id=model_key,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost,
            baseline_cost_usd=baseline_cost,
            latency_ms=model_config.avg_latency_ms + random.gauss(0, 100),
        ))

        quality_score = _simulate_quality_score(tier, model_key)
        escalated = quality_score < config.escalation_quality_threshold
        escalation_reason = None
        if escalated:
            escalations += 1
            escalation_reason = f"Simulated agreement score {quality_score:.1f} below threshold"
            log_routing_failure(prompt, context, tier, quality_score, escalation_reason)

        update_quality_score(request_id, quality_score, escalated, escalation_reason)

        if (i + 1) % 100 == 0:
            print(f"  ...{i+1}/{n} requests simulated")

    print(f"\nSimulated {n} requests, {escalations} escalations "
          f"({escalations/n*100:.1f}% escalation rate).")
    print("Run `streamlit run dashboard/streamlit_app.py` to view the cost savings report.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simulate a load test to populate the dashboard.")
    parser.add_argument("--n", type=int, default=500, help="Number of simulated requests")
    args = parser.parse_args()
    simulate(args.n)
