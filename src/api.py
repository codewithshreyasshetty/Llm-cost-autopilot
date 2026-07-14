"""
FastAPI service. The caller never picks a model — they send a prompt, the
router picks the cheapest model that should handle it, and the response
metadata explains why. Verification runs as a background task so it never
adds latency to the request path.
"""
from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timezone

from fastapi import BackgroundTasks, FastAPI, HTTPException

from src.feedback import log_routing_failure
from src.model_registry import get_model, list_models
from src.providers import send_request
from src.routing import get_routing_config, load_routing_config, route, set_routing_config
from src.schemas import CompletionRequest, ModelResponse, RequestLogRow, RoutedCompletion, RoutingConfig
from src.storage import get_stats, log_request, update_quality_score
from src.verifier import verify_and_maybe_escalate

app = FastAPI(title="LLM Cost Autopilot", version="1.0.0")


@app.on_event("startup")
def _startup():
    load_routing_config()


async def _run_verification_background(request_id: str, prompt: str, context: str | None,
                                        cheap_response: ModelResponse, complexity_tier):
    result = await verify_and_maybe_escalate(prompt, context, cheap_response)
    update_quality_score(
        request_id, result.quality_score, result.escalated, result.escalation_reason,
    )
    if result.escalated:
        log_routing_failure(
            prompt=prompt, context=context, routed_tier=complexity_tier,
            quality_score=result.quality_score, escalation_reason=result.escalation_reason,
        )


@app.post("/v1/completions", response_model=RoutedCompletion)
async def completions(req: CompletionRequest, background_tasks: BackgroundTasks):
    request_id = req.request_id or str(uuid.uuid4())

    if req.force_model_id:
        model_key = req.force_model_id
        try:
            get_model(model_key)
        except KeyError as e:
            raise HTTPException(status_code=400, detail=str(e))
        from src.schemas import ComplexityTier
        tier = ComplexityTier.TIER_2_MODERATE  # unknown when forced; default label
        reason = f"Model forced to '{model_key}', routing bypassed."
    else:
        model_key, tier, reason = route(req.prompt, req.context)

    response = await send_request(req.prompt, model_key, context=req.context)

    baseline_model = get_model("gpt-4o")
    baseline_cost = baseline_model.cost_for(response.input_tokens, response.output_tokens)

    prompt_hash = hashlib.sha256(req.prompt.encode()).hexdigest()[:16]
    log_request(RequestLogRow(
        request_id=request_id,
        timestamp=datetime.now(timezone.utc).isoformat(),
        prompt_hash=prompt_hash,
        complexity_tier=tier,
        routed_model_id=model_key,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        cost_usd=response.cost_usd,
        baseline_cost_usd=baseline_cost,
        latency_ms=response.latency_ms,
    ))

    background_tasks.add_task(
        _run_verification_background, request_id, req.prompt, req.context, response, tier,
    )

    return RoutedCompletion(
        response=response,
        complexity_tier=tier,
        routing_reason=reason,
    )


@app.get("/v1/models")
def models():
    return [m.model_dump() for m in list_models()]


@app.get("/v1/stats")
def stats():
    return get_stats()


@app.put("/v1/routing-config")
def update_routing_config(config: RoutingConfig):
    set_routing_config(config)
    # Persist to disk too, so the change survives a restart, not just the
    # current process — the whole point is "no redeploy needed."
    from src.config import ROUTING_CONFIG_PATH
    import yaml
    with open(ROUTING_CONFIG_PATH, "w") as f:
        yaml.safe_dump(config.model_dump(), f, sort_keys=False)
    return {"status": "updated", "config": config.model_dump()}


@app.get("/v1/routing-config")
def read_routing_config():
    return get_routing_config().model_dump()


@app.get("/healthz")
def healthz():
    return {"status": "ok"}
