"""
Unified model interface. Every provider's SDK has a different call shape and
a different response schema — this module is the one place that translates
"send this prompt to this model" into a standardized ModelResponse, so
nothing above this layer (router, verifier, API) needs a single if/elif on
provider name.
"""
from __future__ import annotations

import time

import httpx

from src.config import ANTHROPIC_API_KEY, OLLAMA_BASE_URL, OPENAI_API_KEY
from src.model_registry import get_model
from src.schemas import ModelResponse, Provider

_openai_client = None
_anthropic_client = None


def _get_openai_client():
    global _openai_client
    if _openai_client is None:
        from openai import AsyncOpenAI
        _openai_client = AsyncOpenAI(api_key=OPENAI_API_KEY)
    return _openai_client


def _get_anthropic_client():
    global _anthropic_client
    if _anthropic_client is None:
        from anthropic import AsyncAnthropic
        _anthropic_client = AsyncAnthropic(api_key=ANTHROPIC_API_KEY)
    return _anthropic_client


async def _send_openai(model_id: str, prompt: str, context: str | None) -> tuple[str, int, int]:
    client = _get_openai_client()
    messages = []
    if context:
        messages.append({"role": "system", "content": context})
    messages.append({"role": "user", "content": prompt})
    response = await client.chat.completions.create(model=model_id, messages=messages, temperature=0.3)
    text = response.choices[0].message.content or ""
    usage = response.usage
    return text, (usage.prompt_tokens if usage else 0), (usage.completion_tokens if usage else 0)


async def _send_anthropic(model_id: str, prompt: str, context: str | None) -> tuple[str, int, int]:
    client = _get_anthropic_client()
    response = await client.messages.create(
        model=model_id,
        max_tokens=1024,
        system=context or "",
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(block.text for block in response.content if block.type == "text")
    return text, response.usage.input_tokens, response.usage.output_tokens


async def _send_ollama(model_id: str, prompt: str, context: str | None) -> tuple[str, int, int]:
    full_prompt = f"{context}\n\n{prompt}" if context else prompt
    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={"model": model_id, "prompt": full_prompt, "stream": False},
        )
        resp.raise_for_status()
        data = resp.json()
    text = data.get("response", "")
    # Ollama reports token counts as eval_count / prompt_eval_count
    input_tokens = data.get("prompt_eval_count", len(full_prompt.split()))
    output_tokens = data.get("eval_count", len(text.split()))
    return text, input_tokens, output_tokens


_PROVIDER_DISPATCH = {
    Provider.OPENAI: _send_openai,
    Provider.ANTHROPIC: _send_anthropic,
    Provider.OLLAMA: _send_ollama,
}


async def send_request(prompt: str, model_key: str, context: str | None = None) -> ModelResponse:
    """The single entry point every caller (router, verifier, load-test
    script) uses. `model_key` is the registry key (e.g. 'gpt-4o-mini'), not
    necessarily the provider's raw model_id — cost lookup uses the registry
    entry, the actual API call uses config.model_id."""
    config = get_model(model_key)
    dispatch = _PROVIDER_DISPATCH[config.provider]

    start = time.perf_counter()
    text, input_tokens, output_tokens = await dispatch(config.model_id, prompt, context)
    latency_ms = (time.perf_counter() - start) * 1000

    cost = config.cost_for(input_tokens, output_tokens)

    return ModelResponse(
        text=text,
        model_id=model_key,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=latency_ms,
        cost_usd=cost,
    )
