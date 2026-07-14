# LLM Cost Autopilot

A routing layer that sits in front of multiple LLM providers, classifies
each incoming request's complexity, sends it to the cheapest model that
can plausibly handle it, and continuously checks — asynchronously, out of
the request path — whether that routing decision was actually correct.

## The headline number (from an included simulated run)

```
Total requests:        500
Actual cost:           $0.67
Cost if all on GPT-4o: $0.93
Cost savings:          27.9%   ($0.26 saved)
Avg quality score:     4.39 / 5  (LLM-as-judge agreement vs. top-tier model)
Escalation rate:       8.4%
```

**Read this number honestly, not as a finished result.** It comes from
`python -m src.simulate_load`, which runs prompts through the *real*
classifier and routing config but synthesizes token counts and quality
scores instead of hitting live provider APIs (see "What's real vs.
simulated" below). It's the right shape of number this system is built to
produce, populated with placeholder data until you point it at live
traffic.

Also worth noting plainly: in this simulated run, the classifier routed
everything to either the cheapest tier or the most expensive tier — none
of the 500 requests landed on the middle tier (`gpt-4o-mini`). That's a
real limitation of the v1 classifier (86% held-out accuracy, and it leans
toward under-classifying moderate-complexity prompts as simple — see
Known Limitations), not a bug in the routing logic. It's also exactly the
kind of gap the async verifier and feedback loop exist to correct over
time.

## Architecture

```
src/schemas.py             typed models shared across every module
src/model_registry.py      cost/latency/quality-tier registry per model
src/providers.py           unified send_request() across OpenAI/Anthropic/Ollama
src/features.py            interpretable feature extraction for the classifier
src/complexity_classifier.py  inference wrapper (trained model, or rule-based fallback)
src/train_classifier.py    trains the tier classifier on data/labeled_prompts.json
src/generate_dataset.py    generates the seed labeled training set
src/routing.py             tier -> model lookup, hot-swappable via routing_config.yaml
src/verifier.py            async LLM-as-judge quality check + escalation decision
src/feedback.py            folds routing failures back into the training set
src/storage.py             SQLite audit log + cost-savings aggregation
src/api.py                 FastAPI service (the only thing callers talk to)
src/simulate_load.py       generates realistic demo traffic without live API calls
dashboard/streamlit_app.py cost & quality dashboard
```

Every module boundary passes typed Pydantic models (`src/schemas.py`), so a
classifier output that doesn't match what the router expects fails loudly
at construction time — not three requests later as a mysterious KeyError
in the cost dashboard.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in OPENAI_API_KEY / ANTHROPIC_API_KEY at minimum
```

Generate the seed training data and train the classifier:

```bash
python -m src.generate_dataset      # writes data/labeled_prompts.json (~840 examples)
python -m src.train_classifier      # trains + saves models/complexity_classifier.joblib
```

Run the API:

```bash
uvicorn src.api:app --reload
```

Try it:

```bash
curl -X POST http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Extract the invoice number from this email."}'

curl http://localhost:8000/v1/stats
curl http://localhost:8000/v1/models
```

See the dashboard (works off the bundled simulated data even with no API
keys configured):

```bash
streamlit run dashboard/streamlit_app.py
```

## What's real vs. simulated in this repo

This was built and validated without live OpenAI/Anthropic/Ollama access,
so be clear-eyed about what's been exercised end-to-end vs. what's
structurally correct but unverified against a live model:

- **Real and tested:** feature extraction, the classifier (trained, 86.3%
  held-out accuracy), the routing map, cost math, the SQLite audit log,
  the FastAPI endpoints (`/v1/models`, `/v1/stats`, `/v1/routing-config`,
  `/healthz`), and the feedback-loop tier-correction logic. 13 unit tests
  in `tests/` cover all of this with no network calls.
- **Structurally complete, needs a live key to validate:** `src/providers.py`
  (the actual OpenAI/Anthropic/Ollama calls), `src/verifier.py`'s
  LLM-as-judge scoring, and the `/v1/completions` endpoint end-to-end.
  These follow the same patterns as the (verified) Model Regression
  Detection project, but confirm they parse real response shapes correctly
  before relying on them — provider SDKs change response fields sometimes.
- **`src/simulate_load.py`** exists specifically to give you a working
  dashboard and a defensible-shaped cost number before you've wired up
  real keys. Once you have them, write a `src/run_load_test.py` with the
  same structure but calling `providers.send_request` for real, and you'll
  get the same dashboard populated with actual numbers.

## Adding models to the registry

Edit `src/model_registry.py`. Pricing is illustrative as of this project's
build date — **refresh it against each provider's current pricing page
before trusting any cost-savings number**, since that's the whole
number this project's story depends on.

## Adjusting the routing map

Edit `routing_config.yaml` directly, or `PUT /v1/routing-config` at
runtime (persists back to the YAML file too, so it survives a restart —
this is what "no redeploy needed" means in practice):

```yaml
tier_to_model:
  tier_1_simple: llama3-8b-local
  tier_2_moderate: gpt-4o-mini
  tier_3_complex: gpt-4o
verifier_model_id: gpt-4o
escalation_quality_threshold: 3.5
escalation_enabled: true
```

## The feedback flywheel

1. Every request gets classified, routed, and logged.
2. In the background, the verifier re-runs the same prompt on the
   top-tier model and scores agreement (1-5) with the cheap model's output.
3. If agreement falls below `escalation_quality_threshold`, it's logged as
   a routing failure to `data/routing_failures.jsonl`, tagged with the
   *next tier up* (not automatically tier 3 — see `src/feedback.py`) as
   the corrected label.
4. On a schedule (weekly, via the `retrain-worker` service in
   `docker-compose.yml`, or manually), `python -m src.feedback` folds those
   failures into `data/labeled_prompts.json`, and `python -m src.train_classifier`
   retrains on the enlarged set.

This is what makes the system get stricter about its own specific blind
spots over time, instead of staying frozen at v1 accuracy forever.

## Known limitations (read before treating this as production-ready)

- **Tier-1/tier-2 boundary confusion.** The confusion matrix from training
  shows most classifier error is between "simple" and "moderate" — tier 3
  is cleanly separated (100% precision/recall in the last training run),
  but a meaningful share of moderate requests (summarization,
  classification) get misrouted to the cheapest tier. This directly
  explains why `gpt-4o-mini` saw zero traffic in the bundled simulated
  run. The rule-based fallback and the feedback loop both exist because
  of exactly this kind of gap — but don't assume it's closed until you've
  looked at your own traffic's confusion matrix.
- **The seed training dataset is template-generated, not individually
  hand-labeled** (see the docstring in `src/generate_dataset.py`). It's a
  reasonable v1 bootstrap anchored to the spec's tier definitions, but per
  this project's own design philosophy (labels should come from real
  failures, not synthetic variety), treat it as a starting point the
  feedback loop is meant to correct, not ground truth to defend.
- **Escalation is async/post-hoc in this implementation**, not a
  synchronous "retry within the same request" — see the design note at
  the top of `src/verifier.py` for what to change if your use case needs
  the client to wait briefly for a real-time escalated response instead.
- **Local Ollama pricing is set to $0 API cost** in the registry, which is
  accurate for API cost but ignores the actual compute/hosting cost of
  running Llama 3 8B yourself — factor that in separately if you're
  presenting the savings number externally.

## Docker

```bash
docker compose up --build
```

Brings up the API (`:8000`), the dashboard (`:8501`), an Ollama container
for local tier-1 inference, and a `retrain-worker` that folds feedback and
retrains weekly. Pull a local model into Ollama once it's running:

```bash
docker compose exec ollama ollama pull llama3:8b
```

## Tests

```bash
pytest tests/ -v
```

13 tests covering feature extraction, the rule-based classifier fallback,
cost math, and the feedback loop's tier-correction logic — all pure-logic,
no API keys or network access required.
