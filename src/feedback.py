"""
Feedback loop: every routing failure caught by the verifier becomes a new
labeled training example, so the classifier gets stricter about the exact
kind of prompt that fooled it — this is the flywheel that makes the system
improve over time instead of staying frozen at its v1 accuracy.

Failures are appended to a JSONL file (append-only, crash-safe, diffable)
rather than written straight into the training dataset, so a bad batch of
failures can be reviewed before being folded into the next training run.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from src.config import DATA_DIR, FAILURE_LOG_PATH
from src.schemas import ComplexityTier


def log_routing_failure(
    prompt: str,
    context: str | None,
    routed_tier: ComplexityTier,
    quality_score: float,
    escalation_reason: str,
    path: Path = FAILURE_LOG_PATH,
) -> None:
    """A routing failure means the model we routed to (this tier) wasn't
    good enough — so the corrective label is the *next tier up*, not
    necessarily tier_3. This keeps the feedback loop from over-correcting
    everything straight to the most expensive tier."""
    tier_order = [ComplexityTier.TIER_1_SIMPLE, ComplexityTier.TIER_2_MODERATE, ComplexityTier.TIER_3_COMPLEX]
    current_idx = tier_order.index(routed_tier)
    corrected_tier = tier_order[min(current_idx + 1, len(tier_order) - 1)]

    record = {
        "prompt": prompt,
        "context": context,
        "originally_routed_tier": routed_tier.value,
        "corrected_tier": corrected_tier.value,
        "quality_score": quality_score,
        "escalation_reason": escalation_reason,
        "logged_at": datetime.now(timezone.utc).isoformat(),
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def load_failures(path: Path = FAILURE_LOG_PATH) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def fold_failures_into_dataset(
    dataset_path: Path = DATA_DIR / "labeled_prompts.json",
    failures_path: Path = FAILURE_LOG_PATH,
) -> int:
    """Merges accumulated routing failures into the training dataset as new
    examples labeled with the corrected tier, then clears the failure log.
    Intended to run on a schedule (e.g. weekly via cron / GH Actions) ahead
    of the next `python -m src.train_classifier` run."""
    failures = load_failures(failures_path)
    if not failures:
        return 0

    with open(dataset_path) as f:
        dataset = json.load(f)

    next_idx = len(dataset) + 1
    for failure in failures:
        dataset.append({
            "id": f"feedback-{next_idx:05d}",
            "prompt": failure["prompt"],
            "context": failure["context"],
            "complexity_tier": failure["corrected_tier"],
        })
        next_idx += 1

    with open(dataset_path, "w") as f:
        json.dump(dataset, f, indent=2)

    failures_path.write_text("")  # clear the log now that it's folded in
    return len(failures)


if __name__ == "__main__":
    n = fold_failures_into_dataset()
    print(f"Folded {n} routing failures into the training dataset. "
          f"Run `python -m src.train_classifier` to retrain.")
