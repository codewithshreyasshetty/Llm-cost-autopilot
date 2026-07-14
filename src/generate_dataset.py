"""
Generates the seed labeled dataset for the complexity classifier.

These 200+ examples are template-generated across varied subjects rather
than individually hand-typed, but every template is anchored to the tier
definitions from the spec and reviewed for fit — this is a *starter*
dataset meant to bootstrap the routing skeleton, not a finished ground
truth. The real feedback loop (src/feedback.py) is what should grow and
correct this set from actual routing failures over time; treat this file
as v1, not gospel.

Run: python -m src.generate_dataset
"""
from __future__ import annotations

import json
import random

from src.config import DATA_DIR

random.seed(42)

TOPICS = [
    "the Q3 sales report", "our onboarding email", "the customer support transcript",
    "this product review", "the meeting notes", "our pricing page", "the API changelog",
    "this job posting", "the user feedback survey", "our refund policy", "the bug report",
    "this contract clause", "the marketing copy", "our shipping policy", "the incident report",
    "this resume", "the release notes", "our privacy policy", "the churn analysis",
    "this customer email",
]

# --- Tier 1: reformatting, extraction, basic Q&A from provided context -----
TIER_1_TEMPLATES = [
    "Extract the email address and phone number from {topic}.",
    "Reformat {topic} into a bulleted list.",
    "What is the total amount mentioned in {topic}?",
    "Convert {topic} to uppercase.",
    "Pull out all the dates mentioned in {topic}.",
    "Given {topic}, what is the customer's name?",
    "Extract all product names mentioned in {topic}.",
    "Rewrite {topic} in title case.",
    "What is the ticket number in {topic}?",
    "List the email addresses found in {topic}, nothing else.",
    "Given {topic}, answer: what date was it sent?",
    "Extract the shipping address from {topic}.",
    "What is the invoice number in {topic}?",
    "Format {topic} as a CSV with two columns: field, value.",
    "Given {topic}, what price is quoted?",
]

# --- Tier 2: summarization, classification, structured analysis ------------
TIER_2_TEMPLATES = [
    "Summarize {topic} in 2-3 sentences.",
    "Classify {topic} as positive, negative, or neutral in tone.",
    "Categorize {topic} into one of: billing, technical, account, general.",
    "Summarize the key points of {topic} as a bulleted list.",
    "Given {topic}, identify the main complaint and the requested resolution.",
    "Provide a structured summary of {topic} with fields: summary, category, urgency.",
    "Classify the sentiment of {topic} and give a one-line justification.",
    "Summarize {topic} for a non-technical audience in under 100 words.",
    "Break down {topic} into its component sections and summarize each in one sentence.",
    "Given {topic}, tag it with all applicable categories from a fixed list of 5 tags.",
    "Summarize {topic} and flag whether it requires urgent follow-up.",
    "Classify {topic} by department: sales, support, engineering, or legal.",
    "Provide a one-paragraph executive summary of {topic}.",
    "Given {topic}, extract the structured fields: issue, sentiment, priority, next_step.",
]

# --- Tier 3: multi-step reasoning, creative generation, nuanced judgment ----
TIER_3_TEMPLATES = [
    "Analyze {topic} and explain the trade-offs between two possible responses, then recommend one.",
    "Write a short story inspired by the themes in {topic}.",
    "Given {topic}, first identify the underlying root cause, then propose three possible fixes, "
    "and finally recommend the best one with reasoning.",
    "Compare {topic} against industry best practices and critique where it falls short.",
    "Brainstorm five creative marketing angles based on {topic}.",
    "Evaluate {topic} for potential legal risk and explain your reasoning step by step.",
    "Given {topic}, imagine you are the customer — write a response you'd want to receive, "
    "and explain why it addresses the emotional subtext, not just the literal request.",
    "Analyze {topic} for internal inconsistencies, then draft a revised version that resolves them.",
    "Given {topic}, evaluate whether the tone is appropriate for the audience and explain your judgment, "
    "considering at least two alternative interpretations.",
    "Compose a nuanced apology email based on {topic} that acknowledges fault without admitting legal liability.",
    "First summarize {topic}, then critique the summary for bias, then produce an improved, "
    "balanced version.",
    "Given {topic}, weigh the pros and cons of escalating versus de-escalating the situation, "
    "and justify a recommendation given ambiguous information.",
    "Write a creative analogy that explains {topic} to a five-year-old, then explain why that "
    "analogy works pedagogically.",
]

TIER_LABELS = {
    "tier_1_simple": TIER_1_TEMPLATES,
    "tier_2_moderate": TIER_2_TEMPLATES,
    "tier_3_complex": TIER_3_TEMPLATES,
}


def generate_dataset() -> list[dict]:
    examples = []
    idx = 0
    for tier, templates in TIER_LABELS.items():
        for template in templates:
            for topic in TOPICS:
                idx += 1
                prompt = template.format(topic=topic)
                has_context = random.random() < 0.4
                examples.append({
                    "id": f"ex-{idx:04d}",
                    "prompt": prompt,
                    "context": "Attached document contents..." if has_context else None,
                    "complexity_tier": tier,
                })
    random.shuffle(examples)
    return examples


def main():
    dataset = generate_dataset()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DATA_DIR / "labeled_prompts.json"
    with open(out_path, "w") as f:
        json.dump(dataset, f, indent=2)
    print(f"Generated {len(dataset)} labeled examples -> {out_path}")
    from collections import Counter
    counts = Counter(e["complexity_tier"] for e in dataset)
    for tier, count in counts.items():
        print(f"  {tier}: {count}")


if __name__ == "__main__":
    main()
