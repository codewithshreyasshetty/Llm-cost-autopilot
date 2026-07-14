"""
Trains the complexity classifier on the labeled dataset.

Simple logistic regression on interpretable features (see src/features.py) —
per the spec, this is a routing skeleton, not a state-of-the-art classifier.
80%+ held-out accuracy is the bar for v1; beyond that, the async verifier
and feedback loop are what actually keep quality honest in production.

Run: python -m src.train_classifier
"""
from __future__ import annotations

import json

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import CLASSIFIER_PATH, DATA_DIR
from src.features import FEATURE_NAMES, extract_features, features_to_vector


def load_labeled_dataset() -> list[dict]:
    path = DATA_DIR / "labeled_prompts.json"
    if not path.exists():
        raise FileNotFoundError(
            f"No labeled dataset at {path}. Run `python -m src.generate_dataset` first."
        )
    with open(path) as f:
        return json.load(f)


def build_training_matrix(examples: list[dict]) -> tuple[np.ndarray, list[str]]:
    X, y = [], []
    for ex in examples:
        feats = extract_features(ex["prompt"], ex.get("context"))
        X.append(features_to_vector(feats))
        y.append(ex["complexity_tier"])
    return np.array(X), y


def train(model_type: str = "random_forest") -> dict:
    examples = load_labeled_dataset()
    X, y = build_training_matrix(examples)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    if model_type == "logistic_regression":
        clf = LogisticRegression(max_iter=1000, multi_class="multinomial")
    else:
        clf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)

    clf.fit(X_train_scaled, y_train)
    y_pred = clf.predict(X_test_scaled)

    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred, labels=sorted(set(y)))
    accuracy = report["accuracy"]

    print(f"Held-out accuracy: {accuracy:.3f}")
    print(classification_report(y_test, y_pred))
    print("Confusion matrix (rows=actual, cols=predicted), labels:", sorted(set(y)))
    print(cm)

    CLASSIFIER_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": clf, "scaler": scaler, "feature_names": FEATURE_NAMES}, CLASSIFIER_PATH)
    print(f"Saved classifier -> {CLASSIFIER_PATH}")

    return {"accuracy": accuracy, "report": report, "confusion_matrix": cm.tolist()}


if __name__ == "__main__":
    train()
