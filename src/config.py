"""
Central configuration, entirely env-driven so the same image runs in dev/CI/
prod with different keys and thresholds without a rebuild.
"""
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
DB_PATH = Path(os.environ.get("DB_PATH", str(ROOT_DIR / "autopilot.db")))
ROUTING_CONFIG_PATH = ROOT_DIR / "routing_config.yaml"
CLASSIFIER_PATH = MODELS_DIR / "complexity_classifier.joblib"
FAILURE_LOG_PATH = DATA_DIR / "routing_failures.jsonl"

# --- Provider API keys -------------------------------------------------------
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")

# --- Async verifier -----------------------------------------------------------
VERIFICATION_ENABLED = os.environ.get("VERIFICATION_ENABLED", "true").lower() == "true"
VERIFICATION_SAMPLE_RATE = float(os.environ.get("VERIFICATION_SAMPLE_RATE", "1.0"))  # fraction of requests verified
ESCALATION_LATENCY_BUDGET_MS = float(os.environ.get("ESCALATION_LATENCY_BUDGET_MS", "8000"))

# --- API ----------------------------------------------------------------------
API_HOST = os.environ.get("API_HOST", "0.0.0.0")
API_PORT = int(os.environ.get("API_PORT", "8000"))
