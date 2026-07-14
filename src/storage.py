"""
SQLite logging. Every request gets one row: the full audit trail needed for
the cost dashboard and for reconstructing "why did we route this the way we
did" after the fact.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path

from src.config import DB_PATH
from src.schemas import RequestLogRow

SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    request_id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    prompt_hash TEXT NOT NULL,
    complexity_tier TEXT NOT NULL,
    routed_model_id TEXT NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cost_usd REAL NOT NULL,
    baseline_cost_usd REAL NOT NULL,
    latency_ms REAL NOT NULL,
    quality_score REAL,
    escalated INTEGER NOT NULL DEFAULT 0,
    escalation_reason TEXT
);
"""


@contextmanager
def get_connection(db_path: Path = DB_PATH):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH) -> None:
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA)


def log_request(row: RequestLogRow, db_path: Path = DB_PATH) -> None:
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute(
            """INSERT OR REPLACE INTO requests
               (request_id, timestamp, prompt_hash, complexity_tier, routed_model_id,
                input_tokens, output_tokens, cost_usd, baseline_cost_usd, latency_ms,
                quality_score, escalated, escalation_reason)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                row.request_id, row.timestamp, row.prompt_hash, row.complexity_tier.value,
                row.routed_model_id, row.input_tokens, row.output_tokens, row.cost_usd,
                row.baseline_cost_usd, row.latency_ms, row.quality_score,
                int(row.escalated), row.escalation_reason,
            ),
        )


def update_quality_score(request_id: str, quality_score: float, escalated: bool,
                          escalation_reason: str | None, db_path: Path = DB_PATH) -> None:
    """Called by the async verifier once it has a judge score, since that
    happens after the request row was already written."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute(
            """UPDATE requests SET quality_score = ?, escalated = ?, escalation_reason = ?
               WHERE request_id = ?""",
            (quality_score, int(escalated), escalation_reason, request_id),
        )


def get_all_requests(db_path: Path = DB_PATH) -> list[sqlite3.Row]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        return list(conn.execute("SELECT * FROM requests ORDER BY timestamp DESC").fetchall())


def get_stats(db_path: Path = DB_PATH) -> dict:
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            """SELECT COUNT(*) as n, SUM(cost_usd) as total_cost,
                      SUM(baseline_cost_usd) as total_baseline_cost,
                      AVG(quality_score) as avg_quality,
                      SUM(escalated) as total_escalated
               FROM requests"""
        ).fetchone()
        by_tier = conn.execute(
            """SELECT routed_model_id, COUNT(*) as n, SUM(cost_usd) as cost
               FROM requests GROUP BY routed_model_id"""
        ).fetchall()

    n = row["n"] or 0
    total_cost = row["total_cost"] or 0.0
    total_baseline_cost = row["total_baseline_cost"] or 0.0
    savings_pct = (
        (total_baseline_cost - total_cost) / total_baseline_cost * 100
        if total_baseline_cost > 0 else 0.0
    )

    return {
        "total_requests": n,
        "total_cost_usd": total_cost,
        "total_baseline_cost_usd": total_baseline_cost,
        "savings_usd": total_baseline_cost - total_cost,
        "savings_pct": savings_pct,
        "avg_quality_score": row["avg_quality"] or 0.0,
        "escalation_rate_pct": ((row["total_escalated"] or 0) / n * 100) if n else 0.0,
        "routing_distribution": {r["routed_model_id"]: r["n"] for r in by_tier},
        "cost_by_model": {r["routed_model_id"]: r["cost"] for r in by_tier},
    }
