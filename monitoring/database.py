"""
SQLite based usage logging for the Enterprise Knowledge Assistant.
"""

import sqlite3
from pathlib import Path
from datetime import datetime


DB_PATH = Path("data/knowledge_assistant.db")
DB_PATH.parent.mkdir(parents=True, exist_ok=True)


def _connect():
    return sqlite3.connect(str(DB_PATH))


def init_db():
    """Create the usage_logs table if it does not exist."""
    conn = _connect()
    cursor = conn.cursor()

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS usage_logs (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            request_id      TEXT,
            timestamp       TEXT,
            provider        TEXT,
            model           TEXT,
            intent          TEXT,
            question        TEXT,
            input_tokens    INTEGER,
            output_tokens   INTEGER,
            total_tokens    INTEGER,
            input_cost      REAL,
            output_cost     REAL,
            total_cost      REAL,
            latency_ms      REAL,
            retrieval_score REAL
        )
        """
    )

    conn.commit()
    conn.close()


def log_usage(record: dict):
    """Insert one usage record. Missing keys default to None/0."""
    init_db()

    conn = _connect()
    cursor = conn.cursor()

    cursor.execute(
        """
        INSERT INTO usage_logs (
            request_id, timestamp, provider, model, intent, question,
            input_tokens, output_tokens, total_tokens,
            input_cost, output_cost, total_cost,
            latency_ms, retrieval_score
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            record.get("request_id"),
            record.get("timestamp", datetime.utcnow().isoformat()),
            record.get("provider"),
            record.get("model"),
            record.get("intent"),
            record.get("question"),
            record.get("input_tokens", 0),
            record.get("output_tokens", 0),
            record.get("total_tokens", 0),
            record.get("input_cost", 0.0),
            record.get("output_cost", 0.0),
            record.get("total_cost", 0.0),
            record.get("latency_ms", 0.0),
            record.get("retrieval_score", 0.0),
        ),
    )

    conn.commit()
    conn.close()


def fetch_all(limit: int = 100):
    """Return recent usage rows as list of dicts (newest first)."""
    init_db()

    conn = _connect()
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute(
        "SELECT * FROM usage_logs ORDER BY id DESC LIMIT ?",
        (limit,),
    )

    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows


def get_summary():
    """Return aggregate totals across all requests."""
    init_db()

    conn = _connect()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT
            COUNT(*)                       AS total_requests,
            COALESCE(SUM(total_tokens), 0) AS total_tokens,
            COALESCE(SUM(total_cost), 0)   AS total_cost,
            COALESCE(AVG(latency_ms), 0)   AS avg_latency_ms
        FROM usage_logs
        """
    )

    row = cursor.fetchone()
    conn.close()

    return {
        "total_requests": row[0],
        "total_tokens": row[1],
        "total_cost": row[2],
        "avg_latency_ms": row[3],
    }