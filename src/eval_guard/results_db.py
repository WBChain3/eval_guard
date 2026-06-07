# SQLite is single-file and single-user. If we ever add multi-node runs, swap this for Postgres.
import json
import sqlite3
from datetime import UTC, datetime


def init_db(path: str = "eval_guard.db") -> sqlite3.Connection:
    """Create the results table if it doesn't exist and return the connection."""
    conn = sqlite3.connect(path)
    # Metadata is JSON-in-TEXT because SQLite has no native dict column.
    conn.execute("""
        CREATE TABLE IF NOT EXISTS results (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            model       TEXT NOT NULL,
            benchmark   TEXT NOT NULL,
            score       REAL NOT NULL,
            latency_ms  REAL,
            metadata    TEXT,
            run_at      TEXT NOT NULL
        )
    """)
    conn.commit()
    return conn


# UTC isoformat so dashboards don't guess the timezone.
def write_result(
    conn: sqlite3.Connection,
    model: str,
    benchmark: str,
    score: float,
    latency_ms: float | None,
    metadata: dict | None = None,
) -> None:
    """Insert a single benchmark result row."""
    conn.execute(
        """
        INSERT INTO results (model, benchmark, score, latency_ms, metadata, run_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            model,
            benchmark,
            score,
            latency_ms,
            json.dumps(metadata) if metadata else None,
            datetime.now(UTC).isoformat(),
        ),
    )
    conn.commit()


def read_results(
    conn: sqlite3.Connection,
    model: str | None = None,
    benchmark: str | None = None,
) -> list[dict]:
    """Query results, optionally filtered by model and/or benchmark."""
    # Building the WHERE clause manually avoids an ORM dependency.
    query = (
        "SELECT id, model, benchmark, score, latency_ms, metadata, run_at "
        "FROM results WHERE 1=1"
    )
    params: list[str] = []
    if model:
        query += " AND model = ?"
        params.append(model)
    if benchmark:
        query += " AND benchmark = ?"
        params.append(benchmark)
    query += " ORDER BY run_at DESC"
    rows = conn.execute(query, params).fetchall()
    return [
        {
            "id": row[0],
            "model": row[1],
            "benchmark": row[2],
            "score": row[3],
            "latency_ms": row[4],
            "metadata": json.loads(row[5]) if row[5] else None,
            "run_at": row[6],
        }
        for row in rows
    ]


def get_trend(
    conn: sqlite3.Connection,
    benchmark: str,
    model: str,
    n: int = 10,
) -> list[dict]:
    """Return the *n* most recent scores for a given benchmark and model.

    Results are ordered newest-first so the caller can easily compare the
    latest run against earlier ones.

    Args:
        conn: Active SQLite connection.
        benchmark: Benchmark key (e.g. ``"factuality"``).
        model: Model tag (e.g. ``"llama3.1:8b"``).
        n: Maximum number of rows to return.

    Returns:
        List of dicts with keys ``run_at`` and ``score``.
    """
    rows = conn.execute(
        """
        SELECT run_at, score
        FROM results
        WHERE benchmark = ? AND model = ?
        ORDER BY run_at DESC
        LIMIT ?
        """,
        (benchmark, model, n),
    ).fetchall()
    return [{"run_at": row[0], "score": row[1]} for row in rows]
