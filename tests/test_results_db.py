

from eval_guard.results_db import get_trend, init_db, read_results, write_result


def test_init_db_creates_schema(tmp_path):
    """init_db creates the results table with correct columns."""
    db_path = tmp_path / "test.db"
    conn = init_db(str(db_path))
    cursor = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='results'")
    assert cursor.fetchone() is not None
    # Verify expected columns exist.
    cursor = conn.execute("PRAGMA table_info(results)")
    columns = {row[1] for row in cursor.fetchall()}
    assert {"id", "model", "benchmark", "score", "latency_ms", "metadata", "run_at"} <= columns
    conn.close()


def test_write_and_read_roundtrip(tmp_path):
    """Writing a result and reading it back preserves all fields."""
    db_path = tmp_path / "test.db"
    conn = init_db(str(db_path))

    write_result(
        conn,
        model="llama3.1:8b",
        benchmark="factuality",
        score=0.8,
        latency_ms=1234.5,
        metadata={"foo": "bar"},
    )
    rows = read_results(conn)
    assert len(rows) == 1
    row = rows[0]
    assert row["model"] == "llama3.1:8b"
    assert row["benchmark"] == "factuality"
    assert row["score"] == 0.8
    assert row["latency_ms"] == 1234.5
    assert row["metadata"] == {"foo": "bar"}
    assert "run_at" in row
    conn.close()


def test_read_results_filter_by_model(tmp_path):
    """Filtering by model returns only matching rows."""
    db_path = tmp_path / "test.db"
    conn = init_db(str(db_path))
    write_result(conn, "model-a", "factuality", 1.0, 100.0)
    write_result(conn, "model-b", "factuality", 0.5, 200.0)
    rows = read_results(conn, model="model-a")
    assert len(rows) == 1
    assert rows[0]["model"] == "model-a"
    conn.close()


def test_read_results_filter_by_benchmark(tmp_path):
    """Filtering by benchmark returns only matching rows."""
    db_path = tmp_path / "test.db"
    conn = init_db(str(db_path))
    write_result(conn, "m", "factuality", 1.0, 100.0)
    write_result(conn, "m", "latency", 0.9, 50.0)
    rows = read_results(conn, benchmark="latency")
    assert len(rows) == 1
    assert rows[0]["benchmark"] == "latency"
    conn.close()


def test_metadata_none(tmp_path):
    """Writing with metadata=None stores NULL and reads back as None."""
    db_path = tmp_path / "test.db"
    conn = init_db(str(db_path))
    write_result(conn, "m", "b", 1.0, 100.0, metadata=None)
    rows = read_results(conn)
    assert rows[0]["metadata"] is None
    conn.close()


def test_order_desc_by_run_at(tmp_path):
    """Rows are returned newest first."""
    db_path = tmp_path / "test.db"
    conn = init_db(str(db_path))
    write_result(conn, "m", "b", 1.0, 100.0)
    write_result(conn, "m", "b", 0.5, 200.0)
    rows = read_results(conn)
    assert rows[0]["score"] == 0.5
    assert rows[1]["score"] == 1.0
    conn.close()


def test_get_trend_returns_recent_scores(tmp_path):
    """get_trend returns the n most recent scores for a benchmark/model pair."""
    db_path = tmp_path / "test.db"
    conn = init_db(str(db_path))
    write_result(conn, "model-x", "factuality", 0.9, 100.0)
    write_result(conn, "model-x", "factuality", 0.8, 110.0)
    write_result(conn, "model-x", "factuality", 0.7, 120.0)
    trend = get_trend(conn, "factuality", "model-x", n=2)
    assert len(trend) == 2
    assert trend[0]["score"] == 0.7
    assert trend[1]["score"] == 0.8
    conn.close()


def test_get_trend_filters_by_benchmark_and_model(tmp_path):
    """get_trend ignores rows for different benchmarks or models."""
    db_path = tmp_path / "test.db"
    conn = init_db(str(db_path))
    write_result(conn, "model-a", "factuality", 1.0, 100.0)
    write_result(conn, "model-a", "latency", 0.5, 50.0)
    write_result(conn, "model-b", "factuality", 0.6, 80.0)
    trend = get_trend(conn, "factuality", "model-a", n=5)
    assert len(trend) == 1
    assert trend[0]["score"] == 1.0
    conn.close()


def test_get_trend_empty_db(tmp_path):
    """get_trend on an empty table returns an empty list."""
    db_path = tmp_path / "test.db"
    conn = init_db(str(db_path))
    trend = get_trend(conn, "factuality", "model-x", n=5)
    assert trend == []
    conn.close()
