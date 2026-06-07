import sqlite3

import pandas as pd
import pytest

from eval_guard.dashboard import load_data
from eval_guard.results_db import init_db, write_result


def test_load_data_empty_db(tmp_path):
    """An empty database yields an empty DataFrame."""
    db_path = tmp_path / "empty.db"
    conn = init_db(str(db_path))
    conn.close()
    df = load_data(str(db_path))
    assert isinstance(df, pd.DataFrame)
    assert df.empty


def test_load_data_with_rows(tmp_path):
    """Rows are loaded, run_at is datetime, and sort is ascending."""
    db_path = tmp_path / "data.db"
    conn = init_db(str(db_path))
    write_result(conn, "llama3.1:8b", "factuality", 1.0, 100.0)
    write_result(conn, "llama3.1:8b", "latency", 0.9, 50.0)
    conn.close()
    df = load_data(str(db_path))
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 2
    expected_cols = ["id", "model", "benchmark", "score", "latency_ms", "metadata", "run_at"]
    assert list(df.columns) == expected_cols
    assert pd.api.types.is_datetime64_any_dtype(df["run_at"])
    assert df["run_at"].is_monotonic_increasing


def test_load_data_metadata_json_roundtrip(tmp_path):
    """Metadata dict survives JSON serialization and DataFrame loading."""
    db_path = tmp_path / "meta.db"
    conn = init_db(str(db_path))
    write_result(conn, "m", "b", 1.0, 100.0, metadata={"key": [1, 2, 3]})
    conn.close()
    df = load_data(str(db_path))
    assert df.iloc[0]["metadata"] == {"key": [1, 2, 3]}
