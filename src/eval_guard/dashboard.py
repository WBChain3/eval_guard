"""Streamlit dashboard that visualizes benchmark results from the SQLite database.

Chart descriptions are written in plain English rather than technical terms so
that non-technical stakeholders (product managers, QA reviewers, deployment
engineers) can understand what each benchmark measures at a glance.

No write operations are performed — the dashboard is read-only.
No auto-refresh or live polling — the user reloads the page to see new data.
"""


import pandas as pd
import streamlit as st

from eval_guard.results_db import init_db, read_results

# Default DB path relative to project root.
DEFAULT_DB = "eval_guard.db"

# Labels and descriptions for each benchmark, keyed by the value stored in
# the `benchmark` column.
BENCHMARK_INFO: dict[str, dict[str, str]] = {
    "factuality": {
        "label": "Factuality",
        "description": (
            "Checks whether the model gives correct factual answers to "
            "straightforward questions about geography, science, and math."
        ),
    },
    "consistency": {
        "label": "Consistency",
        "description": (
            "Measures whether the model gives similar answers when the same "
            "question is asked in several different ways."
        ),
    },
    "context_adherence": {
        "label": "Context Adherence",
        "description": (
            "Tests whether the model admits it does not know the answer when "
            "the information is not present in the provided text, rather than "
            "making something up."
        ),
    },
    "latency": {
        "label": "Latency",
        "description": (
            "Measures how fast the model generates tokens and how much GPU "
            "memory it uses. This is an infrastructure health metric, not a "
            "quality metric."
        ),
    },
}


def load_data(db_path: str) -> pd.DataFrame:
    """Load all results from the SQLite database into a DataFrame.

    Uses read_results from results_db.py with no filters to get all rows.
    Converts run_at to datetime and sorts ascending so line charts render
    left-to-right chronologically.
    """
    conn = init_db(db_path)
    rows = read_results(conn)
    conn.close()

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df["run_at"] = pd.to_datetime(df["run_at"])
    df = df.sort_values("run_at")
    return df


def render() -> None:
    """Main render function called by the streamlit entry point.

    Loads data, renders filters, then draws one line chart per benchmark.
    """
    st.set_page_config(
        page_title="eval-guard Dashboard",
        layout="wide",
    )
    st.title("eval-guard Dashboard")

    # --- Sidebar actions ---
    if st.sidebar.button("Refresh"):
        st.rerun()

    df = load_data(DEFAULT_DB)

    if df.empty:
        st.info(
            "No benchmark results found in the database. "
            "Run `python run_eval.py --model <model> --benchmark all` first."
        )
        return

    # --- Model selector ---
    models: list[str] = sorted(df["model"].unique().tolist())
    selected_model = st.sidebar.selectbox(
        "Model",
        options=models,
        index=0,
    )

    # --- Date range filter ---
    min_date = df["run_at"].min().date()
    max_date = df["run_at"].max().date()
    col1, col2 = st.sidebar.columns(2)
    with col1:
        start_date = st.date_input("From", value=min_date, min_value=min_date, max_value=max_date)
    with col2:
        end_date = st.date_input("To", value=max_date, min_value=min_date, max_value=max_date)

    # Filter data
    mask = (
        (df["model"] == selected_model)
        & (df["run_at"].dt.date >= start_date)
        & (df["run_at"].dt.date <= end_date)
    )
    filtered = df[mask].copy()

    if filtered.empty:
        st.warning("No data for the selected model and date range.")
        return

    # --- Export ---
    csv = filtered.to_csv(index=False).encode("utf-8")
    st.sidebar.download_button(
        label="Download CSV",
        data=csv,
        file_name=f"eval_guard_{selected_model}_{start_date}_{end_date}.csv",
        mime="text/csv",
    )

    # --- Charts ---
    benchmarks_in_data: list[str] = sorted(filtered["benchmark"].unique().tolist())

    for bm in BENCHMARK_INFO:
        info = BENCHMARK_INFO[bm]

        if bm not in benchmarks_in_data:
            st.subheader(info["label"])
            st.caption(info["description"])
            st.info("No data for this benchmark in the selected range.")
            continue

        bm_df = filtered[filtered["benchmark"] == bm].copy()
        st.subheader(info["label"])
        st.caption(info["description"])

        # Only show chart if we have data, streamlit line_chart handles 1+ rows
        if bm_df.empty:
            st.info("No data for this benchmark in the selected range.")
        else:
            chart_data = bm_df[["run_at", "score"]].set_index("run_at")
            st.line_chart(chart_data)
