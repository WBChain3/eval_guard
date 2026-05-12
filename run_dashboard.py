"""
Entry point for the eval-guard Streamlit dashboard.

Launch with:
    streamlit run run_dashboard.py

By default Streamlit serves on http://localhost:8501.
"""

from eval_guard.dashboard import render

render()
