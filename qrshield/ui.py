"""Shared pieces for the web pages."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from .detector import Detector

ROOT = Path(__file__).resolve().parents[1]


@st.cache_resource(show_spinner="Loading the model…")
def get_detector() -> Detector:
    return Detector()


@st.cache_data
def load_report(name: str, modified: float) -> dict:
    return json.loads((ROOT / "reports" / name).read_text())


def report(name: str) -> dict:
    path = ROOT / "reports" / name
    if not path.exists():
        st.error("Run the training and evaluation scripts first. The README lists them.", title="No results yet")
        st.stop()
    return load_report(name, path.stat().st_mtime)


def colors() -> dict[str, str]:
    dark = st.context.theme.type == "dark"
    return {
        "blue": "#338ced" if dark else "#257de0", "orange": "#e76624" if dark else "#f47230",
        "aqua": "#00a888" if dark else "#00b894", "red": "#eb6263" if dark else "#ec4647",
        "muted": "#9c9c9c" if dark else "#666666", "ink": "#efefef" if dark else "#191919",
    }
