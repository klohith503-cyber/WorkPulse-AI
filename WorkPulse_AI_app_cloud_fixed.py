import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import requests
import os
import time
import json
from pathlib import Path

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="WorkPulse AI | Employee Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

PROJECT_PATH = Path(__file__).resolve().parent
DATA_PATH = PROJECT_PATH / "data"
MODEL_PATH = PROJECT_PATH / "models"
DATA_PATH.mkdir(parents=True, exist_ok=True)
MODEL_PATH.mkdir(parents=True, exist_ok=True)

PASSWORD_RESET_URL = (
    "https://klohith503-cyber.github.io/"
    "WorkPulse-AI/reset-password.html"
)
SIGNUP_REDIRECT_URL = (
    "https://workpulse-ai-dulrxwxpa8a6c7keeyppdf.streamlit.app/"
)

# Existing organization: monitoring/camera remain available only here
LEGACY_ORGANIZATION_ID = "04f78ca9-ede7-490a-9fb6-210bec64e9f0"


def find_project_file(filename, folder, fallback_to_root=True):
    candidates = [folder / filename]
    if fallback_to_root:
        candidates.append(PROJECT_PATH / filename)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


# ============================================================
# 2. PROFESSIONAL DARK THEME
# ============================================================

st.markdown("""
<style>
:root { color-scheme: dark; }
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"] {
    background:#0B1220 !important;color:#E5EDF7 !important;
}
[data-testid="stHeader"] {background:rgba(11,18,32,.95)!important;}
[data-testid="stMain"] p,[data-testid="stMain"] span,
[data-testid="stMain"] label,[data-testid="stMain"] li,
[data-testid="stMain"] [data-testid="stMarkdownContainer"],
[data-testid="stMain"] [data-testid="stWidgetLabel"],
[data-testid="stMain"] [data-testid="stWidgetLabel"] p {
    color:#D6E2F0 !important;
}
[data-testid="stMain"] h1,[data-testid="stMain"] h2,
[data-testid="stMain"] h3,[data-testid="stMain"] h4 {
    color:#F1F5F9 !important;
}
[data-testid="stSidebar"] {
    background:#111C30 !important;border-right:1px solid #26364F;
}
[data-testid="stSidebar"] * {color:#E5EDF7 !important;}
.main-title {font-size:30px;font-weight:800;color:#F1F5F9;}
.subtitle {color:#94A9C4 !important;font-size:14px;}
.metric-card,[data-testid="stMetric"] {
    background:#16243A;padding:15px;border:1px solid #2A3B55;
    border-radius:12px;
}
[data-testid="stMetricLabel"] {color:#9DB2CA !important;}
[data-testid="stMetricValue"] {color:#F1F5F9 !important;}
[data-testid="stMain"] input,[data-testid="stMain"] textarea {
    background:#142238 !important;color:#F1F5F9 !important;
    -webkit-text-fill-color:#F1F5F9 !important;
    border:1px solid #344966 !important;border-radius:8px !important;
}
[data-baseweb="select"] > div {
    background:#142238 !important;color:#F1F5F9 !important;
    border-color:#344966 !important;
}
[data-baseweb="select"] *,[role="option"] {color:#F1F5F9 !important;}
[role="listbox"] {background:#142238 !important;}
