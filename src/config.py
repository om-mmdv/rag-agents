"""Settings from the .env file locally, or from Streamlit secrets in the cloud."""

import os

from dotenv import load_dotenv

load_dotenv()


def _get(name, default=""):
    """Environment variable first, then Streamlit secrets (cloud)."""
    value = os.getenv(name)
    if value:
        return value
    try:
        import streamlit as st
        return st.secrets.get(name, default)
    except Exception:
        return default


GEMINI_API_KEY = _get("GEMINI_API_KEY")
GEMINI_MODEL = _get("GEMINI_MODEL", "gemini-3.8-flash")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # small, runs on CPU