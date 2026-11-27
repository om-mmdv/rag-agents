"""Settings loaded from the .env file (never commit that file)."""

import os

from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # small, runs on CPU