"""
Thin wrapper around the LLM provider.

Everything else in the project calls ask(); to switch to another provider
(Claude, Ollama) only this file has to change.
"""

import time

from google import genai
from google.genai import types

from src.config import GEMINI_API_KEY, GEMINI_MODEL

_client = None


def _get_client():
    """Create the API client once (30 second timeout per request)."""
    global _client
    if _client is None:
        if not GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is missing. Put it into the .env file.")
        _client = genai.Client(
            api_key=GEMINI_API_KEY,
            http_options=types.HttpOptions(timeout=30_000),
        )
    return _client


def ask(prompt, system="", temperature=0.2, retries=5):
    """
    Send a prompt and return the answer text.

    Retries with a growing pause, because free-tier APIs sometimes return
    temporary overload (503) or rate-limit (429) errors.
    """
    config = types.GenerateContentConfig(
        system_instruction=system or None, temperature=temperature
    )
    for attempt in range(retries):
        try:
            response = _get_client().models.generate_content(
                model=GEMINI_MODEL, contents=prompt, config=config
            )
            return (response.text or "").strip()
        except Exception as error:
            if attempt == retries - 1:
                raise
            print(f"LLM call failed ({str(error)[:120]}); retrying...")
            time.sleep(5 * (attempt + 1))


if __name__ == "__main__":
    # Quick self-check: run `python -m src.llm`
    print(ask("Reply with exactly one word: ready"))