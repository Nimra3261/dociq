"""Answer generation.

Claude is the default. Set LLM_PROVIDER=groq to use Groq instead, which has a
free tier and is handy for demos and local development. Retrieval does not
depend on either provider, so this module is the only place that knows which
LLM is behind the answers.
"""

import os
from typing import Mapping

import anthropic
import groq

MAX_OUTPUT_TOKENS = 2048

DEFAULT_MODELS = {
    "anthropic": "claude-sonnet-5",
    "groq": "openai/gpt-oss-120b",
}
KEY_VARIABLES = {
    "anthropic": "ANTHROPIC_API_KEY",
    "groq": "GROQ_API_KEY",
}


class LLMError(Exception):
    """A failure the API should report to the caller, with its HTTP status."""

    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def resolve_config(env: Mapping[str, str]) -> tuple[str, str, str]:
    """Return (provider, model, api_key) from the environment, or raise."""
    provider = env.get("LLM_PROVIDER", "anthropic").strip().lower()
    if provider not in DEFAULT_MODELS:
        supported = ", ".join(sorted(DEFAULT_MODELS))
        raise RuntimeError(f"LLM_PROVIDER must be one of: {supported} (got '{provider}')")

    key_variable = KEY_VARIABLES[provider]
    api_key = env.get(key_variable, "")
    if not api_key:
        raise RuntimeError(
            f"{key_variable} is not set. Copy .env.example to .env and add your key."
        )

    model = env.get("LLM_MODEL") or DEFAULT_MODELS[provider]
    return provider, model, api_key


PROVIDER, MODEL, _API_KEY = resolve_config(os.environ)

if PROVIDER == "groq":
    _client = groq.Groq(api_key=_API_KEY)
else:
    _client = anthropic.Anthropic(api_key=_API_KEY)


def _ask_claude(system: str, user: str) -> str:
    # Thinking is disabled deliberately: on Sonnet 5 it runs adaptively by
    # default, and grounded extraction from retrieved context doesn't need it
    # — it would just spend the output budget and add latency.
    response = _client.messages.create(
        model=MODEL,
        max_tokens=MAX_OUTPUT_TOKENS,
        thinking={"type": "disabled"},
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return next((block.text for block in response.content if block.type == "text"), "")


def _ask_groq(system: str, user: str) -> str:
    response = _client.chat.completions.create(
        model=MODEL,
        temperature=0,
        max_completion_tokens=MAX_OUTPUT_TOKENS,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    return response.choices[0].message.content or ""


def generate(system: str, user: str) -> str:
    """Ask the configured model and return its text, or raise LLMError."""
    ask = _ask_groq if PROVIDER == "groq" else _ask_claude
    name = "Groq" if PROVIDER == "groq" else "Claude"
    status_error = groq.APIStatusError if PROVIDER == "groq" else anthropic.APIStatusError
    connection_error = (
        groq.APIConnectionError if PROVIDER == "groq" else anthropic.APIConnectionError
    )

    try:
        return ask(system, user)
    except status_error as exc:
        if exc.status_code == 429:
            raise LLMError(
                429, f"The {name} usage limit has been reached. Try again shortly."
            ) from exc
        raise LLMError(502, f"{name} API error: {exc.message}") from exc
    except connection_error as exc:
        raise LLMError(503, f"Could not reach the {name} API") from exc
