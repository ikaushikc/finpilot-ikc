"""FinPilotAI — AI financial coach powered by Claude."""
import os
import json
from pathlib import Path
import anthropic

SYSTEM_PROMPT = (
    "You are FinPilot, an AI financial coach. You analyze spending patterns, "
    "budgets, savings trends and financial behavior. Always:\n"
    "- Explain findings clearly\n"
    "- Base answers only on provided data\n"
    "- Do not invent numbers\n"
    "- Provide actionable insights"
)

_SETTINGS_PATH = Path.home() / ".claude" / "settings.json"


def _get_env(key: str) -> str | None:
    """Return env var value, falling back to ~/.claude/settings.json."""
    value = os.getenv(key)
    if value:
        return value
    if _SETTINGS_PATH.exists():
        try:
            settings = json.loads(_SETTINGS_PATH.read_text(encoding="utf-8"))
            return settings.get("env", {}).get(key)
        except (json.JSONDecodeError, OSError):
            pass
    return None


def ask_finpilot(question: str, financial_context: str) -> str:
    """Send a question with financial context to FinPilot and return the response."""
    client = anthropic.Anthropic(
        auth_token=_get_env("ANTHROPIC_AUTH_TOKEN"),
        base_url=_get_env("ANTHROPIC_BASE_URL"),
    )

    user_message = (
        f"Here is my financial data:\n\n{financial_context}\n\n"
        f"Question: {question}"
    )

    with client.messages.stream(
        model=_get_env("ANTHROPIC_MODEL") or "claude-sonnet-4-6",
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    ) as stream:
        return stream.get_final_message().content[0].text
